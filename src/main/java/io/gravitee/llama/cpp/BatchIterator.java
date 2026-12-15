/*
 * Copyright © 2015 The Gravitee team (http://gravitee.io)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package io.gravitee.llama.cpp;

import io.gravitee.llama.cpp.draft.DFlashDraft;
import io.gravitee.llama.cpp.draft.HiddenStateDraft;
import io.gravitee.llama.cpp.speculative.Speculation;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.*;

/**
 * @author Rémi SULTAN (remi.sultan at graviteesource.com)
 * @author GraviteeSource Team
 */
public final class BatchIterator
  extends LlamaIterator<LlamaOutput>
  implements AutoCloseable {

  private final Arena arena;
  private final LlamaContext context;
  private final LlamaBatch batch;
  private final Map<Integer, ConversationState> seqIdToState;
  private final Map<Integer, Boolean> firstTokenEmitted;
  private final Map<Integer, Integer> seqIdToBatchPos;
  private final List<LlamaOutput> currentOutputs = new ArrayList<>();
  // Per-head-context dual token+embd scratch for fused MTP/EAGLE3 draft chains (lazily built,
  // freed with the iterator).
  private final Map<LlamaContext, FusedDualBatch> dualScratch =
    new LinkedHashMap<>();
  private int currentOutputIndex = 0;
  private volatile boolean stopped = false;
  private boolean freed = false;

  /**
   * Creates a parallel batch iterator.
   * All conversation states added to this iterator MUST share the same context.
   *
   * @param arena The memory arena for allocations
   * @param context The shared context for all conversations (all states must use this same context)
   */
  public BatchIterator(
    Arena arena,
    LlamaContext context,
    MtmdContext mtmdContext
  ) {
    super(null, mtmdContext); // No initial state - states are added via addState()
    this.arena = arena;
    this.context = context;
    this.batch = new LlamaBatch(arena, context.nBatch(), 0, context.nSeqMax());
    this.seqIdToState = new HashMap<>();
    this.firstTokenEmitted = new HashMap<>();
    this.seqIdToBatchPos = new HashMap<>();
  }

  public BatchIterator(Arena arena, LlamaContext context) {
    this(arena, context, null);
  }

  /**
   * Adds a conversation state to be processed in parallel.
   * If the prompt hasn't been processed yet, it will be processed automatically
   * on the next batch iteration.
   * This method is thread-safe and can be called while the iterator is running.
   *
   * @param state The conversation state to add
   * @return This iterator for chaining
   * @throws LlamaException if the state uses a different context or duplicate sequence ID
   */
  public BatchIterator addState(ConversationState state) {
    // Validate that all states share the same context
    if (state.getContext() != this.context) {
      throw new LlamaException(
        "All conversation states must share the same LlamaContext. " +
          "Cannot mix states from different contexts in parallel processing."
      );
    }

    // Validate that sequence ID is not already used
    if (this.seqIdToState.containsKey(state.getSequenceId())) {
      throw new LlamaException(
        "Sequence ID " +
          state.getSequenceId() +
          " is already in use. " +
          "Each conversation state must have a unique sequence ID."
      );
    }

    this.seqIdToState.put(state.getSequenceId(), state);
    this.firstTokenEmitted.put(state.getSequenceId(), false);
    return this;
  }

  /**
   * Process the prompt for a state using the shared processPrompt() method.
   * This reuses the existing prompt processing logic from LlamaIterator.
   */
  private void processPromptForState(ConversationState state) {
    // Use the shared prompt processing method from base class
    processPrompt(state);
    // Keep the draft cache (if any) in lockstep with the target after prompt prefill.
    prefillDraft(state);
    // Seed the n-gram history once the first token is sampled (n-gram mode, not finished).
    if (state.isNgram() && state.getNewTokenId() != null) {
      state.seedNgramHistory();
    }
    // The state is now ready for parallel processing
    // (newTokenId is set, nPast is updated, first token sampled)
  }

  /**
   * Checks if there are more tokens to generate from any active conversation.
   * Returns true if there are unconsumed outputs in the current batch,
   * or if a new batch can be generated.
   */
  @Override
  public boolean hasNext() {
    // Check if explicitly stopped
    if (stopped) {
      return false;
    }

    // If there are unconsumed outputs in the current batch, return true
    if (currentOutputIndex < currentOutputs.size()) {
      return true;
    }

    // All outputs consumed, reset index and try to generate next batch
    currentOutputIndex = 0;
    return super.hasNext();
  }

  @Override
  protected boolean batch() {
    if (stopped) {
      return false;
    }

    currentOutputs.clear();

    // A step may emit nothing while every active sequence is buffering a multi-token marker
    // prefix; keep stepping until something is emitted or no sequences remain (each step
    // commits >= 1 token per active sequence, so this terminates).
    while (currentOutputs.isEmpty()) {
      // Prepare states: clean up finished ones, process prompts for new ones, and collect active states.
      List<ConversationState> activeStates = prepareActiveStates();

      // If we just emitted the first tokens from prompt processing, return them immediately.
      // This ensures a responsive start for each conversation.
      if (!currentOutputs.isEmpty()) {
        return true;
      }

      // If there are no more active conversations, we are done.
      if (activeStates.isEmpty()) {
        return false;
      }

      // Speculative states verify together in ONE target decode (fused); non-speculative states
      // use the normal fused single-token batch.
      List<ConversationState> speculative = new ArrayList<>();
      List<ConversationState> normal = new ArrayList<>();
      for (ConversationState state : activeStates) {
        (state.isSpeculative() ? speculative : normal).add(state);
      }
      if (!speculative.isEmpty()) {
        speculativeFusedStep(speculative);
      }
      if (!normal.isEmpty()) {
        processInBatches(normal);
      }
    }

    return true;
  }

  /**
   * Batched speculative decoding: draft all sequences (fused per shared draft context), then verify
   * ALL of them in a single target decode (each sequence's {@code [idLast, drafts…]} packed under
   * its own seq id), then accept / roll back per sequence. Greedy or rejection-sampling per the
   * state's config.
   *
   * <p>The draft phase steps every sequence in lockstep: each draft step decodes one token per still
   * drafting sequence in a single batched draft decode, so n sequences cost {@code max(nDraft)}
   * draft forward passes instead of {@code sum(nDraft+1)} (plus one fused gap-fill decode, deferred
   * to Phase D and run only for sequences that fully accepted). Sequences sharing a draft context
   * fuse together; sequences become inactive when they hit their {@code nDraft} or stop early on low
   * confidence (adaptive). Batching never changes a sequence's logits (sequences don't cross-attend),
   * so each drafted token is identical to drafting the sequence on its own.
   */
  private void speculativeFusedStep(List<ConversationState> states) {
    int n = states.size();
    int nVocab = context.nVocab();

    // Conservative pre-check: the fused target verify must hold every sequence's (nDraft + 1) tokens
    // at once. Adaptive early stop only drafts fewer, so this upper bound stays safe.
    long verifyTokens = 0;
    for (ConversationState s : states) {
      verifyTokens += s.getNDraft() + 1L;
    }
    if (verifyTokens > context.nBatch()) {
      throw new LlamaException(
        "Fused speculative verify needs n_batch >= " +
          verifyTokens +
          " (sum of nDraft+1 across sequences); got " +
          context.nBatch()
      );
    }

    int[][] drafted = new int[n][];
    Speculation.Snapshot[][] snaps = new Speculation.Snapshot[n][];
    LlamaSampler[] chains = new LlamaSampler[n];
    int[] base = new int[n];
    int[] nDrafted = new int[n];
    // Phase A — propose drafts for all sequences. Each sequence's persistent chain (and the
    // batches/buffers it uses) is owned by its Speculation and freed by Speculation.free() in
    // cleanupState() on teardown, not per round. Model-draft sequences are decoded fused per shared
    // draft context; n-gram sequences are proposed from history (no draft model, no decode).
    for (int c = 0; c < n; c++) {
      ConversationState s = states.get(c);
      Speculation spec = s.getSpeculation();
      int k = s.getNDraft();
      chains[c] = spec.chain();
      drafted[c] = new int[k];
      // n-gram uses a per-position point-mass draft, so it needs no draft snapshots.
      if (!spec.isGreedy() && !s.isNgram() && !pointMassDraft(s)) {
        snaps[c] = new Speculation.Snapshot[k];
      }
    }
    Map<LlamaContext, List<Integer>> byDraftContext = new LinkedHashMap<>();
    Map<LlamaContext, List<Integer>> byHiddenContext = new LinkedHashMap<>();
    Map<LlamaContext, List<Integer>> byBlockContext = new LinkedHashMap<>();
    for (int c = 0; c < n; c++) {
      ConversationState s = states.get(c);
      if (s.hasDraft()) {
        byDraftContext
          .computeIfAbsent(s.getDraftContext(), key -> new ArrayList<>())
          .add(c);
      } else if (s.isMtp() || s.isEagle3()) {
        // MTP/EAGLE3: fused per shared head context (dual token+embd chain steps).
        byHiddenContext
          .computeIfAbsent(hiddenDraft(s).context(), key -> new ArrayList<>())
          .add(c);
      } else if (s.isDFlash()) {
        byBlockContext
          .computeIfAbsent(s.getDFlashDraft().context(), key ->
            new ArrayList<>()
          )
          .add(c);
      } else {
        // n-gram: propose up to nDraft tokens from the committed history (no draft decode).
        int[] proposed = s.proposeNgram(s.getNDraft());
        System.arraycopy(proposed, 0, drafted[c], 0, proposed.length);
        nDrafted[c] = proposed.length;
      }
    }
    for (var entry : byDraftContext.entrySet()) {
      draftGroupFused(
        states,
        entry.getKey(),
        entry.getValue(),
        chains,
        drafted,
        snaps,
        nDrafted
      );
    }
    for (var entry : byHiddenContext.entrySet()) {
      draftHiddenGroupFused(
        states,
        entry.getKey(),
        entry.getValue(),
        chains,
        drafted,
        snaps,
        nDrafted
      );
    }
    for (List<Integer> group : byBlockContext.values()) {
      draftBlockGroup(states, group, drafted, snaps, nDrafted);
    }

    // Phase B — one fused target decode over all sequences' drafts. Each sequence's pre-verify
    // idLast is captured for the hidden-state advance (acceptSequence overwrites newTokenId).
    int[] idLast = new int[n];
    batch.clear();
    for (int c = 0; c < n; c++) {
      ConversationState s = states.get(c);
      base[c] = batch.nTokens();
      idLast[c] = s.getNewTokenId();
      var seq = List.of(s.getSequenceId());
      batch.add(s.getNewTokenId(), s.getNPast(), seq, true);
      for (int i = 0; i < nDrafted[c]; i++) {
        batch.add(drafted[c][i], s.getNPast() + 1 + i, seq, true);
      }
    }
    if (batch.decode(context) != 0) {
      handleDecodeError(states);
      return;
    }

    // Phase C — accept / roll back per sequence from its slice of the fused logits. Capture each
    // sequence's pre-accept nPast and accepted count so Phase D can place the deferred fill.
    int[] oldNPast = new int[n];
    int[] matched = new int[n];
    for (int c = 0; c < n; c++) {
      oldNPast[c] = states.get(c).getNPast();
      matched[c] = acceptSequence(
        states.get(c),
        chains[c],
        base[c],
        drafted[c],
        nDrafted[c],
        snaps[c],
        nVocab
      );
    }

    // Phase C' — advance MTP seeds / EAGLE3 boundaries from the verify decode's capture buffers.
    // Must run before any further TARGET decode (the captures cover only the last target decode);
    // Phase D only decodes draft contexts, so ordering here is safe.
    for (int c = 0; c < n; c++) {
      ConversationState s = states.get(c);
      if (s.isMtp() || s.isEagle3()) {
        advanceHiddenState(
          s,
          base[c],
          idLast[c],
          oldNPast[c],
          matched[c],
          nDrafted[c],
          drafted[c]
        );
      } else if (s.isDFlash()) {
        DFlashDraft draft = s.getDFlashDraft();
        draft.inject(
          context,
          base[c],
          matched[c] + 1,
          oldNPast[c],
          s.getSequenceId()
        );
        draft.trim(s.getSequenceId(), oldNPast[c] + matched[c] + 1);
      }
    }

    // Phase D — fused gap-fill, only for full-accept (still-running) sequences. On partial accept
    // the rollback in Phase C already trimmed the over-drafted draft cells, so no fill is needed;
    // skipping it saves a draft forward pass. Grouped by shared draft context like Phase A.
    for (var entry : byDraftContext.entrySet()) {
      fillGroupFused(
        states,
        entry.getKey(),
        entry.getValue(),
        drafted,
        nDrafted,
        matched,
        oldNPast
      );
    }
  }

  /**
   * Drafts a group of sequences that share one draft context, stepping them in lockstep so each
   * draft step is a single batched decode. Writes each sequence's drafted tokens (and snapshots,
   * for the rejection-sampling path) and actual drafted count into the per-sequence arrays, indexed
   * by the sequence's global position {@code c}.
   */
  private void draftGroupFused(
    List<ConversationState> states,
    LlamaContext draftContext,
    List<Integer> group,
    LlamaSampler[] chains,
    int[][] drafted,
    Speculation.Snapshot[][] snaps,
    int[] nDrafted
  ) {
    int g = group.size();
    if (g > draftContext.nBatch()) {
      throw new LlamaException(
        "Fused speculative draft needs draft n_batch >= " +
          g +
          " (sequences sharing a draft context); got " +
          draftContext.nBatch()
      );
    }
    int nVocab = context.nVocab();
    int[] prev = new int[g];
    boolean[] active = new boolean[g];
    float[] probOut = new float[1];
    int maxK = 0;
    for (int j = 0; j < g; j++) {
      ConversationState s = states.get(group.get(j));
      prev[j] = s.getNewTokenId();
      active[j] = true;
      nDrafted[group.get(j)] = 0;
      maxK = Math.max(maxK, s.getNDraft());
    }

    // Reuse the iterator's persistent batch for the fused draft packing (cleared each step). Phase B
    // (verify) and Phase D (fill) also clear it before their own use, so no stale tokens leak between
    // phases, and there is no per-round draft-batch allocation.
    int[] row = new int[g];
    for (int step = 0; step < maxK; step++) {
      batch.clear();
      int packed = 0;
      for (int j = 0; j < g; j++) {
        if (!active[j]) {
          continue;
        }
        ConversationState s = states.get(group.get(j));
        // Logits output index == batch position (every token has logits=true).
        row[j] = batch.nTokens();
        batch.add(
          prev[j],
          s.getNPast() + step,
          List.of(s.getSequenceId()),
          true
        );
        packed++;
      }
      if (packed == 0) {
        break;
      }
      if (batch.decode(draftContext) != 0) {
        throw new LlamaException("Speculative draft decode failed");
      }
      for (int j = 0; j < g; j++) {
        if (!active[j]) {
          continue;
        }
        int c = group.get(j);
        ConversationState s = states.get(c);
        Speculation spec = s.getSpeculation();
        int sampled;
        float topProb;
        if (spec.isGreedy()) {
          if (spec.isAdaptive()) {
            sampled = spec.draftGreedyConfident(
              logitsRow(draftContext, row[j], nVocab),
              nVocab,
              probOut
            );
            topProb = probOut[0];
          } else {
            sampled = chains[c].sample(draftContext, row[j]);
            topProb = 1.0f; // unused without adaptive stop
          }
        } else {
          Speculation.Snapshot ds = spec.draft(
            chains[c],
            logitsRow(draftContext, row[j], nVocab)
          );
          sampled = ds.selectedId();
          snaps[c][nDrafted[c]] = ds;
          topProb = ds.maxProb();
        }
        drafted[c][nDrafted[c]] = sampled;
        nDrafted[c]++;
        prev[j] = sampled;
        if (nDrafted[c] >= s.getNDraft()) {
          active[j] = false;
        } else if (
          spec.isAdaptive() &&
          nDrafted[c] >= spec.draftMin() &&
          topProb < spec.pMin()
        ) {
          active[j] = false;
        }
      }
    }
  }

  /**
   * Fused draft chain for a group of MTP/EAGLE3 sequences sharing one head context: each chain
   * step decodes one dual (token, hidden) row per still-drafting sequence in a single batched
   * head decode, then samples per row and chains each sequence on its own row's hidden output
   * ({@link HiddenStateDraft#chainHidden(int)}). Semantics per sequence are identical to the
   * single-sequence rounds (greedy/confident/snapshot sampling, adaptive early-stop).
   */
  private void draftHiddenGroupFused(
    List<ConversationState> states,
    LlamaContext headContext,
    List<Integer> group,
    LlamaSampler[] chains,
    int[][] drafted,
    Speculation.Snapshot[][] snaps,
    int[] nDrafted
  ) {
    int g = group.size();
    FusedDualBatch dual = dualScratch.computeIfAbsent(headContext, ctx ->
      new FusedDualBatch(
        ctx,
        hiddenDraft(states.get(group.get(0))).hiddenSize()
      )
    );
    if (g > dual.capacity) {
      throw new LlamaException(
        "Fused MTP/EAGLE3 draft needs head n_seq_max >= " +
          g +
          " (sequences sharing a head context); got " +
          dual.capacity
      );
    }
    int nVocab = context.nVocab();
    int[] prev = new int[g];
    int[] basePos = new int[g];
    float[][] hidden = new float[g][];
    boolean[] active = new boolean[g];
    float[] probOut = new float[1];
    int maxK = 0;
    for (int j = 0; j < g; j++) {
      ConversationState s = states.get(group.get(j));
      HiddenStateDraft drafter = hiddenDraft(s);
      prev[j] = s.getNewTokenId();
      // MTP pairs (token @ P, hidden @ P-1) starting at nPast; the EAGLE3 decoder pairs
      // (token @ P+1, g @ P) starting at the pending boundary nPast-1.
      basePos[j] = s.isMtp() ? s.getNPast() : s.getNPast() - 1;
      hidden[j] = s.isMtp()
        ? s.getMtpDraft().seed()
        : s.getEagle3Draft().boundary();
      active[j] = true;
      nDrafted[group.get(j)] = 0;
      maxK = Math.max(maxK, s.getNDraft());
      // Wipe stale head cells in this round's write window (previous round's chain overrun).
      headContext.getMemory().seqRm(s.getSequenceId(), basePos[j], -1);
    }

    int[] row = new int[g];
    for (int step = 0; step < maxK; step++) {
      dual.clear();
      int packed = 0;
      for (int j = 0; j < g; j++) {
        if (!active[j]) {
          continue;
        }
        ConversationState s = states.get(group.get(j));
        row[j] = dual.addRow(
          prev[j],
          basePos[j] + step,
          s.getSequenceId(),
          hidden[j]
        );
        packed++;
      }
      if (packed == 0) {
        break;
      }
      if (dual.decode() != 0) {
        throw new LlamaException("Fused MTP/EAGLE3 draft decode failed");
      }
      for (int j = 0; j < g; j++) {
        if (!active[j]) {
          continue;
        }
        int c = group.get(j);
        ConversationState s = states.get(c);
        Speculation spec = s.getSpeculation();
        int sampled;
        float topProb;
        if (spec.isGreedy()) {
          if (spec.isAdaptive()) {
            sampled = spec.draftGreedyConfident(
              logitsRow(headContext, row[j], nVocab),
              nVocab,
              probOut
            );
            topProb = probOut[0];
          } else {
            sampled = chains[c].sample(headContext, row[j]);
            topProb = 1.0f; // unused without adaptive stop
          }
        } else {
          Speculation.Snapshot ds = spec.draft(
            chains[c],
            logitsRow(headContext, row[j], nVocab)
          );
          sampled = ds.selectedId();
          snaps[c][nDrafted[c]] = ds;
          topProb = ds.maxProb();
        }
        drafted[c][nDrafted[c]] = sampled;
        nDrafted[c]++;
        prev[j] = sampled;
        if (nDrafted[c] >= s.getNDraft()) {
          active[j] = false;
        } else if (
          spec.isAdaptive() &&
          nDrafted[c] >= spec.draftMin() &&
          topProb < spec.pMin()
        ) {
          active[j] = false;
        } else {
          // The head's own hidden for this row seeds this sequence's next chained draft.
          hidden[j] = hiddenDraft(s).chainHidden(row[j]);
        }
      }
    }
  }

  /**
   * Drafts a group of block-diffusion sequences that share one draft context: their blocks decode
   * together in one pass, all of the group's largest draft size so every block has the same
   * length, then each sequence reads its own drafts from its block.
   */
  private void draftBlockGroup(
    List<ConversationState> states,
    List<Integer> group,
    int[][] drafted,
    Speculation.Snapshot[][] snaps,
    int[] nDrafted
  ) {
    int k = 0;
    for (int c : group) {
      k = Math.max(k, states.get(c).getNDraft());
    }
    List<DFlashDraft.Block> blocks = new ArrayList<>(group.size());
    for (int c : group) {
      ConversationState s = states.get(c);
      blocks.add(
        s
          .getDFlashDraft()
          .block(s.getSequenceId(), s.getNewTokenId(), s.getNPast(), k)
      );
    }
    int[] begs = states.get(group.get(0)).getDFlashDraft().decodeBlocks(blocks);
    for (int j = 0; j < group.size(); j++) {
      int c = group.get(j);
      ConversationState s = states.get(c);
      DFlashDraft draft = s.getDFlashDraft();
      nDrafted[c] = draft.readDrafts(
        s.getSpeculation(),
        begs[j],
        Math.min(s.getNDraft(), blocks.get(j).nDraft()),
        drafted[c],
        snaps[c]
      );
      draft.trim(s.getSequenceId(), s.getNPast());
    }
  }

  private static boolean pointMassDraft(ConversationState s) {
    return s.isDFlash() && s.getDFlashDraft().pointMass();
  }

  /**
   * Post-accept advance of a hidden-state sequence from its slice of the fused verify decode:
   * MTP re-seeds from the target's hidden at the last accepted row; EAGLE3 encodes its verify
   * rows' captured features, re-syncs the head decoder with only the accepted shifted pairs,
   * and moves the pending boundary. Must run before the next TARGET decode (the capture buffers
   * cover only the last one).
   */
  private void advanceHiddenState(
    ConversationState s,
    int base,
    int idLast,
    int oldNPast,
    int matched,
    int m,
    int[] drafted
  ) {
    int seqId = s.getSequenceId();
    int newNPast = oldNPast + matched + 1;
    if (s.isMtp()) {
      var mtp = s.getMtpDraft();
      mtp.setSeed(context.getEmbeddingsIth(base + matched));
      mtp.context().getMemory().seqRm(seqId, newNPast, -1);
      return;
    }
    var e3 = s.getEagle3Draft();
    int boundaryPos = oldNPast - 1;
    // gv[r] = g at target pos oldNPast + r, from this sequence's verify-row slice.
    float[][] gv = e3.encodeCaptured(context, base, m + 1);
    // Head resync: wipe from the boundary, re-decode only the accepted shifted pairs.
    e3.context().getMemory().seqRm(seqId, boundaryPos, -1);
    int[] toks = new int[matched + 1];
    int[] poss = new int[matched + 1];
    float[][] rows = new float[matched + 1][];
    toks[0] = idLast;
    poss[0] = boundaryPos;
    rows[0] = e3.boundary();
    for (int k = 0; k < matched; k++) {
      toks[k + 1] = drafted[k];
      poss[k + 1] = boundaryPos + 1 + k;
      rows[k + 1] = gv[k];
    }
    e3.syncPairs(toks, poss, rows, List.of(seqId));
    e3.setBoundary(gv[matched]);
  }

  /** The state's hidden-state draft source (MTP head or EAGLE3 head). */
  private static HiddenStateDraft hiddenDraft(ConversationState s) {
    return s.isMtp() ? s.getMtpDraft() : s.getEagle3Draft();
  }

  /**
   * Persistent dual token+embd batch for fused MTP/EAGLE3 chain steps on one head context:
   * up to {@code n_seq_max} rows, each carrying a token plus that sequence's hidden-state row.
   * The embd buffer is arena-owned and injected into the batch (nulled before free — see
   * {@code LlamaExt.setBatchEmbd}).
   */
  private final class FusedDualBatch {

    final LlamaContext head;
    final LlamaBatch batch;
    final MemorySegment embd;
    final int nEmbd;
    final int capacity;

    FusedDualBatch(LlamaContext headContext, int nEmbd) {
      this.head = headContext;
      this.nEmbd = nEmbd;
      this.capacity = Math.max(1, context.nSeqMax());
      this.embd = arena.allocate((long) capacity * nEmbd * Float.BYTES);
      this.batch = new LlamaBatch(arena, capacity, 0, 1);
      LlamaExt.setBatchEmbd(batch, embd);
    }

    void clear() {
      batch.clear();
    }

    /** Adds one (token, hidden) row; returns its batch row index (== logits row). */
    int addRow(int token, int pos, int seqId, float[] hidden) {
      int r = batch.nTokens();
      batch.add(token, pos, List.of(seqId), true);
      MemorySegment.copy(
        hidden,
        0,
        embd,
        java.lang.foreign.ValueLayout.JAVA_FLOAT,
        (long) r * nEmbd * Float.BYTES,
        nEmbd
      );
      return r;
    }

    int decode() {
      return batch.decode(head);
    }

    void free() {
      LlamaExt.setBatchEmbd(batch, MemorySegment.NULL);
      batch.free();
    }
  }

  /**
   * Accept the longest matching prefix for one sequence and roll back both caches. Returns the
   * accepted count {@code matched} so the caller can issue the deferred (full-accept-only) gap-fill
   * without re-running the accept test (which would advance the rejection-sampling RNG twice).
   */
  private int acceptSequence(
    ConversationState s,
    LlamaSampler chain,
    int base,
    int[] drafted,
    int m,
    Speculation.Snapshot[] snaps,
    int nVocab
  ) {
    Speculation spec = s.getSpeculation();
    int seqId = s.getSequenceId();
    boolean ngram = s.isNgram();

    int matched = 0;
    int extra = -1;
    // Per-position record of which rows the ramp biased. A flag on the state would be sticky for
    // the whole round and would blame the budget for an EOG drawn from an unbiased row.
    boolean[] rowBiased = new boolean[m + 1];
    for (int i = 0; i < m; i++) {
      // Row i is the distribution after i more tokens, so the budget ramp is evaluated at that
      // projected position. Biasing the row before it is read keeps the acceptance test and the
      // residual draw on the same target, which is what makes the round exact.
      rowBiased[i] = biasEogRow(
        s,
        logitsRow(context, base + i, nVocab),
        s.getAnswerTokens() + i,
        projectBoundary(s, drafted, i)
      );
      if (spec.isGreedy()) {
        int t = chain.sample(context, base + i);
        if (t == drafted[i]) {
          matched++;
        } else {
          extra = t;
          break;
        }
      } else {
        // n-gram proposes a single certain token per position (point-mass q = 1); model drafting
        // uses the draft snapshot's probability.
        float qOfDrafted = snaps == null
          ? 1.0f
          : snaps[i].selectedProbability();
        if (
          spec.acceptTarget(
            chain,
            logitsRow(context, base + i, nVocab),
            drafted[i],
            qOfDrafted
          )
        ) {
          matched++;
        } else {
          extra = snaps == null
            ? spec.residualTargetPointMass(drafted[i])
            : spec.residualTargetScatter(snaps[i]);
          break;
        }
      }
    }
    if (matched == m) {
      // Bonus token: every draft was accepted, so this row sits m tokens further along.
      rowBiased[m] = biasEogRow(
        s,
        logitsRow(context, base + m, nVocab),
        s.getAnswerTokens() + m,
        projectBoundary(s, drafted, m)
      );
      extra = spec.isGreedy()
        ? chain.sample(context, base + m)
        : spec.targetSelect(chain, logitsRow(context, base + m, nVocab));
    }

    int newNPast = s.getNPast() + matched + 1;
    context.getMemory().seqRm(seqId, newNPast, -1);
    // Roll back the draft cache only for model drafting (n-gram has none).
    if (s.hasDraft()) {
      s.getDraftContext().getMemory().seqRm(seqId, newNPast, -1);
    }

    boolean cont = true;
    for (int i = 0; i < matched && cont; i++) {
      cont = emitSpeculative(s, drafted[i], currentOutputs, rowBiased[i]);
    }
    if (cont) {
      emitSpeculative(s, extra, currentOutputs, rowBiased[matched]);
    }

    // Append the committed tokens to the n-gram history (keeps histLen == newNPast + 1).
    if (ngram) {
      for (int i = 0; i < matched; i++) {
        s.appendHistory(drafted[i]);
      }
      s.appendHistory(extra);
    }

    // Committed-token history: the rows surviving the rollback are idLast (still in
    // s.getNewTokenId() until below) + the accepted drafts — keeps history.size() == nPast.
    var history = s.getTokenHistory();
    history.truncate(s.getNPast());
    history.append(s.getNewTokenId());
    for (int i = 0; i < matched; i++) {
      history.append(drafted[i]);
    }

    s.setNPast(newNPast);
    s.setNewTokenId(extra);
    s.recordSpeculation(m, matched);
    return matched;
  }

  /**
   * Deferred gap-fill for a draft-context group: for each sequence that fully accepted its draft
   * (and is still running), decode its last drafted token at {@code oldNPast+nDrafted} so the draft
   * KV covers that position for the next round (no full-accept gap), fused into one draft decode.
   * Partial-accept sequences were already trimmed by the Phase C rollback and need no fill.
   */
  private void fillGroupFused(
    List<ConversationState> states,
    LlamaContext draftContext,
    List<Integer> group,
    int[][] drafted,
    int[] nDrafted,
    int[] matched,
    int[] oldNPast
  ) {
    int count = 0;
    for (int c : group) {
      if (matched[c] == nDrafted[c] && !states.get(c).isFinished()) {
        count++;
      }
    }
    if (count == 0) {
      return;
    }
    // Reuse the iterator's persistent batch (clear first: it still holds Phase B's verify tokens, or
    // a previous group's fill). count <= g <= draft n_batch, and g < target n_batch == batch capacity.
    batch.clear();
    for (int c : group) {
      if (matched[c] == nDrafted[c] && !states.get(c).isFinished()) {
        ConversationState s = states.get(c);
        int m = nDrafted[c];
        batch.add(
          drafted[c][m - 1],
          oldNPast[c] + m,
          List.of(s.getSequenceId()),
          true
        );
      }
    }
    if (batch.decode(draftContext) != 0) {
      throw new LlamaException("Speculative draft decode failed");
    }
  }

  /**
   * Prepares the list of active states for the next batch processing cycle.
   * This method performs several key preparatory steps:
   * 1. Iterates through all registered conversation states.
   * 2. Cleans up finished states: Any state that has a finish reason is removed from tracking, and its resources are cleaned up.
   * 3. Processes prompts: For any new state that hasn't been processed yet, this method calls the prompt processing logic.
   * 4. Emits the first token: After a prompt is processed, the very first generated token is immediately added to the output queue.
   * 5. Collects active states: All states that are still running are collected for batch decoding.
   *
   * @return A list of {@link ConversationState}s that are ready for the next decoding batch.
   */
  private List<ConversationState> prepareActiveStates() {
    List<ConversationState> activeStates = new ArrayList<>();
    for (var it = seqIdToState.entrySet().iterator(); it.hasNext(); ) {
      var entry = it.next();
      var state = entry.getValue();

      // Clean up and remove states that have truly finished generating.
      // The `finished` flag is set by shouldContinue() when EOG or LENGTH
      // is hit — this is distinct from finishReason which may be set as a
      // marker (e.g. TOOL_CALL) while the model is still producing tokens.
      if (state.isFinished()) {
        cleanupState(state);
        it.remove();
        continue;
      }

      // If the state is new, process its prompt to get the first token.
      if (state.getNewTokenId() == null) {
        try {
          processPromptForState(state);
        } catch (LlamaException e) {
          // A failed prompt decode is terminal for THIS state. Without this the state would
          // stay in the map with newTokenId == null and every batch() call would retry the
          // doomed prefill forever (observed as a hot error loop). Fail the sequence, force
          // a full KV wipe (its cache is suspect), and keep serving the others.
          state.setFinishReason(FinishReason.STOP);
          state.setFinished(true);
          cleanupState(state, false);
          it.remove();
          throw e;
        }
        // If prompt processing immediately results in a finish condition, clean up.
        if (state.getFinishReason() != null) {
          cleanupState(state);
          it.remove();
          continue;
        }
      }

      activeStates.add(state);

      // If the first token for this state hasn't been emitted yet, add it to the output queue
      // (unless it is buffered as a multi-token marker prefix — then there is nothing to emit).
      if (!firstTokenEmitted.get(state.getSequenceId())) {
        if (state.getPiece() != null && !state.getPiece().isEmpty()) {
          currentOutputs.add(
            new LlamaOutput(
              state.getPiece(),
              state.getPieceTokens(),
              state.getSequenceId(),
              null,
              state.getLogprobs()
            )
          );
        }
        firstTokenEmitted.put(state.getSequenceId(), true);
      }
    }
    return activeStates;
  }

  /**
   * Processes the list of active states by breaking them into smaller batches and decoding them.
   *
   * @param activeStates The list of currently active conversation states.
   */
  private void processInBatches(List<ConversationState> activeStates) {
    int batchSize = Math.max(1, context.nBatch());
    for (int start = 0; start < activeStates.size(); start += batchSize) {
      int end = Math.min(start + batchSize, activeStates.size());
      List<ConversationState> batchStates = activeStates.subList(start, end);

      // Decode one batch of states.
      if (!decodeBatch(batchStates)) {
        // If decoding fails, stop further processing.
        break;
      }
    }
  }

  /**
   * Decodes a single batch of conversation states.
   *
   * @param batchStates The list of states to decode in this batch.
   * @return {@code true} if decoding was successful, {@code false} otherwise.
   */
  private boolean decodeBatch(List<ConversationState> batchStates) {
    batch.clear();
    seqIdToBatchPos.clear();

    // Add a token from each state in the sub-batch to the main batch.
    for (ConversationState state : batchStates) {
      seqIdToBatchPos.put(state.getSequenceId(), batch.nTokens());
      batch.add(
        state.getNewTokenId(),
        state.getNPast(),
        List.of(state.getSequenceId()),
        true
      );
    }

    // Perform the main decoding step.
    if (batch.decode(context) != 0) {
      handleDecodeError(batchStates);
      return false;
    }

    // Sample a new token for each state in the batch.
    for (ConversationState state : batchStates) {
      sampleAndProcessNextToken(state);
    }
    return true;
  }

  /**
   * Samples the next token for a given state and processes it.
   *
   * @param state The conversation state to process.
   */
  private void sampleAndProcessNextToken(ConversationState state) {
    // The token just decoded at position nPast (decodeBatch added state.getNewTokenId()); it
    // enters the committed history when nPast is incremented below.
    int decodedToken = state.getNewTokenId();
    int batchPos = seqIdToBatchPos.get(state.getSequenceId());
    // Budget-aware EOG boost, written into the logits this sample() is about to read.
    applyEogRamp(state, batchPos);
    int newToken = state.getSampler().sample(context, batchPos);
    String tokenPiece = decodeTokenPiece(state, newToken);

    // Collect logprobs before processing (logits are invalidated after next decode).
    Logprobs logprobs = collectLogprobs(state, newToken, batchPos);

    // End-of-generation: the EOG token is neither processed nor counted, but a buffered
    // multi-token marker prefix (if any) is flushed to the current channel.
    if (state.getTokenizer().isEog(newToken)) {
      if (state.getFinishReason() != FinishReason.TOOL_CALL) {
        // Budget-driven EOG stays LENGTH: the cap produced it, not the model finishing.
        state.setFinishReason(
          state.isEogRampApplied() ? FinishReason.LENGTH : FinishReason.STOP
        );
      }
      state.setFinished(true);
      flushPendingMarker(state, currentOutputs);
      return;
    }

    var emission = processSampledToken(state, newToken, tokenPiece);

    // Check token limit — LENGTH always overrides, even TOOL_CALL
    int maxTokens = state.getMaxTokens();
    if (maxTokens != -1 && maxTokens <= state.getAnswerTokens()) {
      state.setFinishReason(FinishReason.LENGTH);
      state.setFinished(true);
      return;
    }

    // Update the state with the new token and add it to the output queue (nothing is queued
    // while a multi-token marker prefix is buffered).
    state.setNewTokenId(newToken);
    state.setPiece(emission.emit());
    state.setPieceTokens(emission.emitTokens());
    state.setLogprobs(logprobs);
    state.incrementNPast();
    state.getTokenHistory().append(decodedToken);
    // Nothing is queued while a marker prefix is buffered, and a confirmed marker's text is
    // suppressed (empty emit with emitTokens > 0 — counted, never streamed).
    if (!emission.emit().isEmpty()) {
      currentOutputs.add(
        new LlamaOutput(
          emission.emit(),
          emission.emitTokens(),
          state.getSequenceId(),
          null,
          logprobs
        )
      );
    }
  }

  /**
   * Handles a decoding error by marking all states in the batch as finished.
   *
   * @param batchStates The list of states that were part of the failed batch.
   */
  private void handleDecodeError(List<ConversationState> batchStates) {
    for (ConversationState state : batchStates) {
      state.setFinishReason(FinishReason.STOP);
      // Decode error: the cache contents are suspect — always full-wipe.
      cleanupState(state, false);
    }
    seqIdToState.clear();
  }

  /**
   * Removes a specific conversation state and frees its KV cache.
   * Useful when a client disconnects or you want to cancel one conversation.
   *
   * @param sequenceId The sequence ID to remove
   * @return true if the sequence was removed, false if not found
   */
  public boolean removeState(int sequenceId) {
    return removeState(sequenceId, false);
  }

  /**
   * Removes a specific conversation state, optionally keeping its KV cache resident for a later
   * prefix-reuse initialization on the same sequence id.
   *
   * <p>{@code keepKv == true} skips the KV wipe; {@code keepKv == false} forces the wipe even
   * when the state was marked {@link ConversationState#setRetainKv(boolean) retainKv}.
   *
   * @param sequenceId The sequence ID to remove
   * @param keepKv     Whether to keep the sequence's KV cache resident
   * @return true if the sequence was removed, false if not found
   */
  public boolean removeState(int sequenceId, boolean keepKv) {
    ConversationState state = seqIdToState.remove(sequenceId);
    if (state != null) {
      cleanupState(state, keepKv);
      return true;
    }
    return false;
  }

  /**
   * Checks if there are any active conversations being processed.
   *
   * <p>A conversation is active until it has finished generating. A finish reason alone does not
   * end it: {@link FinishReason#TOOL_CALL} is recorded when a tool call closes, while generation
   * goes on.
   *
   * @return true if there are active conversations, false otherwise
   */
  public boolean hasActiveConversations() {
    return seqIdToState
      .values()
      .stream()
      .anyMatch(state -> !state.isFinished());
  }

  /**
   * Stops the iterator and cleans up all remaining sequences.
   * After calling this method, the iterator will no longer generate tokens.
   */
  public void stop() {
    if (stopped) {
      return;
    }

    stopped = true;

    // Clean up all remaining sequences from KV cache (teardown: always full-wipe)
    seqIdToState.values().forEach(state -> cleanupState(state, false));

    seqIdToState.clear();
    firstTokenEmitted.clear();
    seqIdToBatchPos.clear();
  }

  /**
   * Called when stream iteration completes naturally (all sequences finished).
   * For infinite iterators, this typically only happens when stopped explicitly.
   */
  @Override
  protected void onFinished() {
    // If we naturally finish (no active states), clean up any remaining finished sequences
    // This is mostly a safety net since batch() already handles cleanup
    seqIdToState
      .values()
      .stream()
      .filter(state -> state.getFinishReason() != null)
      .forEach(state -> cleanupState(state));

    seqIdToState.clear();
    firstTokenEmitted.clear();
    seqIdToBatchPos.clear();
  }

  /**
   * Returns the next output token.
   * Each call returns one token from one conversation.
   * Must call hasNext() before calling this method.
   *
   * @return The next LlamaOutput with sequence ID and token text
   * @throws java.util.NoSuchElementException if no more outputs are available
   */
  @Override
  public LlamaOutput next() {
    if (currentOutputIndex >= currentOutputs.size()) {
      throw new java.util.NoSuchElementException(
        "No more outputs available. Call hasNext() before next()."
      );
    }
    return currentOutputs.get(currentOutputIndex++);
  }

  /**
   * Frees resources used by this iterator.
   * This stops the iterator (cleaning up all sequences, which frees their speculative scratch)
   * before freeing the batch. Idempotent — safe to call alongside {@link #close()}.
   */
  public void free() {
    if (freed) {
      return;
    }
    freed = true;
    stop();
    for (FusedDualBatch dual : dualScratch.values()) {
      dual.free();
    }
    dualScratch.clear();
    batch.free();
  }

  /** AutoCloseable hook for try-with-resources; delegates to {@link #free()}. */
  @Override
  public void close() {
    free();
  }

  /**
   * Internal cleanup honoring the state's {@link ConversationState#isRetainKv() retainKv} flag:
   * natural completion (finished states, immediate prompt finish, onFinished) retains the KV
   * when the state was marked. Teardown paths that invalidate the cache ({@link #stop()},
   * decode errors) and explicit {@code removeState(id, false)} force the wipe instead via
   * {@link #cleanupState(ConversationState, boolean)}.
   */
  private void cleanupState(ConversationState state) {
    cleanupState(state, state.isRetainKv());
  }

  private void cleanupState(ConversationState state, boolean keepKv) {
    int sequenceId = state.getSequenceId();
    if (!keepKv) {
      context.getMemory().seqRm(sequenceId, -1, -1);
      context.stateCheckpoints().clear(sequenceId);
      if (state.isDFlash()) {
        state.getDFlashDraft().trim(sequenceId, 0);
      }
    }
    // Free the speculative state's persistent native scratch (idempotent: null-on-free, so the
    // common path of removal-then-stop never double-frees). Non-speculative states have none.
    if (state.isSpeculative()) {
      state.freeSpeculativeScratch();
    }
    firstTokenEmitted.remove(sequenceId);
    seqIdToBatchPos.remove(sequenceId);
  }
}
