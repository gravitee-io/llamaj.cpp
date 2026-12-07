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

import static io.gravitee.llama.cpp.cxx.CxxParam.BATCH_EXT;
import static io.gravitee.llama.cpp.cxx.CxxParam.CONST_MODEL;
import static io.gravitee.llama.cpp.cxx.CxxParam.CTX;
import static io.gravitee.llama.cpp.cxx.CxxParam.INT32;
import static io.gravitee.llama.cpp.cxx.CxxParam.POOL_SPAN_TYPE;
import static io.gravitee.llama.cpp.cxx.CxxParam.UINT32;
import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_BOOLEAN;
import static java.lang.foreign.ValueLayout.JAVA_FLOAT;
import static java.lang.foreign.ValueLayout.JAVA_INT;

import io.gravitee.llama.cpp.cxx.CxxFunction;
import io.gravitee.llama.cpp.cxx.CxxFunctions;
import io.gravitee.llama.cpp.platform.PlatformResolver;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * MTP "nextn" self-speculation, EAGLE3 layer-input extraction, pool spans (one pooled output per
 * span of a sequence, and the span roles a joint decision head such as clef reads), and the label
 * texts of a decision model.
 *
 * <p>MTP and EAGLE3 are part of the public C API ({@code llama.h}) since llama.cpp v1.0.0 and
 * go through the jextract bindings in {@link LlamaRuntime}. {@link #available()} and
 * {@link #eagle3Available()} still check that the loaded {@code libllama} exports them, so a
 * native library from an older release (e.g. via {@code LLAMA_CPP_LIB_PATH}) is refused up front.
 *
 * <p>Pool spans and the decision labels stay in llama.cpp's <b>staging</b> header
 * ({@code src/llama-ext.h}), which is not inside an {@code extern "C"} block: they are exported
 * under <b>C++-mangled</b> names (Itanium ABI, identical on macOS-arm64 and Linux-x86_64) that
 * jextract cannot bind, so each is declared as a {@link CxxFunction} and resolved through
 * {@link io.gravitee.llama.cpp.cxx}. If upstream changes a signature the mangled symbol vanishes
 * and {@link #poolSpansAvailable()} / {@link #decisionAvailable()} /
 * {@link #decisionLabelsAvailable()} return {@code false}; {@code LlamaExtSymbolsTest} locks the
 * derived manglings.
 *
 * @author GraviteeSource Team
 */
public final class LlamaExt {

  private LlamaExt() {}

  // MTP (nextn) self-speculation group, C symbols of llama.h.
  static final List<String> MTP_GROUP = List.of(
    "llama_set_embeddings_nextn",
    "llama_get_embeddings_nextn_ith",
    "llama_get_ctx_other"
  );

  // EAGLE3 layer-input extraction group, C symbols of llama.h.
  static final List<String> EAGLE3_GROUP = List.of(
    "llama_set_embeddings_layer_inp",
    "llama_get_embeddings_layer_inp",
    "llama_get_embeddings_nextn",
    "llama_model_target_layer_ids",
    "llama_model_target_layer_ids_n"
  );

  // Pool span staging symbols (C++-mangled): spans, their role for a joint decision head, results.
  static final CxxFunction BATCH_EXT_SET_POOL_SPAN = CxxFunction.of(
    "llama_batch_ext_set_pool_span",
    JAVA_BOOLEAN,
    BATCH_EXT,
    INT32,
    INT32
  );
  static final CxxFunction BATCH_EXT_SET_POOL_SPAN_TYPE = CxxFunction.of(
    "llama_batch_ext_set_pool_span_type",
    JAVA_BOOLEAN,
    BATCH_EXT,
    INT32,
    POOL_SPAN_TYPE
  );
  static final CxxFunction GET_EMBEDDINGS_POOL_SPAN = CxxFunction.of(
    "llama_get_embeddings_pool_span",
    ADDRESS,
    CTX,
    INT32
  );
  static final CxxFunction MODEL_DECISION_LABEL = CxxFunction.of(
    "llama_model_decision_label",
    ADDRESS,
    CONST_MODEL,
    UINT32
  );

  static final List<CxxFunction> POOL_SPAN_GROUP = List.of(
    BATCH_EXT_SET_POOL_SPAN,
    GET_EMBEDDINGS_POOL_SPAN
  );

  static final List<CxxFunction> DECISION_GROUP = List.of(
    BATCH_EXT_SET_POOL_SPAN,
    BATCH_EXT_SET_POOL_SPAN_TYPE,
    GET_EMBEDDINGS_POOL_SPAN
  );

  static final List<CxxFunction> DECISION_LABELS_GROUP = List.of(
    MODEL_DECISION_LABEL
  );

  private static boolean exported(String symbol) {
    return SymbolLookup.loaderLookup().find(symbol).isPresent();
  }

  private static boolean allExported(List<String> group) {
    return group.stream().allMatch(LlamaExt::exported);
  }

  private static String report(List<String> group) {
    StringBuilder sb = new StringBuilder();
    for (String symbol : group) {
      if (!sb.isEmpty()) {
        sb.append('\n');
      }
      sb
        .append(String.format("%-32s: ", symbol))
        .append(exported(symbol) ? "RESOLVED" : "MISSING");
    }
    return sb.toString();
  }

  /* ---------------------------------- public API ---------------------------------- */

  /**
   * True if the loaded {@code libllama} exports every MTP (nextn) function. When false, the
   * loaded llama.cpp build predates the public nextn API: do not attempt MTP against it.
   */
  public static boolean available() {
    return allExported(MTP_GROUP);
  }

  /** Per-symbol resolution report for the MTP group. */
  public static String resolutionReport() {
    return report(MTP_GROUP);
  }

  /** True if the loaded {@code libllama} exports every EAGLE3 function. */
  public static boolean eagle3Available() {
    return allExported(EAGLE3_GROUP);
  }

  /** Per-symbol resolution report for the EAGLE3 group. */
  public static String eagle3ResolutionReport() {
    return report(EAGLE3_GROUP);
  }

  /** True if the pool span staging symbols resolved against the loaded {@code libllama}. */
  public static boolean poolSpansAvailable() {
    return CxxFunctions.allResolve(POOL_SPAN_GROUP);
  }

  /** Per-symbol resolution report for the pool span staging group. */
  public static String poolSpansResolutionReport() {
    return CxxFunctions.report(POOL_SPAN_GROUP);
  }

  /** True if the staging symbols a joint decision head (clef) needs resolved against the loaded {@code libllama}. */
  public static boolean decisionAvailable() {
    return CxxFunctions.allResolve(DECISION_GROUP);
  }

  /** Per-symbol resolution report for the decision staging group. */
  public static String decisionResolutionReport() {
    return CxxFunctions.report(DECISION_GROUP);
  }

  /** True if the decision-label staging symbol resolved against the loaded {@code libllama}. */
  public static boolean decisionLabelsAvailable() {
    return CxxFunctions.allResolve(DECISION_LABELS_GROUP);
  }

  /** Per-symbol resolution report for the decision-label staging group. */
  public static String decisionLabelsResolutionReport() {
    return CxxFunctions.report(DECISION_LABELS_GROUP);
  }

  /**
   * The label text of each option of a decision model ({@code <arch>.decision.labels}), in option
   * order; empty if the model declares none.
   */
  public static List<String> decisionLabels(LlamaModel model) {
    var labels = new ArrayList<String>();
    for (int i = 0; ; i++) {
      MemorySegment ptr = (MemorySegment) CxxFunctions.call(
        MODEL_DECISION_LABEL,
        model.segment,
        i
      );
      if (ptr == null || ptr.equals(MemorySegment.NULL)) {
        return List.copyOf(labels);
      }
      labels.add(ptr.reinterpret(Long.MAX_VALUE).getString(0));
    }
  }

  /**
   * Tag entry {@code idx} of an extended batch with the role a joint decision head reads, on top
   * of the pool spans of llama.cpp v1.1.1: a run of consecutive entries with the same role other
   * than {@link DecisionOrder#NONE} is one span, opened with {@link #setPoolSpan} and typed with
   * {@link #setPoolSpanType}. Spans are numbered from 1 in batch order; read the score of an
   * option span with {@link #getEmbeddingsPoolSpan}{@code (ctx, span, 1)}. Tag the entries in
   * index order; a batch filled again from index 0 starts over.
   *
   * @return false if the index is out of the batch
   * @deprecated use {@link #setPoolSpan} and {@link #setPoolSpanType}
   */
  @Deprecated(since = "2.13.0")
  public static boolean setDecisionOrder(
    MemorySegment batchExt,
    int idx,
    DecisionOrder order
  ) {
    synchronized (DECISION_RUNS) {
      DecisionRun run = DECISION_RUNS.computeIfAbsent(batchExt.address(), a ->
        new DecisionRun()
      );
      int span = run.tag(idx, order);
      if (run.opened && !setPoolSpanType(batchExt, span, order)) {
        return false;
      }
      return setPoolSpan(batchExt, idx, span);
    }
  }

  static final class DecisionRun {

    private int lastIdx = -1;
    private DecisionOrder lastOrder = DecisionOrder.NONE;
    private int spans = 0;
    boolean opened;

    int tag(int idx, DecisionOrder order) {
      if (idx <= lastIdx) {
        lastIdx = -1;
        lastOrder = DecisionOrder.NONE;
        spans = 0;
      }
      opened =
        order != DecisionOrder.NONE &&
        (idx != lastIdx + 1 || order != lastOrder);
      if (opened) {
        spans++;
      }
      lastIdx = idx;
      lastOrder = order;
      return order == DecisionOrder.NONE ? 0 : spans;
    }
  }

  private static final int TRACKED_DECISION_BATCHES = 64;

  private static final Map<Long, DecisionRun> DECISION_RUNS =
    new LinkedHashMap<>(16, 0.75f, true) {
      @Override
      protected boolean removeEldestEntry(Map.Entry<Long, DecisionRun> eldest) {
        return size() > TRACKED_DECISION_BATCHES;
      }
    };

  /**
   * Put entry {@code idx} of an extended batch in pool span {@code span} ({@code 0} = no span). A
   * span is one run of entries of one sequence, spans do not overlap, and a batch with spans is
   * read in one ubatch. With mean, cls or last pooling each span is pooled instead of each
   * sequence ({@link #getEmbeddingsPoolSpan}).
   *
   * @return false if the index is out of the batch or the span is negative
   */
  public static boolean setPoolSpan(MemorySegment batchExt, int idx, int span) {
    return (boolean) CxxFunctions.call(
      BATCH_EXT_SET_POOL_SPAN,
      batchExt,
      idx,
      span
    );
  }

  /**
   * Set the role a joint decision head reads for pool span {@code span} (&gt; 0), as the native
   * {@code llama_pool_span_type} ({@link DecisionOrder#nativeValue()}). An option span belongs to
   * the last question span before it.
   *
   * @return false if the span or the role is out of range
   */
  public static boolean setPoolSpanType(
    MemorySegment batchExt,
    int span,
    DecisionOrder type
  ) {
    return (boolean) CxxFunctions.call(
      BATCH_EXT_SET_POOL_SPAN_TYPE,
      batchExt,
      span,
      type.nativeValue()
    );
  }

  /**
   * The result of pool span {@code span} of the last batch: {@code n} pooled values, or the score
   * of an option span of a decision head ({@code n = 1}); {@code null} if the batch had no such
   * span.
   */
  public static float[] getEmbeddingsPoolSpan(
    LlamaContext ctx,
    int span,
    int n
  ) {
    MemorySegment ptr = (MemorySegment) CxxFunctions.call(
      GET_EMBEDDINGS_POOL_SPAN,
      ctx.segment,
      span
    );
    if (ptr == null || ptr.equals(MemorySegment.NULL)) {
      return null;
    }
    return ptr.reinterpret((long) n * Float.BYTES).toArray(JAVA_FLOAT);
  }

  /**
   * Turn on extraction of a context's pre-final-norm "nextn" hidden state (the MTP seed / the
   * EAGLE3 encoder output). {@code masked=false} stores rows densely by token position.
   */
  public static void setEmbeddingsNextn(
    LlamaContext ctx,
    boolean value,
    boolean masked
  ) {
    LlamaRuntime.llama_set_embeddings_nextn(ctx.segment, value, masked);
  }

  /**
   * Read the nextn hidden state for output row {@code i} as {@code nEmbd} floats. On a draft
   * (MTP/EAGLE3) context this is the seed for chaining the next draft token.
   */
  public static float[] getEmbeddingsNextnIth(
    LlamaContext ctx,
    int i,
    int nEmbd
  ) {
    MemorySegment ptr = LlamaRuntime.llama_get_embeddings_nextn_ith(
      ctx.segment,
      i
    );
    if (ptr == null || ptr.equals(MemorySegment.NULL)) {
      throw new LlamaException("no nextn embeddings at row " + i);
    }
    return ptr.reinterpret((long) nEmbd * Float.BYTES).toArray(JAVA_FLOAT);
  }

  /** The context this one was linked to via {@code ctx_other} (target for an MTP/EAGLE3 draft). */
  public static MemorySegment getCtxOther(LlamaContext ctx) {
    return LlamaRuntime.llama_get_ctx_other(ctx.segment);
  }

  /** Enable/disable capture of a target layer's input hidden state (EAGLE3 feature source). */
  public static void setEmbeddingsLayerInp(
    LlamaContext ctx,
    int layer,
    boolean value
  ) {
    LlamaRuntime.llama_set_embeddings_layer_inp(ctx.segment, layer, value);
  }

  /**
   * Raw pointer to the captured input hidden states of {@code layer} for the last decode:
   * {@code [n_tokens, n_embd]} floats. Caller reinterprets with the right size.
   */
  public static MemorySegment getEmbeddingsLayerInp(
    LlamaContext ctx,
    int layer
  ) {
    MemorySegment ptr = LlamaRuntime.llama_get_embeddings_layer_inp(
      ctx.segment,
      layer
    );
    if (ptr == null || ptr.equals(MemorySegment.NULL)) {
      throw new LlamaException("layer " + layer + " input not extracted");
    }
    return ptr;
  }

  /**
   * Raw pointer to the full nextn (pre-norm) embeddings buffer of the last encode/decode, one
   * {@code n_embd} row per output. EAGLE3 reads the encoder's g_embd rows from here.
   */
  public static MemorySegment getEmbeddingsNextnAll(LlamaContext ctx) {
    MemorySegment ptr = LlamaRuntime.llama_get_embeddings_nextn(ctx.segment);
    if (ptr == null || ptr.equals(MemorySegment.NULL)) {
      throw new LlamaException("no nextn embeddings buffer");
    }
    return ptr;
  }

  /**
   * The target-layer indices an EAGLE3/DFlash draft model was trained to consume
   * (empty for non-draft models).
   */
  public static int[] targetLayerIds(LlamaModel model) {
    int n = LlamaRuntime.llama_model_target_layer_ids_n(model.segment);
    if (n <= 0) {
      return new int[0];
    }
    MemorySegment ptr = LlamaRuntime.llama_model_target_layer_ids(
      model.segment
    );
    return ptr.reinterpret((long) n * Integer.BYTES).toArray(JAVA_INT);
  }

  /**
   * The head of a DFlash draft model as the loader picked it, the native
   * {@code llama_dflash_variant}: {@code 0} dflash, {@code 1} dflash2, {@code 2} dspark,
   * {@code 3} lilicorr, {@code -1} for a model that is not a DFlash draft.
   */
  public static int dflashVariant(LlamaModel model) {
    return LlamaRuntime.llama_model_dflash_variant(model.segment);
  }

  /**
   * The number of candidate tokens a DFlash2 draft keeps per block position, as the loader read it;
   * {@code 0} if the model has no selector head.
   */
  public static int dflashSelectorTopK(LlamaModel model) {
    return LlamaRuntime.llama_model_dflash_selector_top_k(model.segment);
  }

  /* ---------------- jextract-struct helper (not a staging symbol) ---------------- */

  private static final String BASE_PKG =
    "io.gravitee.llama.cpp." + PlatformResolver.platform().getPackage() + ".";

  // Cached once as a MethodHandle so the JIT can inline the invocation (near-zero overhead in the
  // hot path); a per-call reflective lookup would otherwise dominate a 1-layer MTP decode.
  private static final java.lang.invoke.MethodHandle BATCH_EMBD_SETTER =
    resolveBatchEmbdSetter();

  private static java.lang.invoke.MethodHandle resolveBatchEmbdSetter() {
    try {
      Class<?> clazz = Class.forName(BASE_PKG + "llama_batch");
      return java.lang.invoke.MethodHandles.publicLookup().findStatic(
        clazz,
        "embd",
        java.lang.invoke.MethodType.methodType(
          void.class,
          MemorySegment.class,
          MemorySegment.class
        )
      );
    } catch (ReflectiveOperationException e) {
      return null;
    }
  }

  /**
   * Set a batch's {@code embd} field pointer without clearing its {@code token} field — producing
   * the dual token+embd batch MTP/EAGLE3 need (native {@code llama_batch_init} allocates only one
   * of the two arrays). Uses the jextract-generated {@code llama_batch} struct accessor
   * (resolved once, cached).
   */
  public static void setBatchEmbd(LlamaBatch batch, MemorySegment embd) {
    if (BATCH_EMBD_SETTER == null) {
      throw new LlamaException("llama_batch.embd accessor not resolvable");
    }
    try {
      BATCH_EMBD_SETTER.invokeExact(batch.segment, embd);
    } catch (Throwable t) {
      throw new LlamaException("failed to set llama_batch.embd", t);
    }
  }

  /**
   * Set a pointer field of a {@code llama_batch} struct by name ({@code token}, {@code pos},
   * {@code n_seq_id}, {@code seq_id}, {@code logits}, {@code embd}) — used to build the raw
   * embd-only encoder batches EAGLE3 needs (all other arrays NULL so the native side
   * auto-fills them).
   */
  public static void setBatchPointer(
    LlamaBatch batch,
    String field,
    MemorySegment value
  ) {
    LlamaRuntime.invoke(
      "llama_batch",
      field,
      new Class<?>[] { MemorySegment.class, MemorySegment.class },
      batch.segment,
      value
    );
  }

  /** Set a {@code llama_batch}'s {@code n_tokens} field directly (raw encoder batches). */
  public static void setBatchNTokens(LlamaBatch batch, int nTokens) {
    LlamaRuntime.invoke(
      "llama_batch",
      "n_tokens",
      new Class<?>[] { MemorySegment.class, int.class },
      batch.segment,
      nTokens
    );
  }
}
