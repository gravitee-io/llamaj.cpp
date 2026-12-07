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

import static org.assertj.core.api.Assertions.assertThat;

import io.gravitee.llama.cpp.cxx.CxxParam;
import org.junit.jupiter.api.Test;

/**
 * Locks the derived Itanium mangling of the staging (pool span, decision label) symbols against the
 * names exported by libllama, and checks the reports name every MTP/EAGLE3 C symbol. Pure string logic — no native lib needed —
 * so a typo in a signature declaration fails fast in any environment. Whether the symbols
 * actually resolve against the bundled build is asserted separately by
 * {@code MtpEagle3SpeculativeTest#staging_symbols_resolve_against_bundled_llama_cpp}.
 *
 * @author GraviteeSource Team
 */
class LlamaExtSymbolsTest {

  @Test
  void derived_symbols_match_libllama_exports() {
    assertThat(LlamaExt.BATCH_EXT_SET_POOL_SPAN.symbol()).isEqualTo(
      "_Z29llama_batch_ext_set_pool_spanP15llama_batch_extii"
    );
    assertThat(LlamaExt.BATCH_EXT_SET_POOL_SPAN_TYPE.symbol()).isEqualTo(
      "_Z34llama_batch_ext_set_pool_span_typeP15llama_batch_exti20llama_pool_span_type"
    );
    assertThat(LlamaExt.GET_EMBEDDINGS_POOL_SPAN.symbol()).isEqualTo(
      "_Z30llama_get_embeddings_pool_spanP13llama_contexti"
    );

    assertThat(CxxParam.DECISION_ORDER.mangle()).isEqualTo(
      CxxParam.POOL_SPAN_TYPE.mangle()
    );
    assertThat(LlamaExt.MODEL_DECISION_LABEL.symbol()).isEqualTo(
      "_Z26llama_model_decision_labelPK11llama_modelj"
    );
  }

  @Test
  void resolution_report_names_every_declared_symbol() {
    // Every declared symbol appears in its report, resolved or not.
    String mtp = LlamaExt.resolutionReport();
    assertThat(mtp)
      .contains("llama_set_embeddings_nextn")
      .contains("llama_get_embeddings_nextn_ith")
      .contains("llama_get_ctx_other");

    String eagle3 = LlamaExt.eagle3ResolutionReport();
    assertThat(eagle3)
      .contains("llama_set_embeddings_layer_inp")
      .contains("llama_get_embeddings_layer_inp")
      .contains("llama_get_embeddings_nextn")
      .contains("llama_model_target_layer_ids");

    assertThat(LlamaExt.decisionResolutionReport())
      .contains("llama_batch_ext_set_pool_span")
      .contains("llama_batch_ext_set_pool_span_type")
      .contains("llama_get_embeddings_pool_span");
    assertThat(LlamaExt.poolSpansResolutionReport())
      .contains("llama_batch_ext_set_pool_span")
      .contains("llama_get_embeddings_pool_span");
    assertThat(LlamaExt.decisionLabelsResolutionReport()).contains(
      "llama_model_decision_label"
    );
  }

  @Test
  void decision_order_maps_each_run_of_one_role_to_a_pool_span() {
    var Q = DecisionOrder.QUESTION_CHOICE;
    var O = DecisionOrder.OPTION;
    var N = DecisionOrder.NONE;
    var run = new LlamaExt.DecisionRun();
    assertThat(run.tag(0, Q)).isEqualTo(1);
    assertThat(run.opened).isTrue();
    assertThat(run.tag(1, N)).isZero();
    assertThat(run.tag(2, O)).isEqualTo(2);
    assertThat(run.tag(3, O)).isEqualTo(2);
    assertThat(run.opened).isFalse();
    assertThat(run.tag(4, Q)).isEqualTo(3);
    assertThat(run.tag(6, Q)).isEqualTo(4);
    assertThat(run.opened).isTrue();
    assertThat(run.tag(0, O)).isEqualTo(1);
  }
}
