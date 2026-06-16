#include "models.h"

// =============================================================================
// TERSE: Terse-micro architecture support.
//
// Base template: qwen3moe (GQA + per-head QK-norm applied before RoPE + MoE).
// Borrowed from deepseek2: aux-free expert routing bias (exp_probs_b) and the
// mixed dense/MoE per-layer pattern.
//
// Terse-specific deltas vs qwen3moe (each marked "// TERSE:" below):
//   1. ReLU^2 FFN (LLM_FFN_RELU_SQR) instead of SwiGLU, for BOTH dense FFN layers
//      and each MoE expert. PyTorch source: terse/model/ffn.py
//         gate = relu(gate_proj(x))^2 ; out = down_proj(gate * up_proj(x))
//   2. DeepSeek-V3 aux-free routing. PyTorch source: terse/model/moe.py
//         logits = gate(x) + expert_bias
//         topk_w, topk_i = topk(logits, top_k)      # selection uses biased logits
//         topk_w = softmax(topk_w)                  # softmax over the SELECTED biased logits
//      => implemented with gating_op = SOFTMAX_WEIGHT and exp_probs_b passed as the bias,
//         which selects top-k on (logits + exp_probs_b) and softmaxes the selected logits.
//      (See the "exp_probs_b semantics" note in TERSE_IMPL_NOTES.md.)
//   3. Mixed dense/MoE layers. PyTorch source: terse/model/config.py -> moe_layers
//      (odd indices by default). The converter records these in the GGUF array
//      "terse.expert_layers", but here we detect dense-vs-MoE purely from tensor
//      presence (layer.ffn_gate_inp != nullptr => MoE), mirroring how deepseek2
//      distinguishes its leading dense layers from MoE layers.
//   4. Tied embeddings: LM head reuses token_embd (no separate output.weight).
//   5. RoPE is GPT-J/NORM style (set in llama_model_rope_type), NOT NeoX.
// =============================================================================

void llama_model_terse::load_arch_hparams(llama_model_loader & ml) {
    // RMSNorm epsilon (terse.attention.layer_norm_rms_epsilon).
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

    // TERSE: the converter does NOT emit expert_feed_forward_length. Each Terse expert is a
    // full TerseFFN with intermediate dim == feed_forward_length (n_ff). qwen3moe would default
    // n_ff_exp to n_ff/n_expert_used here, which is WRONG for Terse — leave n_ff_exp = 0 so
    // load_arch_tensors falls back to the full n_ff.
    ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp, false);

    // n_layer, n_head, n_head_kv, n_embd, n_ff, n_expert, n_expert_used, key/value length,
    // rope.freq_base, context_length, vocab_size are all read by the generic load_hparams().

    type = LLM_TYPE_UNKNOWN; // terse-micro; size label is informational only
}

void llama_model_terse::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    // TERSE: each expert FFN uses the full feed_forward_length (n_ff), not n_ff/n_expert_used.
    const int64_t n_ff_exp = hparams.n_ff_exp ? hparams.n_ff_exp : n_ff;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    // TERSE: tied embeddings. The converter emits NO output.weight; reuse token_embd as the LM head.
    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    if (n_expert == 0) {
        throw std::runtime_error("n_expert must be > 0 for TERSE");
    }
    if (n_expert_used == 0) {
        throw std::runtime_error("n_expert_used must be > 0 for TERSE");
    }

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);

        // GQA q/k/v/o. q dim = n_embd_head_k * n_head ; k/v dim = n_embd_gqa (= n_head_kv * head_dim).
        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_gqa, n_embd_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        // TERSE: per-head QK-norm (RMSNorm over head_dim), applied before RoPE (same as qwen3moe).
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);

        // TERSE: mixed dense/MoE. Probe for the router tensor; if absent the layer is dense.
        // This matches the converter, which only emits ffn_gate_inp for layers in expert_layers.
        ggml_tensor * gate_inp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i), {n_embd, n_expert}, TENSOR_NOT_REQUIRED);

        if (gate_inp == nullptr) {
            // ---- Dense ReLU^2 FFN ----
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd,   n_ff}, 0);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff}, 0);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {  n_ff, n_embd}, 0);
        } else {
            // ---- MoE ReLU^2 experts + aux-free routing ----
            layer.ffn_gate_inp = gate_inp;
            // TERSE: aux-free routing bias (DeepSeek-V3). Converter name: blk.N.exp_probs_b.bias.
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias", i), {n_expert}, TENSOR_NOT_REQUIRED);

            // Stacked 3D expert tensors, n_expert outermost (matches converter torch.stack(dim=0)).
            layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {  n_embd, n_ff_exp, n_expert}, 0);
            layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {  n_embd, n_ff_exp, n_expert}, 0);
            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp,   n_embd, n_expert}, 0);
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_terse::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

llama_model_terse::graph::graph(const llama_model & model, const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(n_embd_head == n_rot);

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    // inp_pos - contains the positions
    ggml_tensor * inp_pos = build_inp_pos();

    auto * inp_attn = build_attn_inp_kv();

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;

        // attn pre-norm
        cur = build_norm(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self-attention (GQA + per-head QK-norm before RoPE)
        {
            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                    n_embd_head, n_head, n_head_kv, il);

            // TERSE: per-head RMSNorm on Q/K BEFORE RoPE (matches terse/model/attention.py).
            Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, NULL, LLM_NORM_RMS, il);
            cb(Qcur, "Qcur_normed", il);

            Qcur = ggml_rope_ext(
                    ctx0, Qcur, inp_pos, nullptr,
                    n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);

            Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, NULL, LLM_NORM_RMS, il);
            cb(Kcur, "Kcur_normed", il);

            Kcur = ggml_rope_ext(
                    ctx0, Kcur, inp_pos, nullptr,
                    n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            cur = build_attn(inp_attn,
                    model.layers[il].wo, model.layers[il].wo_b, model.layers[il].wo_s,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f/sqrtf(float(n_embd_head)), il);
        }

        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // ffn pre-norm
        cur = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        // TERSE: dense vs MoE chosen per layer by tensor presence (ffn_gate_inp present => MoE).
        if (model.layers[il].ffn_gate_inp == nullptr) {
            // ---- Dense ReLU^2 FFN: down( relu(gate(x))^2 * up(x) ) ----
            // LLM_FFN_RELU_SQR + LLM_FFN_PAR: gate branch -> relu -> sqr, then multiplied by up.
            cur = build_ffn(cur,
                    model.layers[il].ffn_up,   NULL, NULL,
                    model.layers[il].ffn_gate, NULL, NULL,
                    model.layers[il].ffn_down, NULL, NULL,
                    NULL,
                    LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
            cb(cur, "ffn_out", il);
        } else {
            // ---- MoE ReLU^2 experts with DeepSeek-V3 aux-free routing ----
            // TERSE: replicate terse/model/moe.py EXACTLY:
            //     logits = gate(x) + expert_bias            # biased logits
            //     topk_w, topk_i = topk(logits, top_k)      # selection on biased logits
            //     topk_w = softmax(topk_w)                  # softmax over the SELECTED biased logits
            //
            // build_moe_ffn with gating_op = SOFTMAX_WEIGHT does: probs = logits (raw),
            // selection = top_k(probs [+ exp_probs_b]), weights = softmax(get_rows(probs, sel)).
            // To make the weights use the *biased* logits (as Terse does, not the unbiased ones),
            // we precompute biased_logits = gate_inp(x) + exp_probs_b here and pass it as probs_in,
            // with exp_probs_b = nullptr so the bias is not double-added. This yields:
            //   selection = top_k(biased_logits)  and  weights = softmax(selected biased_logits)
            // which matches the PyTorch reference exactly.
            // norm_w = false: moe.py applies no post-softmax renormalization. No shared expert.
            ggml_tensor * router_logits = build_lora_mm(model.layers[il].ffn_gate_inp, cur); // [n_expert, n_tokens]
            cb(router_logits, "ffn_moe_logits", il);

            ggml_tensor * biased_logits = router_logits;
            if (model.layers[il].ffn_exp_probs_b != nullptr) {
                // TERSE: aux-free per-expert bias added to router logits before top-k AND softmax.
                biased_logits = ggml_add(ctx0, router_logits, model.layers[il].ffn_exp_probs_b);
                cb(biased_logits, "ffn_moe_logits_biased", il);
            }

            ggml_tensor * moe_out = build_moe_ffn(cur,
                    model.layers[il].ffn_gate_inp,
                    model.layers[il].ffn_up_exps,
                    model.layers[il].ffn_gate_exps,
                    model.layers[il].ffn_down_exps,
                    /* exp_probs_b */ nullptr,            // bias already folded into probs_in
                    n_expert, n_expert_used,
                    LLM_FFN_RELU_SQR, /* norm_w */ false,
                    /* w_scale */ 0.0f,
                    LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT,
                    il,
                    /* probs_in */ biased_logits);
            cb(moe_out, "ffn_moe_out", il);
            cur = moe_out;
        }

        cur = ggml_add(ctx0, cur, ffn_inp);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    cur = inpL;

    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // TERSE: tied LM head (model.output aliases token_embd when no output.weight was present).
    cur = build_lora_mm(model.output, cur, model.output_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}
