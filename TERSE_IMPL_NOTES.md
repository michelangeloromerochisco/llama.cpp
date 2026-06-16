# TERSE architecture (`LLM_ARCH_TERSE`) — implementation notes

Adds load + inference support for the **Terse-micro** GGUF (`general.architecture = "terse"`)
to this llama.cpp clone. Base template = `LLM_ARCH_QWEN3MOE`; aux-free routing and mixed
dense/MoE layers were borrowed from `LLM_ARCH_DEEPSEEK2`.

> **NOT COMPILED.** No C++ toolchain was available. Every edit mirrors an existing, working
> arch as closely as possible. Compile-fix is expected; the UNSURE section lists the most
> likely spots.

---

## Source of truth studied

PyTorch model (math): `LLM/terse/terse/model/` — `terse_model.py`, `block.py`, `attention.py`,
`ffn.py`, `moe.py`, `config.py`, `rmsnorm.py`, `rope.py`.
Converter (tensor names + metadata): `LLM/terse/terse/export/gguf_llamacpp.py`.

Key facts extracted:
- Block: `h = x + attn(attn_norm(x)); out = h + ffn(ffn_norm(h))` (pre-norm). Standard.
- Attention: GQA (`n_head=12`, `n_head_kv=3`, `head_dim=128`, `n_embd=1536`). Per-head RMSNorm
  on Q and K **before** RoPE. RoPE via `view_as_complex` on **adjacent pairs** (GPT-J/interleaved).
- FFN (dense AND each expert): `down( relu(gate(x))^2 * up(x) )` — **ReLU-squared, gated**.
- MoE routing (DeepSeek-V3 aux-free): `logits = gate(x) + expert_bias`; `topk` on the **biased**
  logits; `softmax` over the **selected biased** logits (no full-vocab softmax, no renormalization,
  no shared expert).
- Mixed layers: odd-indexed layers are MoE, even are dense (`config.moe_layers`).
- Tied embeddings: LM head = `token_embd` (converter emits NO `output.weight`).
- MTP head and the EMA bookkeeping buffer are dropped by the converter — ignored here.

---

## Files changed

| File | Change |
|------|--------|
| `src/llama-arch.h` | Added `LLM_ARCH_TERSE` to the `llm_arch` enum (before `LLM_ARCH_UNKNOWN`). |
| `src/llama-arch.cpp` | Added `{ LLM_ARCH_TERSE, "terse" }` to `LLM_ARCH_NAMES`. |
| `src/llama-graph.cpp` | Implemented the gated squared-ReLU branch in `build_moe_ffn` (was `GGML_ABORT`). |
| `src/llama-model.cpp` | Factory case (`LLM_ARCH_TERSE -> llama_model_terse`); rope type = `NORM`. |
| `src/models/models.h` | Declared `struct llama_model_terse`. |
| `src/models/terse.cpp` | **New file**: `load_arch_hparams`, `load_arch_tensors`, `build_arch_graph` + graph. |

`src/CMakeLists.txt` already globs `models/*.cpp`, so `terse.cpp` is picked up automatically on
a fresh CMake **configure** (no CMake edit needed).

### Note on this llama.cpp version's structure
This clone uses the **global** tensor-name map (`LLM_TENSOR_NAMES`) and a **global** tensor-info
map (`LLM_TENSOR_INFOS`) in `llama-arch.cpp` — there is **no per-arch tensor-name table** to add.
All tensors Terse needs (`token_embd`, `output_norm`, `attn_*`, `attn_q_norm`, `attn_k_norm`,
`ffn_norm`, `ffn_gate/up/down`, `ffn_gate_inp`, `exp_probs_b`, `ffn_gate/up/down_exps`) are already
registered globally. Per-arch behavior lives entirely in the `llama_model_terse` class.

### Note on KV metadata keys
The `LLM_KV` system substitutes the arch name into `"%s.<key>"`, so the converter's `terse.*`
keys (`terse.block_count`, `terse.attention.head_count`, …) map 1:1 onto the standard typed
`add_*` writer methods. **No converter change is required.** The generic `load_hparams()` reads:
`block_count, context_length, embedding_length, feed_forward_length, attention.head_count,
attention.head_count_kv, attention.key_length, attention.value_length, vocab_size, expert_count,
expert_used_count, rope.freq_base`. `terse.attention.layer_norm_rms_epsilon` is read in
`load_arch_hparams`.

---

## Each Terse delta and how it was implemented

1. **ReLU² FFN (dense)** — `terse.cpp` graph, dense branch:
   `build_ffn(..., LLM_FFN_RELU_SQR, LLM_FFN_PAR, il)`. Traced through `build_ffn`: with a gate
   present and `LLM_FFN_PAR`, the `RELU_SQR` case does `relu(gate)` then `sqr`, and because that
   case does **not** flip `type_gate` to `SEQ`, the later `gate && PAR` block multiplies by the up
   projection — giving exactly `down(relu(gate(x))^2 * up(x))`. No custom op needed for dense.

2. **ReLU² FFN (experts)** — `llama-graph.cpp`, `build_moe_ffn`:
   The `LLM_FFN_RELU_SQR` case with `has_gate == true` previously
   `GGML_ABORT("gated squared relu not implemented")`. Replaced with
   `cur = relu(cur); cur = sqr(cur); cur = ggml_mul(cur, up);` (mirrors the dense PAR path).
   This is the single shared-code change; it only runs when an arch requests gated RELU_SQR, so it
   does not affect other archs.

3. **Aux-free MoE routing** — `terse.cpp` graph, MoE branch:
   Precompute `biased_logits = ffn_gate_inp(x) + exp_probs_b` in the graph, then call
   `build_moe_ffn(..., exp_probs_b = nullptr, gating_op = SOFTMAX_WEIGHT, probs_in = biased_logits)`.
   With `SOFTMAX_WEIGHT`: `probs = probs_in` (the biased logits), selection = `top_k(probs)`,
   weights = `softmax(get_rows(probs, selected))`. This reproduces `moe.py` exactly: top-k on
   biased logits, softmax over the **selected biased** logits. `norm_w = false`, `w_scale = 0`
   (no renormalization, no scaling). No shared expert branch.

   *(Why not just pass `exp_probs_b` and let build_moe_ffn add it? Because with `SOFTMAX_WEIGHT`
   the weights are gathered from the **unbiased** `probs` while only `selection_probs` gets the
   bias — that would softmax the unbiased selected logits, not the biased ones. Folding the bias
   into `probs_in` makes both selection and weights use the biased logits, matching PyTorch.)*

4. **Mixed dense/MoE layers** — `terse.cpp`:
   In `load_arch_tensors`, probe `ffn_gate_inp` with `TENSOR_NOT_REQUIRED`. If null → create dense
   `ffn_gate/up/down`; else → create router + `exp_probs_b` + stacked `ffn_*_exps`. The graph
   branches on `model.layers[il].ffn_gate_inp == nullptr`. This matches the converter (it only
   emits the router for MoE layers) and needs **no** new hparam/KV. The converter's
   `terse.expert_layers` array is therefore **not read** (extra metadata is harmless); detection is
   by tensor presence — robust even if the array is absent.

5. **Tied embeddings** — `terse.cpp` `load_arch_tensors`: load `output` as `TENSOR_NOT_REQUIRED`;
   if null, alias `token_embd` via `TENSOR_DUPLICATED`. Final LM head uses `model.output`.

6. **Expert FFN width** — `load_arch_hparams`/`load_arch_tensors`: Terse experts use the **full**
   `feed_forward_length` (4096). The converter does NOT write `expert_feed_forward_length`, so
   `n_ff_exp` stays 0 and we fall back to `n_ff` (NOT `n_ff/n_expert_used`, which is qwen3moe's
   default and would be wrong here).

7. **RoPE type** — `llama-model.cpp` `llama_model_rope_type`: Terse is in the `NORM` group (GPT-J /
   interleaved adjacent pairs), **not** NeoX like qwen3moe. This follows `rope.py`'s
   `view_as_complex` on `reshape(..., d/2, 2)`.

---

## Things I am UNSURE about (verify at compile/test time)

1. **Gated RELU² MoE op (`build_moe_ffn` edit).** The dense path proves `relu, sqr, * up` is
   correct, and the MoE separate-gate path leaves `cur = gate`, `up = up` before the switch, so
   `ggml_mul(cur, up)` should be right. **Verify** `up` is in scope and shaped
   `[n_ff, n_expert_used, n_tokens]` identically to `cur` at that point (it is, for the non-fused
   path). The fused `gate_up_exps` path is **not** used by Terse (converter emits separate
   `ffn_gate_exps`/`ffn_up_exps`), so the views at lines ~1648-1651 are not exercised.

2. **`exp_probs_b` softmax semantics.** I chose `SOFTMAX_WEIGHT` + bias-folded-into-`probs_in` to
   match `moe.py` exactly (softmax over selected **biased** logits). If a future eval shows the
   reference actually softmaxes **unbiased** selected logits, switch to passing
   `exp_probs_b = model.layers[il].ffn_exp_probs_b` and dropping the manual `probs_in` (and keep
   `SOFTMAX_WEIGHT`). Double-check the sign/shape broadcast of `ggml_add(router_logits, exp_probs_b)`
   — `exp_probs_b` is `[n_expert]`, `router_logits` is `[n_expert, n_tokens]`; ggml broadcasts the
   1-D bias across tokens (same as deepseek2's internal add).

3. **`probs_in` overload resolution.** I call the 6-tensor `build_moe_ffn` overload and pass
   `probs_in` as a trailing positional arg. Confirm the compiler binds to the intended overload
   (the one declared at `llama-graph.h:897`) and that passing `probs_in` while leaving `gate_inp`
   non-null is accepted (build_moe_ffn ignores `gate_inp` when `probs_in != nullptr`).

4. **RoPE style.** `NORM` vs `NEOX` is the one attention subtlety. If logits look scrambled,
   this is the first thing to flip. `n_rot == head_dim == 128` and `freq_base` come from metadata.

5. **`LLM_TYPE`.** Set to `LLM_TYPE_UNKNOWN` (cosmetic; only affects the size label in logs).

6. **Quantization.** Tensors are F16 in Phase 1. TQ2_0 is later; no quant path was touched.

---

## Next steps: compile + test (do NOT run yet per instructions)

```bat
:: From the clone root: C:\Users\miche\Desktop\synaptic projects\llamacpp-terse
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j --target llama-cli
```

(CPU-only is fine for first validation. A fresh `cmake -B build` is required so the new
`src/models/terse.cpp` is globbed into the build.)

Then load + run the Terse-micro GGUF:

```bat
build\bin\Release\llama-cli.exe -m path\to\terse-micro.gguf -p "Hello, my name is" -n 64 --temp 0
```

Validation checklist:
- Model **loads** without "unknown architecture" / missing-tensor / shape-mismatch errors.
- `--verbose` (or `-v`) shows per-layer dense vs MoE matching odd/even (odd = MoE).
- Greedy (`--temp 0`) output is coherent; compare a few next-token logits against the PyTorch
  reference on an identical prompt to confirm the MoE routing + ReLU² math.
- If garbled: check (a) RoPE NORM vs NEOX, (b) the MoE softmax-weight semantics (UNSURE #2),
  (c) `n_ff_exp` fallback to full `n_ff` (UNSURE #6 / delta 6).
```
