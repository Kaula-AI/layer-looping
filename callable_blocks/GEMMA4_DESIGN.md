# E16b (Paper 2): Zero-KV-Mismatch Adaptive & Callable Tails in Gemma-4

*Design draft created 2026-12-05 inside `layer-looping/callable_blocks/`. Phase 0 runs on CPU with tiny synthetic `Gemma4ForCausalLM` (\$0, zero downloads). No paid GPU compute authorized yet; `SPEC_E16B.md` will be frozen after Phase 0 verification and independent red-team review.*

---

## 0. Scope Boundary Check (Gate #0)

- **In-scope (`layer-looping`):** Dynamic paths through transformer layers — per-token early exit, tail looping/repetition, block skipping, jump-back routing, and jointly trained adaptive depth on a pretrained model.
- **Does not cross sibling repos:** No neuron/connection rewiring or counterfactual credit (`structural-credit`), no agent-editing harness (`surgery-bench`), no self-editing ring (`self-edit-ring`), no distillation into rule models (`cognitive-core`), and no external activation memory (`branching-memory`).

---

## 1. Core Architectural Insight

Every prior attempt to retrofit per-token early exit, looping, or block routing onto a pretrained LLM hits the **KV-cache mismatch wall**: if token $j$ skips or repeats layer $\ell$, later tokens $i > j$ lack matching keys and values at layer $\ell$.

Inspecting HuggingFace's `Gemma4TextAttention` and `Gemma4TextMLP` reveals that **Gemma-4 E2B and E4B already eliminated this wall natively in their KV-shared tail**:

| Model | Total Layers | Fixed Prelude (writes KV) | KV-Shared Tail (reads Prelude KV only) | Tail MLP Width | Share of Non-Embed Layer FLOPs in Tail |
|---|---:|---:|---:|---|---:|
| `google/gemma-4-E2B` | 35 | `L0..14` (15 layers; last sliding & global layers store shared KV) | `L15..34` (**20 layers**, `M=5` blocks of 4 layers) | **2× (`use_double_wide_mlp=True`)** | **~65–70%** |
| `google/gemma-4-E4B` | 42 | `L0..23` (24 layers) | `L24..41` (**18 layers**, `M=6` blocks of 3 layers) | **2× (`use_double_wide_mlp=True`)** | **~55–60%** |

Because every tail layer has `is_kv_shared_layer=True` (no `k_proj`, no `v_proj`, and never calls `past_key_values.update(...)`), once the fixed Prelude populates `shared_kv_states["sliding_attention"]` and `shared_kv_states["full_attention"]`:

1. **Tail computation is strictly token-independent across the sequence:** Token $i$'s block path or exit step NEVER changes the keys or values seen by any token $j > i$.
2. **Zero train/eval KV mismatch:** Exact expected stop-loss training (`hard_halt=False`) and true early-exit inference (`hard_halt=True`) agree to floating-point precision (`0.0000` KV drift).
3. **Zero synchronous batch-max FLOP barrier inside the tail (and honest latency regimes):** At inference, halted tokens consume **zero** tail FLOPs and **zero** extra KV memory. For wall-clock latency, we distinguish three honest regimes:
   - **`B = 1` autoregressive decode:** early exit breaks out of the tail loop immediately, so wall-clock latency scales with **`mean_steps`**.
   - **Compute-bound full-sequence scoring / prefill (`T >> 1`) & large-`B` decode:** sparse token slicing shrinks tail GEMMs linearly with surviving tokens, scaling with **`mean_steps`**.
   - **Memory-bandwidth-bound small-`B` decode (`B = 4..16` on H100):** loading a tail layer's weights for 1 surviving sequence costs ~the same HBM time as `B` sequences, so wall-clock tracks **`batch_max_steps`** even though active FLOPs scale with `mean_steps`. Both `B=1` latency and `B=4..32` batch-max are reported honestly.
   - **Dead prompt-token honesty:** Because Gemma-4's tail never writes KV cache, during generation prefill (`T` prompt tokens, only needing logits at `T - 1`), tail compute on prompt tokens `0..T-2` is skipped for **ALL** arms (including `lora_control`). Generation speedups therefore measure decode (`T=1`) only; prefill savings apply to full-sequence scoring (NLL / verification).
4. **High FLOP leverage:** Because Gemma-4 doubles the MLP intermediate width in KV-shared layers (`use_double_wide_mlp=True`), exiting early through the tail saves disproportionately more FLOPs than raw layer count suggests.

---

## 2. Decision & Hypotheses

This experiment tests two questions on a real pretrained LLM (`google/gemma-4-E2B`, then `E4B` if E2B succeeds):

1. **Adaptive depth Pareto gain (`tail_halt` vs. `lora_control`):** Does retrofitting Gemma-4's KV-shared tail with identity-initialized LoRA + exact expected stop-loss early exit (and optional tail repeat) strictly dominate fixed-depth `lora_control` and uniform layer-dropping baselines on the **active-FLOP / wall-clock vs. held-out NLL & downstream accuracy** frontier?
2. **Block choice vs. depth-only halting (`callable_tail` vs. `tail_halt`):** Even when KV mismatch is completely eliminated, does per-token dynamic block selection (skip, repeat, jump-back over `M=5` pretrained 4-layer blocks) outperform depth-only halting under matched LoRA parameters, training FLOPs, and active inference FLOPs?

**Win-win scientific outcomes:**
- **Outcome A (`callable_tail` wins + fails its controls):** First demonstration of zero-KV-mismatch dynamic layer programs beating both fixed-depth and depth-only halting on a pretrained 2B LLM.
- **Outcome B (`tail_halt` dominates, `callable_tail` ties or loses — echoing E16 CPU pilot):** Clean constructive retrofit unlocking real wall-clock adaptive depth on Gemma-4's KV-shared tail, plus strong pretrained-LLM evidence that coarse depth halting captures the adaptive-compute frontier while per-token block reordering adds optimization overhead without Pareto gain.
- **No-go / null:** If neither `tail_halt` nor `callable_tail` beats uniform tail truncation + LoRA on the compute–quality frontier at `E2B`, stop before scaling to `E4B` and report the negative result cleanly.

---

## 3. Claim and Rivals

**Claim.** Retrofitting Gemma-4's native KV-shared tail with identity-initialized LoRA, per-step exit normalization alignment, and exact expected stop-loss halting yields a compute–quality Pareto frontier (measured in both active FLOPs/token and real decode/prefill wall-clock latency) that dominates matched-budget fixed-depth LoRA and uniform tail-truncation baselines on held-out text NLL and downstream benchmarks (ARC-Challenge, MMLU, HellaSwag, GSM8K), without KV-cache mismatch.

| Rival explanation | How E16b separates it |
|---|---|
| **Domain adaptation from LoRA alone, not adaptivity.** | **`lora_control`** uses identical LoRA rank, target modules, optimizer, data order, and separate-seed LR tuning, running the fixed full tail (`M` blocks). |
| **Uniform layer dropping suffices (no per-token adaptivity needed).** | **`uniform_trunc_k` baselines** (identical LoRA injected into active $k \in \{2, 3, 4\}$ blocks + single zero-init `exit_ada`) + **`shuffled_exits`** control matching `tail_halt`'s exact exit-depth histogram. |
| **Deep supervision + zero-param halting suffices (exact stop-loss unnecessary).** | **`deepsup_delta` rival:** Stage-1 deep-supervised LoRA with zero-parameter hidden-delta threshold halting ($\|h_{s+1}-h_s\|/\|h_s\| < \tau$, tuned on tuning split) and optionally logit-entropy halting (charged honestly for its extra vocabulary readouts). |
| **Static learned block order, not per-token block choice.** | **`callable_tail` `eval_mode="majority_path"`** forces every token onto the precomputed step-wise modal block sequence while holding per-token exit depths fixed. |
| **Halting alone explains `callable_tail`'s gain.** | Direct head-to-head against **`tail_halt`**, plus **`callable_tail` `eval_mode="shuffled_blocks"`** permuting block choices across tokens within each step at fixed exit depths. |
| **Extra LoRA / router / `S`-readout compute hidden from accounting.** | Analytic FLOPs (`2 * MACs`) explicitly charge Prelude `per_layer_model_projection`, LoRA ($2r(d_{\text{in}}+d_{\text{out}})$), router, halting head, step-AdaLN, and **both** inference readouts (`n_readouts=1`) AND the `S × d × V` exact stop-loss training readout tax (`V=262,144` on E2B ≈ 20–25% per readout!). Phase 1 reports **both** token-matched and total-training-FLOP-matched `lora_control` / `uniform_trunc` baselines. |
| **Initial shock / OOD collapse (Paper 1 Finding 2).** | **Bit-for-bit identity init at step 0** for all arms (`max_abs_diff < 1e-11` in float64 vs. unwrapped pretrained `Gemma4ForCausalLM` at `halt_q=0.5`), fp32 master weights for all trainable adapters/heads (even on bf16 base weights), zero-init per-repeat-step residual gate `tanh(repeat_gate)` when `S_max > M`, and non-saturating hazard init. |
| **Multi-block training FLOP tax & rival grad bloat.** | `callable_tail` uses **2-block contrastive STE (`top1_pair`, `sparse_exec=True`)** with rival-only tokens run under `torch.no_grad()` (zero rival activation VRAM, zero rival backward pass, `p.grad=None` on unused blocks) and temperature-scaled `q = sigmoid((z_{m*} - z_{m'}) / tau)`. Cross-step Switch LB defaults to `0.0` in early-exit regimes (`surv` strictly detached if enabled). |
| **Per-Layer Embeddings (PLE) & `layer_scalar` shift.** | Each layer $i$ inside block $B_m$ receives its native `per_layer_inputs[:, :, i, :]` (computed once by Prelude). A zero-initialized per-step diagonal exit adapter `(1 + g_s) * h + b_s` before `model.norm` aligns intermediate exit scales while remaining an exact identity at step 0. |
| **Sliding-window / RoPE mask corruption under sparse token slicing.** | Unit tests verify sparse active-token execution matches dense full-sequence execution to `< 1e-5` (float32) / `< 1e-12` (float64) at sequence lengths **exceeding `sliding_window`** ($T > W_{\text{slide}}$) and under `use_cache=True` step-by-step autoregressive decode. |

---

## 4. Architecture Specification (`callable_blocks/gemma4_tail.py`)

Given any HuggingFace `Gemma4ForCausalLM` with $L$ layers and $L_{\text{shared}} = \text{config.num\_kv\_shared\_layers}$:
- **Prelude:** layers `0 .. first_kv_shared - 1` (frozen weights; runs once per sequence / decode step to produce $h^{(0)}$, `per_layer_inputs`, `position_embeddings`, `causal_mask_mapping`, `past_key_values`, and `shared_kv_states`).
- **Tail Partition:** layers `first_kv_shared .. L - 1` partitioned evenly into $M$ contiguous blocks $B_0, \dots, B_{M-1}$ of $k = L_{\text{shared}} / M$ layers each (for E2B: $20 / 5 = 4$ layers/block; for E4B: $18 / 6 = 3$ layers/block).
- **Trainable LoRA in Tail:** Frozen base weights; rank-$r$ `LoRALinear` (`A ~ N(0, 1/sqrt(r))`, `B = 0` → exact zero ΔW at init) injected on `q_proj, o_proj, gate_proj, up_proj, down_proj` of every tail layer `first_kv_shared .. L - 1`. (Base weights stay completely frozen and bit-exact at step 0.)
- **Optional Step-Exit Alignment:** Per-step zero-init diagonal scale/shift `(g_s, b_s)` applied right before `model.norm` at readout (`h_out = h * (1 + g_s) + b_s`), exact identity at init (`2 * S_max * d` params).
- **Execution Horizon $S_{\max}$:**
  - **Early-Exit regime (`S_max = M`):** Steps $s \in \{0, \dots, M-1\}$. Standard path is $B_0 \to \dots \to B_{M-1}$, exiting at $s = M - 1$.
  - **Early-Exit + Tail-Repeat regime (`S_max = M + R`, e.g., $R = 2$):** Steps $s \ge M$ allow extra computation (in `tail_halt`, repeating the designated repeat block $B_{M-1}$ with a tiny zero-init residual scale/gate; in `callable_tail`, routing freely over all $M$ blocks).
- **Exact-Stop Halting Head (`tail_halt` & `callable_tail`):**
  - Hidden-only (per E15 and E16 CPU pilot — zero attention-prob materialization overhead):
    $$\lambda_t^{(s)} = \sigma\!\Big(w_{\text{halt}}^\top\,\mathrm{RMSNorm}(h_t^{(s+1)}) + b_s\Big), \quad s < S_{\max}-1; \quad \lambda_t^{(S_{\max}-1)} = 1$$
  - `w_halt` initialized to `0`. `b_s` initialized from a **non-saturating identity-preserving prior** `init_exit_pdf` whose CDF first crosses `halt_q = 0.5` at the standard exit step $s_{\text{base}} = M - 1$ (e.g., for `M=5, S_max=5`: `[0.06, 0.06, 0.08, 0.10, 0.70]`; for `M=5, S_max=7`: `[0.05, 0.05, 0.07, 0.08, 0.55, 0.12, 0.08]`). Thus at step 0:
    - Hard-halt / eval (`halt_q = 0.5`) exits 100% of tokens at $s = M - 1$ (**bit-for-bit identical to pretrained Gemma-4**).
    - Every hazard $\lambda_s$ starts well away from $0$ and $1$, avoiding vanishing gradients in exact expected stop-loss training.
- **Hidden-Only Block Router (`callable_tail` only):**
  - Inputs: `r_in = router_norm(h) + step_emb[s] + prev_block_emb[m_prev]`, producing $z_t^{(s)} = W_{\text{route}} r_{\text{in}} + b_{\text{step}}[s] \in \mathbb{R}^M$.
  - Identity init: `W_route = 0`, `step_emb = 0`, `prev_block_emb = 0`, `b_step[s, min(s, M-1)] = kappa` (default `2.0`), `0` elsewhere → at step 0, `argmax` is strictly $m^* = \min(s, M-1)$ (exact pretrained order!).
  - Routing modes:
    - `top1_pair` (default training): forward executes $m^*$ only; backward contrasts $m^*$ against one rival $m' \neq m^*$ (sampled from $p_{-m^*}$ or runner-up) via conditional probability $q = \sigma(z_{m^*} - z_{m'})$:
      $$\Delta_{\text{ST}} = \Delta_{m^*} + (q - \mathrm{sg}(q))(\Delta_{m^*} - \Delta_{m'})$$
      Preserves exact hard top-1 forward output, contrastive cross-block gradients, and $2.5\times$ lower training tail FLOPs than full-simplex STE at $M=5$.
    - `top1_full`: exact full-simplex STE $w_{\text{ST}} = \mathbf{e}_{m^*} + (p - \mathrm{sg}(p))$ over all $M$ blocks (reference / ablation).
    - `top1_sparse` (inference): dispatches **only active tokens** routed to block $B_m$ through $B_m$ (zero compute on halted tokens or unchosen blocks!), reading fixed `shared_kv_states`.
- **Objective (Exact Expected Stop-Loss):**
  - Stage 1 (optional short warm-up): `0.8 * CE_{M-1} + 0.2 * mean_{s < M-1} CE_s` (for halting arms; standard `CE_{M-1}` for `lora_control`).
  - Stage 2 (`adaptive_halt`):
    $$\mathcal{L} = \mathbb{E}_t\left[\sum_{s=0}^{S_{\max}-1} P_t(s)\big(\mathrm{CE}_t^{(s)} + \gamma (s+1)\big)\right] + \beta\, D_{\mathrm{KL}}\big(P_t \,\|\, \pi_{\text{prior}}\big) + \lambda_{\text{lb}}\,\mathcal{L}_{\text{bal}}$$
  - Note on `lm_head` memory during training on real E2B (`V = 262,144`): computing `CE_t^{(s)}` sequentially per step $s$ (projecting `lm_head(norm(h_s))` -> `cross_entropy` -> freeing the `(B, T, V)` logit tensor before step $s+1$, optionally chunked over tokens or gradient-checkpointed) avoids materializing a `(B, T, S_max, 262144)` tensor!

---

## 5. Experimental Matrix & Phased Execution Plan

### Phase 0 — Local CPU Verification & Smoke (Free, \$0, Zero Downloads)
1. Implement [gemma4_tail.py](file:///Users/tylergee/Documents/kaula-ai/layer-looping/callable_blocks/gemma4_tail.py) and [test_gemma4_tail.py](file:///Users/tylergee/Documents/kaula-ai/layer-looping/callable_blocks/test_gemma4_tail.py) using tiny synthetic `Gemma4ForCausalLM` (`num_hidden_layers=10`, `num_kv_shared_layers=6`, `M=3` blocks of 2 layers, `sliding_window=12`, `use_double_wide_mlp=True`, `hidden_size_per_layer_input=8`, `final_logit_softcapping=30.0`).
2. Verify all invariants on CPU:
   - **Bit-for-bit identity init:** `lora_control`, `tail_halt` (`S_max=M` and `S_max=M+2`), and `callable_tail` match unwrapped `Gemma4ForCausalLM` to `< 1e-6` (float32) / `< 1e-12` (float64) at `T = 28 > sliding_window` AND during `use_cache=True` autoregressive decode.
   - **Exact causality:** perturbing tokens $> t$ changes logits, `step_logits`, `exit_pdf`, and `block_probs` at $\le t$ by `< 1e-6` in all arms and routing modes (`top1_full`, `top1_pair`, `top1_sparse`, `hard_halt=False/True`).
   - **Zero KV-mismatch & exact sparse-execution parity:** `hard_halt=False` (all tokens run all steps) == `hard_halt=True` (halted tokens frozen) == `sparse_exec=True` (halted/unrouted tokens physically skipped via sliced masks & `shared_kv_states`) to `< 1e-5` (float32), including past `sliding_window` and during `use_cache=True` token-by-token decode!
   - **Gradient flow:** finite non-zero gradients to LoRA `A`/`B`, `halt_head`, `halt_bias`, `exit_ada`, and `router` (for both `top1_full` and `top1_pair`), while base model weights remain strictly frozen (`requires_grad=False`).
   - **Control sensitivity:** `majority_path` and `shuffled_blocks` alter outputs when routing is token-dependent while keeping `exit_steps` identical.
   - **Memory-safe chunked exact stop-loss:** exact numerical parity with materialized `(B, T, S, V)` stop-loss.
3. Run independent read-only **red-team review** of `GEMMA4_DESIGN.md` and `gemma4_tail.py`.
4. Run a fast CPU end-to-end training & real-decode-speedup smoke test on tiny `Gemma4ForCausalLM` to confirm stability, `top1_pair` vs `top1_full` behavior, and zero-error decode parity.

### Phase 1 — Pre-Registered `google/gemma-4-E2B` GPU Pilot (Awaiting Explicit Cost Approval)
- **Model & Regime:** Start cleanly on base `google/gemma-4-E2B` (text-only `Gemma4ForCausalLM`, `bf16` base + `fp32` trainable adapters/heads, `_attn_implementation="sdpa"`, verifying `layer_scalar` and exact `layer_types` on Day 1) in the pure Early-Exit regime (`S_max = M = 5`), with `S_max = M + 2 = 7` gated tail-repeat as a secondary extension once early-exit Pareto behavior is verified.
- **Hardware:** 1× H100 80GB (~2–4 h, ~\$6–\$12) or 1× A100-80GB / RTX 4090 (with `memory_safe_stop_loss` checkpointed readout bounded to `O(token_chunk_size * V)` ~400 MB VRAM!). Exact timing & cost estimate frozen in `SPEC_E16B.md` and approved by Tyler before any rental.
- **Data & Fairness:** Mixed FineWeb-Edu + GSM8K train (~15–25M tokens, `seq_len=1024`), strict disjoint tuning split (LR, `step_penalty`, and `halt_q` threshold selection on separate tuning seed) and held-out test split. Report BOTH token-matched and total-training-FLOP-matched (including `S × d × V` readouts) comparisons.
- **Arms:** `lora_control`, `uniform_trunc` ($k \in \{2, 3, 4\}$ with single `exit_ada` and active-block LoRA only), `deepsup_delta` (Stage-1 deep-sup + zero-param hidden-delta halting), `tail_halt` (3 compute prices $\gamma$, plus single-checkpoint `halt_q` sweep), `callable_tail` (matched compute prices + `majority_path` & `shuffled_blocks` controls).
- **Evaluations:** Held-out NLL Pareto curve (WikiText-103 + FineWeb-Edu + GSM8K text), paired downstream benchmarks (ARC-Challenge, MMLU, HellaSwag, GSM8K greedy generation), real measured `B=1` decode tokens/sec (with dead prompt-token skipping on all arms) and `B ∈ {1, 4, 8, 16, 32}` batch-max depth, plus per-token depth vs. difficulty correlation.

### Phase 2 — Scale Generalization (Only if Phase 1 Shows Clear Pareto Gain)
- Repeat the winning architecture + controls on `google/gemma-4-E4B` (42 layers, 18 KV-shared tail layers) with 2–3 seeds on headline Pareto points.

---

## 6. Independent Red-Team Audit Log (2026-12-05)

A read-only review subagent audited `GEMMA4_DESIGN.md`, `gemma4_tail.py`, and `test_gemma4_tail.py` prior to Phase 0 smoke testing. All 15 findings (4 Critical, 4 High, 5 Medium, 2 Low) were accepted and resolved before running any training:

- **C1 (VRAM OOM in `memory_safe_stop_loss`):** Added `compute_exit_logits=False` for training and wrapped per-chunk `(step, chunk)` `readout_logits -> cross_entropy` in `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`, verified via `saved_tensors_hooks` to hold `O(1)` vocab chunks.
- **C2 (`top1_pair` 4 bugs):** Rival-only tokens now run under `torch.no_grad()` with detached `h_star - h_rival` (zero rival VRAM/backward, `p.grad=None` on unused blocks); fixed missing `/ tau` in `q = sigmoid((z_{m*} - z_{m'}) / tau)`.
- **C3 (`bf16` master weights):** All trainable adapters/routers/halting heads now instantiate in `fp32` (preserving `fp64` for double-precision tests).
- **C4 (`tail_load_balance_loss` leakage & order conflict):** Detached `surv` and defaulted `lb_weight=0.0` in early-exit regimes.
- **H5 (`_build_explicit_slice_mask` custom `position_ids` & FA2 guard):** Switched mask indexing from RoPE `position_ids` to cache coordinates `past_seen + act_t` and asserted `_attn_implementation in ("sdpa", "eager")`.
- **H6 (`generate_greedy` eval mode & dead prompt-token honesty):** Forced hard top-1 whenever `not self.training`; added `attention_mask`, `eos_token_id`, `max_new_tokens==0`, and dead prompt-token tail skipping for ALL arms (including `lora_control`).
- **H7 (Fairness & missing rivals):** Accounted for `S × d × V` training readout FLOPs, gave `uniform_trunc` active-only LoRA + single `exit_ada`, and added `deepsup_delta` rival.
- **H8 (Repeat gate, `layer_scalar`, HBM latency):** Added zero-init `tanh(repeat_gate)` for `tail_halt` repeat steps, added non-1.0 `layer_scalar` & `attention_k_eq_v=True` tests, and clarified `B=1` vs HBM-bound small-`B` vs compute-bound prefill latency.
- **M9–M13 & L14–L15:** Fixed FLOPs (`2 * MACs`, Prelude `per_layer_model_projection`, exact causal sliding `avg_ctx`, per-block weighting), added `halted.all()` early loop break + fast `B=1` dispatch, fixed `tail_tokens_executed`, required explicit `majority_path`, validated `n_blocks >= 2`, and added all 7 regression tests.
