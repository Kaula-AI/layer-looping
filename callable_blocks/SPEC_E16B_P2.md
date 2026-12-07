# E16b Phase 2 Pre-Registration: Self-Distilled Zero-KV-Mismatch Adaptive Tails (Paper 2 — ICML / Feb 2027 Target)

*Status: **FROZEN (2026-12-06)** — Tyler approved git push + Phase 2a RunPod execution (~$6.60–$7.70 on 1× A100-SXM4-80GB). Built on Phase 1's `GO` verdict (`HEAD = b095c6c`, `google/gemma-4-E2B`). Independently red-teamed by read-only subagent `dc73d85d-2eec-4cad-b26a-50167a50df22`; all 12 findings resolved below.*

---

## 0. Scope Boundary (Gate #0)

Strictly inside `layer-looping` (per-token adaptive early exit, self-distilled KL halting, LoRA weight merging, and gated tail repeat over Gemma-4's native zero-KV-write tail). Zero overlap with `structural-credit`, `surgery-bench`, `self-edit-ring`, `cognitive-core`, or `branching-memory`.

---

## 1. Decision Informed & Claim Under Test

### Problem Identified in Phase 1
Phase 1 (`google/gemma-4-E2B`) proved massive held-out NLL Pareto dominance (`-0.115` to `-0.319` nats vs static truncation, `-0.160` to `-0.713` nats vs `deepsup_delta`) and strong downstream wins over `uniform_trunc_3` (`+6.6%` ARC-C, `+10.0%` MMLU, `+7.8%` HellaSwag, `+6.0%` GSM8K). **However, Phase 1 surfaced two concrete deployment barriers that a main-conference reviewer will challenge:**
1. **General-benchmark forgetting under hard CE:** `tail_halt_p0.25` dropped `-17.2%` below unmodified `base` on MMLU (`38.6%` vs `55.8%`) — even full-depth `lora_control` lost `-3.8%` ARC-C and `-2.8%` MMLU from FineWeb+GSM8K domain shift.
2. **Unmerged LoRA dispatch tax:** Unmerged `LoRALinear` added `~13 ms/tok` on `B=1` GSM8K decode (`65.3` vs `51.6 ms/tok` raw `base`), masking `tail_halt_p0.10`'s real speedup against unmodified `base`.

### Core Claims Under Test (Phase 2a — E2B Validation Before Scaling to E4B + Multi-Seed)
1. **Self-distilled expected stop-loss (`KL(p_base || p_s)` from the unmodified frozen full-depth Gemma-4 teacher, `distill_alpha = 1.0`)** prevents general-benchmark forgetting on MMLU/ARC-C/HellaSwag/GSM8K and provides lower-variance halting gradients (note: while the step-invariant entropy floor $H(p_{\text{base}})$ cancels in expectation $\mathbb{E}_{y\sim p_{\text{base}}}[\Delta\mathrm{CE}] = \Delta\mathrm{KL}$, per-token single-sample CE has high one-hot variance whereas exact full-vocab `KL(p_base || p_s)` directly measures marginal depth value with zero label sampling noise).
2. **LoRA weight merging + unwrapping (`merge_lora_weights(keep_orig=False, unwrap=True)`)** eliminates the `~13 ms/tok` LoRA overhead so `tail_halt_kl` achieves real `B=1` pure-decode wall-clock speedups strictly over **same-pod unmodified `base`**, with verified `bfloat16` NLL parity (`|merged_nll - unmerged_nll|` recorded on every run).
3. **Gated tail repeat (`S_max = 7 > M = 5`, hard CE `distill_alpha = 0.0`, Stage-1 supervision on all non-base steps including `s > s_base`):** Tests whether compute redistribution (easy tokens exit early at `2–3` steps; hard tokens repeat up to `6–7` steps) beats token-matched and FLOP-matched `lora_control` (`5.0` steps) on NLL / GSM8K at $\le 5.0$ mean steps.

### Plausible Alternative Explanations Controlled For
- *"Maybe teacher KL helps static truncation equally?"* → Give `uniform_trunc_{2,3,4}_kl` (plus FLOP-matched `uniform_trunc_3_kl_fm`) the **exact same** `distill_alpha=1.0` objective on identical cached chunks, symmetric LR tuning on `seed=100`, and unmodified `base` (`5.0` steps, `KL=0`, `base_unmodified.chunk_nlls`) as the exact pure-KL upper anchor!
- *"Maybe non-learned thresholding suffices under pure KL?"* → Include `deepsup_delta_kl` (wide hidden-delta `tau` + multi-readout logit-entropy sweep on the same `distill_alpha=1.0` objective).
- *"Maybe `p=0.10` already preserves MMLU without KL, or merging LoRA causes bf16 drift?"* → Run zero-retrain `--merge_lora` Stage C on Phase 1's saved `lora_control`, `uniform_trunc_4`, `tail_halt_p0.10`, and `tail_halt_p0.25` checkpoints AND record `merged_nll_parity` on every arm.
- *"Maybe cross-pod CPU/clock variance inflates `B=1` speedup?"* → Always run unmodified `base` on the **exact same pod** and compute all speedups (both total `ms/tok` and prefill-excluded `pure_decode_ms_per_tok`) strictly against **same-pod `base`**!
- *"Keep KL vs CE regimes strictly separated:"* Pure-KL arms (`base`, `uniform_trunc_{2,3,4}_kl`, `deepsup_delta_kl`, `tail_halt_kl`) are compared strictly against pure-KL comparators and `base`; hard-CE `tail_repeat_s7` is compared strictly against token-matched and FLOP-matched CE `lora_control`.

---

## 2. Staged Execution Plan (Pay-As-You-Prove)

### Phase 2a: Focused E2B Validation (`~3.0–3.5 h` on 1× A100-80GB = `~$6.60–$7.70`)
Reuses exact Phase 1 `e16b_data_cache.npz` (zero split drift!).

1. **Stage A2 — Symmetric KL LR & Penalty Screen (`seed=100`, 100 steps each, ~35 min):**
   - Symmetric `lora_lr ∈ {2e-4, 4e-4, 8e-4}` for `uniform_trunc_3_kl` (`distill_alpha=1.0`) and `tail_halt_kl` (`distill_alpha=1.0`, `step_penalty=0.15`), selected strictly on the `seed=100` tuning split.
   - Penalty calibration screen on `tail_halt_kl` across `step_penalty ∈ {0.05, 0.15, 0.30, 0.50}` (selecting `pen_lo` targeting `~3.8–4.2` steps and `pen_mid` targeting `~3.1–3.5` steps strictly on the tuning split).
2. **Stage B2 — Core E2B Pure-KL & Repeat Runs (`seed=0`, 400 steps = 6.55M tokens, ~110 min):**
   - `uniform_trunc_2_kl`, `uniform_trunc_3_kl`, `uniform_trunc_4_kl` (`distill_alpha=1.0`, 400 steps each) + FLOP-matched `uniform_trunc_3_kl_fm` (~760 steps).
   - `deepsup_delta_kl` (`distill_alpha=1.0`, 400 steps + wide hidden-delta & logit-entropy sweep).
   - `tail_halt_kl_lo` (`pen_lo`) and `tail_halt_kl_mid` (`pen_mid`) (`distill_alpha=1.0`, 400 steps each; saves `base_unmodified` per-chunk NLLs on `ev_chunks` + `merged_nll_parity`).
   - `tail_repeat_s7` (`S_max=7`, `distill_alpha=0.0`, `step_penalty=0.05`, `target_mean_steps=4.5`, 400 steps; compared strictly vs CE `lora_control` & FLOP-matched `lora_control` ~960 steps).
3. **Stage C2 — Same-Pod Merged-LoRA Paired Benchmarks (`--merge_lora`, ARC-C/MMLU/HellaSwag `n=500`, GSM8K `n=150`, ~65 min):**
   - Same-pod unmodified `base` (mandatory same-pod latency & accuracy anchor!).
   - Zero-retrain Phase 1 merged checks: `tail_halt_p0.10_merged`, `uniform_trunc_4_merged`, `tail_halt_p0.25_merged`.
   - New Phase 2a merged checkpoints: `uniform_trunc_3_kl`, `uniform_trunc_4_kl`, `tail_halt_kl_lo`, `tail_halt_kl_mid`, `tail_repeat_s7`.

---

## 3. Unambiguous Phase 2a → Phase 2b Decision Rule

**Primary Pure-KL Gate (evaluated on ONE SINGLE `tail_halt_kl` checkpoint at frozen `halt_q = 0.5` — no cross-checkpoint mix-and-match!):**
- **GO to Phase 2b (`google/gemma-4-E4B` + E2B multi-seed `1, 2`)** if at least one single `tail_halt_kl` checkpoint (`tail_halt_kl_lo` or `tail_halt_kl_mid`, at frozen `halt_q = 0.5`) **simultaneously** clears ALL THREE criteria:
  1. **Near-lossless general benchmark retention:** MMLU $\ge 52.3\%$ (within `3.5` pts of `base` `55.8%`), AND 4-task macro-average (ARC-C, MMLU, HellaSwag, GSM8K) within `2.5` pts of same-pod `base`, with no single task $> 4.0$ pts below same-pod `base`.
  2. **Real merged-LoRA wall-clock speedup over same-pod unmodified `base`:** GSM8K `B=1` pure-decode speedup (`base_pure_decode_ms / arm_pure_decode_ms`) $\ge 1.20\times$ (and total `ms/tok` speedup $\ge 1.15\times$) against same-pod `base`, with `|merged_nll_diff| < 0.005` nats.
  3. **Strict adaptive Pareto dominance over symmetric pure-KL baselines:**
     - Held-out NLL paired chunk-bootstrap 95% CI vs FLOP-interpolated `uniform_trunc_{2,3,4}_kl` + `base_unmodified` strictly below `-0.010` nats (and strictly below `deepsup_delta_kl` at matched FLOPs),
     - `shuffled_exits` degradation 95% CI strictly above `0`,
     - Paired 3-task MC macro-accuracy gain (95% bootstrap CI $> 0$) over the nearest higher-or-matched-step `uniform_trunc_k_kl` baseline.
- **Secondary `tail_repeat_s7` Gate (independent bonus ablation, does not gate Phase 2b):**
  - PASS iff `tail_repeat_s7` achieves `mean_steps <= 5.0` AND beats BOTH token-matched `lora_control` (400st) and FLOP-matched `lora_control` on held-out NLL (95% CI strictly below `-0.010` nats) without degrading GSM8K.

---

## 4. Honest Compute & Cost Estimate (Awaiting Tyler's Approval)

| Phase | Hardware | Est. Time | Est. Cost |
|---|---|---:|---:|
| **Phase 2a (E2B Symmetric KL + Merge + Repeat Pilot)** | 1× A100-SXM4-80GB (`$2.19/hr`) | ~3.0–3.5 h | **~$6.60–$7.70** |
| **Phase 2b (E4B Scale `n_blocks=6` + E2B Seeds 1,2)** *(gated on 2a GO)* | 1× A100-SXM4-80GB (`$2.19/hr`) | ~5.5–7.0 h | **~$12.00–$15.50** |
| **Total Remaining Paper 2 Cloud Budget** | Fits inside existing `\$26.22` RunPod balance | ~8.5–10.5 h | **~$18.60–$23.20** |

---

## 5. Independent Red-Team Resolution Log (`dc73d85d-2eec-4cad-b26a-50167a50df22`, 2026-12-06)

| # | Severity | Finding | Resolution |
|---|---|---|---|
| 1 | Critical | Contradictory MMLU threshold (+8 vs 52.3%), OR escape hatch, cross-checkpoint mix-and-match, missing `shuffled_exits` | Frozen single-checkpoint `halt_q=0.5` intersection-union rule in §3 (MMLU $\ge 52.3\%$ + macro $\le 2.5$ pts + max drop $\le 4.0$ pts + `1.20x` pure-decode speedup + paired KL Pareto & `shuffled_exits`). |
| 2 | Critical | `tail_repeat_s7` starved `repeat_gate` & `exit_projs[5:7]` in Stage 1 | Fixed `memory_safe_stop_loss` Stage 1 to supervise all `s != s_base`; verified by `test_stage1_repeat_gate_and_exit_projs_receive_gradients`. |
| 3 | High | Cross-pod latency confounder comparing Phase 2a against Phase 1 `base` | Mandatory same-pod `base` benchmark in Stage C2; all speedups measured vs same-pod `base`. |
| 4 | High | Asymmetric LR tuning, missing `uniform_trunc_2_kl`, missing FLOP-matched `uniform_trunc_3_kl`, missing `base` `chunk_nlls`, KL/CE mixing, `0.7` contradiction | Added symmetric `{2e-4,4e-4,8e-4}` Stage A2 screen, `uniform_trunc_{2,3,4}_kl` + `uniform_trunc_3_kl_fm`, saved `base_unmodified.chunk_nlls` in `train_gemma4_tail.py`, separated KL vs CE regimes cleanly, removed stray `0.7`. |
| 5 | High | Missing post-merge bf16 NLL parity check, bf16 test, FLOP overcharge, residual wrapper dispatch | Added `merge_lora_weights(unwrap=True)`, `merged_nll_parity` in `train_gemma4_tail.py`, zero-LoRA FLOP check in `estimate_gemma4_tail_flops_per_token`, training-while-merged guard, and `test_bfloat16_merge_unwrap_parity_and_flops`. |
| 6 | Medium | `_chunk_all_steps` backward VRAM bound is `O(S * csize * V)` | Documented exact `O(S * token_chunk_size * V)` bound; E4B uses `token_chunk_size=128`. |
| 7 | Medium | Teacher FLOP accounting under distillation ignored by `analyze_e16b.py` | Recorded exact `train_total_flops_per_tok` (`3*student_fwd + 1*ckpt_ro + 1*teacher_tail + 2*teacher_ro`) and read it in `analyze_e16b.py`. |
| 8 | Medium | `analyze_e16b.py` hardcoded E2B static arm names; E4B `text_config` lookup | Dynamic KL/CE static frontier auto-discovery in `analyze_e16b.py`; `text_config` lookup in `eval_gemma4_bench.py`; scale `target_mean_steps` on E4B (`3.6`). |
| 9 | Medium | Entropy floor cancels in $\Delta\mathrm{KL}$ vs $\Delta\mathrm{CE}$ | Corrected theoretical explanation in §1; widened Stage A2 penalty screen to `{0.05, 0.15, 0.30, 0.50}`. |
| 10 | Medium | GSM8K `ms/tok` included prefill; unweighted `mean_tail_steps`; missing `deepsup_delta_kl` | Split `prefill_seconds` vs `decode_seconds` (`b1_pure_decode_ms_per_tok`) + token-weighted `mean_tail_steps` in `eval_gemma4_bench.py`; added `deepsup_delta_kl`. |
| 11 | Low | `compute_teacher_hidden` ran in train mode and overwrote LoRA `enabled` | Saved/restored `base_model.training` and per-module `enabled` flags in `compute_teacher_hidden`. |
| 12 | Low | `rng_tr` not saved on `--resume`; dead `n_blocks` lines; cost estimate mismatch | Saved/restored `rng_state` in `train_state.pt`; removed dead `n_blocks` lines; unified Phase 2a estimate (`3.0–3.5 h`, `~$6.60–$7.70`). |
