# E16b Pre-Registration: Zero-KV-Mismatch Adaptive & Callable Tails on Gemma-4 E2B

*Status: **FROZEN (2026-12-06)** — Tyler approved RunPod Phase 1 execution (~$9–$13 on 1× H100/A100 80GB). Amendments after this commit go in an **Amendments** section below.*

---

## 0. Scope Boundary (Gate #0)

Strictly inside `layer-looping` (per-token early exit, tail looping, block skipping, and jump-back routing over Gemma-4's native KV-shared tail). No overlap with `structural-credit`, `surgery-bench`, `self-edit-ring`, `cognitive-core`, or `branching-memory`.

---

## 1. Decision Informed

Decides (1) whether retrofitting `google/gemma-4-E2B`'s native 20-layer KV-shared, double-wide-MLP tail (`L15..34`, `M=5` blocks of 4 layers) yields a compute–quality Pareto frontier dominating fixed-depth LoRA and static truncation on both active FLOPs/token and real `B=1` decode wall-clock latency, and (2) whether per-token block choice (`callable_tail`) beats depth-only halting (`tail_halt`) on a real pretrained 2B LLM.

- **GO to Phase 2 (`google/gemma-4-E4B` + full Paper 2):** `tail_halt` or `callable_tail` clears the primary Pareto gate on `E2B` (paired chunk-bootstrap 95% CI excluding 0 against both `uniform_trunc` and `deepsup_delta` at matched active FLOPs, non-inferior on paired downstream benchmarks, and real `B=1` decode wall-clock speedup $> 1.15\times$ with zero KV drift).
- **NO-GO / diagnostic report:** Neither adaptive arm beats `uniform_trunc` or `deepsup_delta` on the compute–NLL Pareto frontier; stop before spending `E4B` compute and write up the clean negative result.

---

## 2. Model, Data, and Exact Splits

- **Model:** `google/gemma-4-E2B` loaded via `Gemma4ForCausalLM` (`bfloat16` frozen base weights, `float32` trainable LoRA/router/halting adapters, `_attn_implementation="sdpa"`).
- **Day-1 Architectural Gate (before any training):** `inspect_gemma4_model()` logs `num_hidden_layers=35`, `num_kv_shared_layers=20`, `first_kv_shared=15`, exact `store_kv_layers`, `tail_layer_types`, `tail_layer_scalars`, and verifies bit-exact step-0 identity (`max_abs_diff < 1e-4` in bf16) and `kv_mismatch_max_diff < 1e-4` between `hard_halt=False` and `sparse_exec=True`.
- **Data (strictly disjoint chunks, cached once to `.npz` so every arm sees identical tokens):**
  - Sequence length `seq_len = 1024` (75% FineWeb-Edu `sample-10BT` stream + 25% GSM8K text).
  - **Eval split (held-out):** `256` chunks (`~262k` scored tokens; FineWeb chunks `0..191` + GSM8K `test` chunks). Never touched during LR/penalty/threshold tuning.
  - **Tuning split:** `128` chunks (`~131k` tokens; FineWeb chunks `192..287` + GSM8K `train` tuning slice). Used exclusively for LR tuning, `step_penalty` selection, `halt_q` / `delta_tau` calibration, and `callable_tail` `majority_path` extraction.
  - **Train split:** `16,384` chunks (`~16.7M` tokens; FineWeb chunks `288+` + GSM8K `train` remainder).

---

## 3. Arms & Fairness Protocol

All arms share identical LoRA configuration (`lora_rank=16`, `lora_alpha=32`, targets `q_proj, o_proj, gate_proj, up_proj, down_proj`), `seq_len=1024`, effective batch size `16` (`batch=4, grad_accum=4`, `16,384` tokens/step), AdamW (`weight_decay=0.01` on LoRA, `0.0` on heads), cosine LR with 8% warmup, and `token_chunk_size=256` checkpointed readout.

| Arm | Regime | Active Blocks | Purpose / Control |
|---|---|---:|---|
| `base_unmodified` | Untouched E2B | 5 (20L tail) | Zero-shot pretrained reference |
| `lora_control` | Fixed full tail | 5 (20L tail) | LoRA domain-adaptation control (run at **both** token-matched `1,000` steps AND training-FLOP-matched step count!) |
| `uniform_trunc_k` | Fixed truncated tail ($k \in \{2, 3, 4\}$) | $k$ ($4k$L tail) | Static layer-dropping Pareto frontier (active-block LoRA only + single zero-init `exit_ada`) |
| `deepsup_delta` | Deep-sup LoRA + zero-param hidden-delta halting | 1..5 adaptive | Non-learned halting rival (`||h_{s+1}-h_s||/||h_s|| < tau`, `tau` swept on tuning split) |
| `tail_halt` | Exact expected stop-loss (`S_max=5`, pure early exit) | 1..5 adaptive | Depth-only adaptive tail; trained at 3 compute prices $\gamma \in \{0.005, 0.015, 0.04\}$ + single-checkpoint `halt_q` sweep |
| `callable_tail` | Hidden-only router (`M=5`, `top1_pair` `sparse_exec=True`, `S_max=5`, `lb_weight=0.0`) + exact stop-loss | 1..5 adaptive | Dynamic skip / repeat / jump-back + halting; matched $\gamma$ + `majority_path` (from tuning split) & `shuffled_blocks` controls |

*(Extension if `tail_halt` early-exit clears the primary gate cleanly: optional `S_max = 7` gated tail-repeat run with zero-init `tanh(repeat_gate)` targeting hard GSM8K/ARC tokens.)*

### Hyperparameter & Compute Accounting Discipline
1. **Separate-seed LR tuning (200 steps on tuning split, `seed=100`):** Symmetric per-arm grid `lora_lr ∈ {5e-5, 1e-4, 2e-4, 4e-4}` and `head_lr ∈ {1e-3, 3e-3, 1e-2}` (extended if optimum hits an edge). Main runs use fresh `seed=0` (plus `seed=1, 2` on headline Pareto points before final paper claims).
2. **Dual training-budget reporting:** Because exact stop-loss runs `S=5` vocabulary readouts (`V=262,144`) per training step (~1.8–2.2× training FLOPs/token vs 1-readout `lora_control`), we report **both** token-matched (`1,000` steps = 16.4M tokens) and total-training-FLOP-matched `lora_control` / `uniform_trunc_3` checkpoints.
3. **Honest inference & latency accounting:**
   - All arms skip dead prompt tokens `0..T-2` in the tail during generation prefill (`generate_greedy`).
   - Report active non-readout FLOPs (`2 * MACs`), total FLOPs (1 readout at inference), real `B=1` decode `ms/tok` and `toks/sec`, `B ∈ {1, 4, 8, 16, 32}` batch-max depth, and real `B=8` decode `ms/tok` (honestly separating compute-bound vs HBM-bound regimes).

---

## 4. Outcomes & Decision Rules

- **Primary outcome (P1 — Held-out NLL Pareto Advantage):**
  At matched active non-readout FLOPs (comparing each adaptive checkpoint's eval point matched via tuning-calibrated `halt_q` to the linear Pareto interpolation of `uniform_trunc_{2,3,4}` / `lora_control`, and directly against `deepsup_delta` at matched `mean_steps`):
  - **PASS:** Paired chunk-bootstrap 95% CI of `(adaptive NLL − best static/deepsup comparator NLL)` lies strictly below `0` by at least **SESOI = 0.010 nats/token**, AND `shuffled_exits` degrades NLL with 95% CI strictly above `0`.
  - **Block-choice PASS (`callable_tail` vs `tail_halt`):** `callable_tail` beats `tail_halt` by $\ge 0.010$ nats/token at matched active FLOPs (95% CI excluding 0) AND both `majority_path` and `shuffled_blocks` degrade `callable_tail` (95% CIs strictly above 0).
- **Secondary outcomes:**
  - Paired downstream benchmarks (1,000 items each, paired bootstrap CI + McNemar $p$): **ARC-Challenge**, **MMLU**, **HellaSwag**, and **GSM8K greedy generation** (250–500 items, exact-match accuracy + real `B=1` decode speedup).
  - Difficulty correlation: Spearman correlation between per-token exit step and base-model token NLL (expected positive, echoing Ouro's `+0.42`).

---

## 5. Estimated GPU Budget (Awaiting Tyler's Explicit Approval)

Running on **1× H100 80GB SXM/PCIe** (~$2.50–$3.20/hr on RunPod/Lambda) or **1× A100 80GB** (~$1.60–$2.00/hr):

| Stage | Runs | Est. Wall Time (1× H100) | Est. Cost |
|---|---|---:|---:|
| **Stage A (Day-1 Sanity + LR Tune)** | Model inspect + 200-step LR screen across arms | ~0.5 h | **~$1.50** |
| **Stage B (Core 16.4M-token E2B Pilot)** | `lora_control` (token + FLOP matched), `uniform_trunc_{2,3,4}`, `deepsup_delta`, `tail_halt` (3 $\gamma$), `callable_tail` (2 $\gamma$) | ~2.0–2.5 h | **~$6.00–$8.00** |
| **Stage C (Paired Benchmarks + Latency)** | Held-out NLL Pareto + controls + ARC-C/MMLU/HellaSwag/GSM8K + real decode timing | ~0.5–1.0 h | **~$1.50–$3.00** |
| **Total Phase 1 Pilot** | Complete `E2B` decision study (seed 0) | **~3.0–4.0 h** | **~$9–$13** |

*(Additional multi-seed confirmation on the winning Pareto points + `E4B` Phase 2 would be quoted separately only after Phase 1 clears its Go gate. Pod will be terminated immediately after syncing atomic artifacts.)*

---

## Amendments

- **2026-12-06 (pre-training Day-1 Gate & balance adjustment):**
  1. `google/gemma-4-E2B` is a multimodal checkpoint (`Gemma4ForConditionalGeneration`) whose `Gemma4AudioModel` does not accept `attn_implementation="sdpa"`; added `load_gemma4_text_causal_lm()` unwrapping `model.language_model` + `lm_head` with `sdpa` enabled on text layers (`1951/1951` keys loaded, real text NLL `1.1942`, step-0 identity diff `0.00e+00`, `tail_layer_scalars` in `[0.161, 0.879]`, `store_kv_layers = [(13, sliding), (14, full)]`).
  2. Sized Phase 1 pod run (`NVIDIA A100-SXM4-80GB`, `$2.19/hr`, existing account balance `$10.62`) to fit cleanly within `~$7` (~3.2 h): Stage A = `80` steps (1.3M tokens), Stage B = `400` steps (6.55M tokens, plus `760`-step FLOP-matched `lora_control`), primary `callable_tail` at `step_penalty=0.015`, and Stage C = 500 items per MC task + 150 GSM8K problems. No training data or eval splits were read before this amendment.
- **2026-12-06 (Stage-A dead-exit diagnosis, pre-Stage-B):** On unmodified `google/gemma-4-E2B`, zero-shot intermediate tail readout losses are `CE_1..5 = [23.35, 13.70, 7.15, 4.09, 1.67]` nats. Under the initial `stage1_frac=0.25`, `stage1_ds_weight=0.20`, diagonal-only `exit_ada`, and `step_penalty=0.015`, Stage A's `tune_halt_lr1e-4` collapsed to `mean_pdf = [0.0, 0.0, 0.0, 0.0003, 0.9997]` (dead-exit collapse) once Stage 2 began. Before running any Stage-B seed-0 arm, we added: (a) a zero-init low-rank Tuned-Lens-style exit projection (`exit_proj_rank=256`, 0.2% of 1 tail layer, applied once at exit and identically given to `uniform_trunc`), (b) stronger Stage-1 deep supervision (`stage1_frac=0.45`, `stage1_ds_weight=0.50`) + a Stage-2 auxiliary deep-supervision floor (`aux_ds_weight=0.10`, leaving `halt_head` gradients strictly exact expected stop-loss), and (c) E2B-calibrated compute prices `step_penalty ∈ {0.10, 0.25, 0.50}` (primary `0.25`). Held-out Stage-B/C results remained completely untouched.
