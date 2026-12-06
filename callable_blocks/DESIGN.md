# E16: Callable Block Library — Jointly Trained Skip, Repeat, Jump-Back, and Halting

*Design draft created 2026-12-01 inside `layer-looping/callable_blocks/` as the follow-on direction identified in the `layer-looping` paper conclusion. Separate from the frozen-model / Ouro workshop paper; no paid compute authorized yet.*

---

## 1. Decision

`layer-looping` showed two things: (1) per-token routing fitted to a **frozen** model fails because hindsight single-layer oracles are dominated by best-of-$N$ selection, and (2) Ouro-1.4B's jointly trained **round-level halting gate** delivers paired benchmark gains at similar layer cost while beating a frozen per-layer router.

That leaves the central architectural question open:

> **When trained jointly with the model under matched parameters and compute, does per-token dynamic block selection (skip, repeat, and jump-back over a library of distinct blocks + halting) outperform round-level halting over a single looped block — and if so, does the gain come from per-token block choice rather than a static learned order or halting alone?**

This design informs whether to invest GPU budget in a 50M–150M-parameter FineWeb-Edu pretraining study of a Callable Block Library (and later, a retrofitted pretrained LLM).

- **Go (scale to 50M–150M FineWeb-Edu run):** On controlled synthetic + small-LM pilots, `callable_blocks` (a) passes all causal, shared-KV, and gradient-flow tests, (b) trains stably without router collapse across seeds, (c) beats `loop_halt` at matched parameters and active FLOPs/token, **and** (d) degrades cleanly under its own `majority_path` and `shuffled_blocks` controls (proving genuine per-token block routing).
- **No-go / pivot:** If `callable_blocks` collapses to a static order (`majority_path ≈ normal`), loses to matched-parameter `loop_halt`, or gains only from halting (`shuffled_blocks ≈ normal`), stop before spending GPU budget on block-choice pretraining and focus on round-level looped architectures instead.

---

## 2. Claim and Rivals

**Claim.** A transformer whose middle layers form a **Callable Block Library** $\{B_1, \dots, B_M\}$ with step-shared KV projections, step-conditioned AdaLN, a prelude anchor, a learned per-step block router, and an exact-stop halting head can jointly learn token-dependent skip, repeat, and jump-back paths that achieve lower held-out loss than matched-parameter / matched-FLOP fixed-depth and round-halting baselines.

| Rival explanation | How E16 separates it |
|---|---|
| **Extra parameters, not routing.** $M$ callable blocks have $\sim M\times$ more weights than a single looped block of the same width. | Include **matched-parameter** `loop_halt` (wider MLP or $M$-layer shared loop) alongside matched-width `loop_halt` and matched-FLOP `dense`. Report exact total params, active params/token, and active FLOPs/token for every arm. |
| **Static order, not per-token block choice.** The router could discover one clever fixed sequence (e.g., `B1 → B2 → B1 → B3`) and run it for every token. | Built-in `eval_mode="majority_path"` forces every token onto the modal block sequence at each step while keeping its halting depth fixed. |
| **Halting only, not block choice.** Variable depth alone could explain any gain over fixed-depth baselines even if block choice is irrelevant. | Built-in `eval_mode="shuffled_blocks"` permutes block choices across tokens within each step while keeping each token's exit step identical. |
| **Train/eval halting mismatch (Wu et al., `2610.32246`).** Mixture-state training hides real halting cost at inference. | Train halting with the **exact expected stop-loss** scoring every step's coda CE explicitly; evaluate both Ouro-style all-step accounting (`hard_halt=False`) and true frozen-state early exit (`hard_halt=True`), plus synchronous batch-max depth for $B \in \{1, 4, 8, 16, 32\}$. |
| **Cross-token KV mismatch / future leakage.** Per-token block routing breaks standard attention when token $j < i$ never ran block $B_m$. | **Step-shared $W_K, W_V$ bank** with frozen-state KV reuse for halted tokens (MoR / Mishra et al. `2610.09013`). Unit tests verify exact causality ($< 10^{-6}$ sensitivity to tokens $> t$) in all routing and halting modes. |
| **Gumbel/Lagrangian instability (Section 5).** Straight-through Gumbel sampling and Lagrangian penalties collapsed or diverged at eval. | Staged training: Stage 1 fixed-depth soft/top-$k$ with load balancing (Piterbarg et al. `2610.14252`), Stage 2 value-preserving STE top-1 ($g = 1 + p_{m^*} - \mathrm{sg}(p_{m^*})$) + exact expected stop-loss with KL prior. |

---

## 3. Architecture: Shared-KV Callable Block Library

Let token embeddings pass through a fixed **Prelude** $P$ (1 transformer layer) to produce $h^{(0)} \in \mathbb{R}^{B \times T \times d}$.

For each execution step $s \in \{0, \dots, S_{\max}-1\}$:

1. **Prelude anchor & step-shared KV bank (zero missing-KV guarantee):**
   Compute anchored step input $h_{\text{in}}^{(s)} = h^{(s)} + \alpha_s \odot h^{(0)}$ (with learned per-step residual anchor $\alpha_s \in \mathbb{R}^d$), normalize via `kv_norm`, and project one shared key/value pair per step:
   $$K^{(s)} = \mathrm{RoPE}(W_K\,\mathrm{RMSNorm}(h_{\text{in}}^{(s)})), \quad V^{(s)} = W_V\,\mathrm{RMSNorm}(h_{\text{in}}^{(s)})$$
   Under true early exit (`hard_halt=True`), any token $j$ that halts at step $s'$ freezes its hidden state $h_j^{(s)} = h_j^{(s')}$ for all $s > s'$, writes its final halted K/V once on step $s'+1$, and reuses that frozen K/V thereafter (zero block or KV compute post-halt). Note: exact expected stop-loss resolves readout train/eval mismatch, whereas cross-token frozen-KV mismatch between `hard_halt=False` training and `hard_halt=True` evaluation is explicitly measured at eval.

2. **Callable Blocks $\{B_0, \dots, B_{M-1}\}$:**
   Each block $B_m$ owns:
   - Direct per-step AdaLN table $\theta_m \in \mathbb{R}^{S_{\max} \times 4d}$ (zero-initialized; strictly more expressive per step and $\sim 128\times$ smaller than a $d\to 4d$ linear projection at $d=768$);
   - Block-specific attention query and output projections $W_{Q,m}, W_{O,m}$ attending causally to $(K^{(s)}, V^{(s)})$;
   - Block-specific SwiGLU MLP $\mathrm{MLP}_m$.

   Each block returns a residual update $\Delta_m^{(s)} = B_m(h_{\text{in}}^{(s)}, K^{(s)}, V^{(s)}, s)$.

3. **Per-step Block Router (with optional attention / norm-twin feedback):**
   The router reads $\mathrm{RMSNorm}(h_t^{(s)}) + e_s + E_{\text{prev}}(m_t^{(s-1)})$ (conditioning on the previous block ID $m_t^{(s-1)}$ so "repeat $B_m$" and "jump back to $B_k$" are linearly accessible) plus an optional zero-initialized signal projection $\mathrm{Proj}_{\text{route}}(\mathrm{RMSNorm}(\phi_t^{(s-1)}))$ from step $s-1$'s causal attention or norm statistics (`route_signal ∈ {"hidden", "attn", "norm_twin"}`), and outputs logits $z_t^{(s)} \in \mathbb{R}^M$, probabilities $p_t^{(s)} = \mathrm{softmax}(z_t^{(s)} / \tau)$.
   - **`"attn"` (`4H` dims per token):** strictly causal per-head summary of step $s$'s routed causal attention distribution $P^{(s)} = \sum_m w_{t,m}^{(s)} P_m^{(s)}$: normalized Shannon entropy (0 at $t=0$), max attention weight, self-attention mass $P_{t,t}$, and step-to-step L1 shift $\tfrac{1}{2}\|P^{(s)} - P^{(s-1)}\|_1 \in [0,1]$. Step $s$'s stats feed directly into step $s$'s halting head and step $s+1$'s block router.
   - **`"norm_twin"` (`H+4` dims per token):** strictly causal non-attention control (log per-head attention-output norm ratios, log $\|\Delta_a\|/\|h\|$, $\|\Delta_m\|/\|h\|$, $\|\Delta\|/\|h\|$, and $\cos(\Delta_a, \Delta_m)$) that adds comparable extra signal dims without materializing $T \times T$ attention probabilities.
   - **Stage 1 (`soft` or `topk`):** $h_t^{(s+1)} = h_t^{(s)} + \sum_{m \in \mathcal{S}_t} \tilde{p}_{t,m}^{(s)} \Delta_{m,t}^{(s)}$ with survival-weighted, scored-token Switch load-balancing loss $\mathcal{L}_{\text{bal}} = M \sum_m f_m \bar{p}_m$ pooled across steps.
   - **Stage 2 / Eval (`top1`):** $m^* = \arg\max_m p_{t,m}^{(s)}$ with **full-simplex straight-through argmax** $w_{\text{ST}} = \mathbf{e}_{m^*} + (p - \mathrm{stopgrad}(p))$, giving exact hard top-1 forward output ($\Delta_{m^*}$ and $E_{\text{prev}}(m^*)$) while preserving contrastive cross-block gradients and multi-step `prev_vec` credit assignment in backward. (Training FLOPs of evaluating $M$ or top-$k$ blocks—and explicit attention-probability materialization when `route_signal="attn"`—are explicitly tracked.)

4. **Halting Head & Token-Local Coda:**
   After each step $s < S_{\max}-1$, a shared linear halting head computes hazard $\lambda_t^{(s)} = \sigma(w_{\text{halt}}^\top \mathrm{RMSNorm}(h_t^{(s+1)}) + w_{\text{sig}}^\top \mathrm{RMSNorm}(\phi_t^{(s)}) + b_s)$ with uniform-exit bias init $b_s = \log(1 / (S_{\max} - 1 - s))$ and forced exit at $s = S_{\max}-1$, yielding exit distribution $P_t(s)$. A fixed **token-local Coda** (SwiGLU + RMSNorm + tied LM head, no cross-token attention so halted tokens exit immediately with zero Coda KV cache) maps $h_t^{(s+1)}$ to next-token logits.
   - **Stage 1 (`fixed_depth`):** supervise final step $S_{\max}$ (plus light intermediate deep supervision for halting arms only, avoiding any handicap on `uniform_loop`) to build clean block representations first (Piterbarg et al. `2610.14252`).
   - **Stage 2 (`adaptive_halt`):** exact expected stop-loss:
     $$\mathcal{L}_{\text{halt}} = \mathbb{E}_t\left[\sum_{s=0}^{S_{\max}-1} P_t(s)\big(\mathrm{CE}_t^{(s)} + \gamma (s+1)\big)\right] + \beta\, D_{\mathrm{KL}}\big(P_t \,\|\, \pi_{\text{prior}}\big)$$

---

## 4. Exact 4-Arm Experimental Matrix

For any target width $d$, heads $H$, library size $M$, and max steps $S_{\max}$:

| Arm | Block Weights | Active Steps/Token | Controls What? |
|---|---|---|---|
| `dense` | $S_{\max}$ distinct sequential layers (no routing, no halting) | $S_{\max}$ | Fixed-depth compute-matched baseline |
| `uniform_loop` | 1 shared block (+ step AdaLN + prelude anchor) | $S_{\max}$ | Parameter-sharing loop without adaptivity |
| `loop_halt` | 1 shared block (+ step AdaLN + prelude anchor + halting head) | $\bar{s} \le S_{\max}$ | **Depth-only** adaptivity (Ouro / MoR control); run both same-width and parameter-matched (wider MLP) variants |
| `callable_blocks` (`hidden`) | $M$ callable blocks + shared-KV + step AdaLN + block router + halting head | $\bar{s} \le S_{\max}$ | **Block choice** (skip, repeat, jump-back) + **depth** adaptivity (hidden-state routing) |
| `callable_blocks` (`attn`) | Same + strictly causal per-head attention stats (`4H` dims) into router & halting head | $\bar{s} \le S_{\max}$ | Tests whether attention-pattern signals improve joint routing/halting (charged for attention-prob materialization) |
| `callable_blocks` (`norm_twin`) | Same + non-attention head/update norm stats (`H+4` dims) into router & halting head | $\bar{s} \le S_{\max}$ | E15-style non-attention control matching extra signal dims without materializing $T\times T$ attention weights |

### Required Route Telemetry (Reported on Every Eval)
- **Transition breakdown:** fraction of consecutive transitions $(m_{s-1} \to m_s)$ that are **forward-adjacent** ($m_s = m_{s-1}+1$), **skip** ($m_s > m_{s-1}+1$), **repeat** ($m_s = m_{s-1}$), and **jump-back** ($m_s < m_{s-1}$).
- **Diagnostic controls:** `normal` vs. `majority_path` (modal block at each step) vs. `shuffled_blocks` (per-step block choices permuted across tokens, halting fixed).
- **Batching realism:** per-step exit shares + simulated synchronous batch-max depth for $B \in \{1, 4, 8, 16, 32\}$.

---

## 5. Pilot & Verification Plan (Zero GPU / Local First)

1. **Correctness unit tests (`callable_blocks/test_callable_blocks.py`):**
   - Exact causality ($< 10^{-6}$ max diff when perturbing future tokens $t+1\dots T-1$) across all 4 arms, all routing modes (`soft`, `topk`, `top1`), and both `hard_halt=False/True`.
   - Shared-KV frozen-state exactness when earlier tokens halt early and later tokens jump back.
   - Non-zero finite gradient flow to all blocks, block router, step AdaLN, prelude anchor, and halting head.
   - Control sensitivity check: `majority_path` and `shuffled_blocks` genuinely change predictions when routing is token-dependent.
   - Exact parameter and active-FLOP accounting helper.
2. **Independent design & code review** via read-only review subagent before running the local smoke test.
3. **Tiny CPU synthetic smoke test (`callable_blocks/smoke.py`, explicitly labeled exploratory smoke test):**
   - Synthetic multi-regime sequence task combining (a) trivial copy/repeat tokens (should halt early), (b) multi-hop state-tracking / modular-composition spans (benefit from extra depth / looping), and (c) distinct token-conditioned operations (reward choosing different blocks per token).
   - Confirms end-to-end training stability (Stage 1 → Stage 2 transition without collapse), verifies route telemetry logs real repeats/skips/jump-backs, and checks whether controls can fail.
   - **Not** a claim about natural-language scaling — that awaits a pre-registered 50M–150M FineWeb-Edu GPU study (budget estimate to be presented for Tyler's approval before any rental).

---

## 6. Known Limitations (Fixed in Advance)

- **Shared-KV capacity bottleneck:** Sharing $W_K, W_V$ per step eliminates missing KVs for arbitrary per-token block routing, but restricts each block to read through a common key-value subspace (each block still has its own $W_Q, W_O$, and SwiGLU MLP).
- **Training FLOPs in Stage 1 soft/top-$k$:** Running all $M$ blocks in Stage 1 `soft` mode costs $M\times$ block FLOPs during warm-up; switching early to `topk` ($k=2$) and then `top1` keeps total training FLOPs comparable, and every training FLOP must be accounted for in the eventual main run.
- **Synchronous serving:** True wall-clock speedups under per-token block + halting routing require block-grouped / continuous-depth batching (`2608.09444`).
