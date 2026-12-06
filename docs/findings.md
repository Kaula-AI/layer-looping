# Can a language model choose its own layers, token by token?

*Kāula research note, November 1, 2026. Revised November 30, 2026 to include E15 and audit corrections. [Code and data](https://github.com/Kaula-AI/layer-looping)*

A transformer runs every token through the same fixed stack of layers. We wanted to know whether that has to be so. Could each token take its own path through the network: loop a layer three times, skip the next, revisit an earlier one? Hard tokens would get more depth and easy tokens less.

We tested this on four models, from GPT-2 to a model trained to loop. Benchmarks were scored with paired statistics.

## Summary

- **In hindsight, per-token paths look very powerful.** If you choose each token's layer edit after seeing the answer, the loss drops by 0.6 to 0.9 nats per token at no extra compute, on every model we tried.
- **The tested policies failed to recover those gains in advance.** Linear and MLP routers, confidence-based self-selection, and training-free rules failed to beat "no edit" on frozen models. At the same number of choices, best-of-many random nudges sized to a layer's own update recovered 93–102% of the hindsight gain. In an additive window screen, estimated gains fell for both real edits and random nudges as windows grew.
- **Ouro's jointly trained exit gate improves ARC-Easy accuracy.** The gate beats fixed three-round execution by 3.6 percentage points at similar layer cost (72.6 vs 72 layers per token, paired p < 0.0001).
- **Our finer-grained router lost to that coarse gate.** We trained a per-layer router (skip, run once or run twice at each of Ouro's 96 unrolled layers) for about 10M tokens. It was worse than Ouro's built-in gate on 4 of 5 benchmarks while using more compute. A diagnostic shows why: it gives *less* compute to hard tokens, and per-layer decisions never discovered the cheapest saving, dropping the last round.
- **Trained properly, a router matches Ouro's gate but can't add loops.** With few structured actions and the exact expected loss, a router recovers Ouro's gate to within 0.001–0.004 nats at 70 layers/token (+0.0010 at the highest compute price). Offered the option to re-run half a round, it never used it: on average that raises the loss by 0.7–1.0 nats.
- **E15's pre-registered verdict was INCONCLUSIVE.** A gate combining hidden state, confidence, and attention features beat hidden state alone by 0.0027 nats/token when counting layers alone. After charging feature compute, it was worse by 0.0054 nats/token.

## The idea

Take a model's layers as a library. The standard path for a token is `0, 1, 2, …, L−1`. A per-token path might be

```
1 1 1 3 3 2 4 4 …   (layer 1 three times, skip 2, layer 3 twice, back to 2, layer 4 twice)
```

The cost of a path is the number of layer applications. The question is whether a cheap router can pick a good path for each token *before* the answer is known, at the same or lower compute.

## How we measured it

- **An exact per-token oracle.** For every token and every candidate edit (repeat layer ℓ ×2 or ×3, skip ℓ, swap ℓ and ℓ+1, loop a block, exit early) we computed the change in that token's next-token loss. The edited token sees the other tokens' normal-pass keys and values (K/V) plus its own updated K/V. For a causal model, that makes the token's own prediction exact. CPU tests check it against an independent recomputation for every edit type and for arbitrary paths.
- **Routers** were trained on held-out-by-chunk data to predict each edit's effect from the current or previous token's internals. We report the best result at matched compute, with 95% bootstrap confidence intervals.
- **Benchmarks:** ARC-Easy, ARC-Challenge, HellaSwag, MMLU and Winogrande. We used 1,000 items or the full set if smaller, scored like lm-eval-harness (`acc_norm`). Comparisons are paired on identical items, with a bootstrap CI and McNemar's test.

## Finding 1: the hindsight gain is large, and the tested routers fail to recover it

![Hindsight vs router](figures/fig1_hindsight_vs_router.png)

*Blue: held-out loss reduction if each token gets its best single edit at zero extra compute, chosen knowing the answer. Orange: the best trained router at zero extra compute (0.001 nats on GPT-2 small; 0.000 on Qwen3-1.7B, Gemma-4 E2B, and Ouro-1.4B). GPT-2 and Qwen3 are pilots that apply each edit to the whole sequence; Gemma-4 E2B and Ouro-1.4B use the exact per-token oracle.*

Three checks characterize the hindsight gain. Finding 7 adds a matched random-perturbation control.

- **It isn't numerical noise.** Recomputing Gemma-4 E2B's oracle in float32 gives the same −0.81 nats as bf16 (per-edit correlation 0.9999).
- **It grows with the number of options.** With multi-edit paths the hindsight gain rises from −0.87 (single edits) to −0.97 (a shared path library) to −1.30 (per-token beam search). That's what picking the best of more lottery tickets looks like.
- **The absolute gain concentrates on high-loss tokens, though relative gains exist everywhere.** On Gemma-4 E2B, the hindsight gain rises from 0.007 nats in the lowest-loss fifth of tokens (mean base NLL 0.0085, where dropping by the 0.05-nat "helped" threshold is impossible because NLL ≥ 0, yet the oracle cuts 83% of remaining loss) to 2.21 nats in the highest-loss fifth (mean base NLL 6.24).

None of the tested routers ranked positively which tokens an edit would help (AUC 0.20–0.52, where 0.5 is chance; the lowest values, such as 0.20 on E2B same-token interpretable features, reflect strong anti-correlation—inverted AUC 0.80—when comparing predicted per-program expected ΔNLL against the binary hindsight-minimum indicator min(ΔNLL) < −0.05). That covered ridge and MLP routers, routers reading the current or the previous token, logit-lens and attention features or raw residuals, training-free entropy and norm rules from prior work, and "try a few edits and keep the most confident output." Every one preferred no edit at all when held to the base model's compute.

## Finding 2: a standard model won't learn to use a loop from light fine-tuning

On Gemma-4 E2B we trained LoRA adapters with a looped block of layers 5–8. A learnable weight, starting at 0, mixed in the loop's output; we also tried a learned per-token gate. Training kept the mixing weight at |α| < 5×10⁻⁴, even with a 50× faster learning rate on it. The gate closed to 0.2%. Every looped variant landed within seed-to-seed noise of a LoRA control with no loop. Rerunning pretrained layers on their own output is out of distribution, and about 6M tokens of training didn't change that.

## Finding 3: a router trained with the model works

Ouro-1.4B (ByteDance) runs its 24 layers four times and was pretrained on 7.7T tokens with a per-token exit gate. Using that gate to stop each token early:

![Gate vs router](figures/fig2_gate_vs_router.png)

*Blue: Ouro's own gate (threshold 0.2) minus a fixed 3 rounds for every token. Orange: our trained per-layer router (Ouro's weights frozen) minus Ouro's gate. Numbers in parentheses are layers per answer token. Paired 95% CIs over 1,000 items.*

- **ARC-Easy.** The gate beats fixed three-round execution by **3.6 percentage points [2.2, 5.0], p < 0.0001**, at 72.6 vs 72 layers per token.
- **HellaSwag:** it matches fixed rounds while using 66 instead of 72 layers.
- **MMLU:** it gains +2.4 points, but uses 80 layers to the baseline's 72, so this one isn't matched compute.
- **Across all five tasks:** it stays within 0.1–0.4 points of full 96-layer accuracy.
- **A fifth round for every token adds nothing** on any task.

On held-out text, the gate at threshold 0.5 exits 54% of tokens early, saving 13 layers per token at a loss change of −0.002. Our frozen-model routers on the same model were worse than no edit (+0.057).

## Finding 4: finer control lost to coarse control

We then trained our own router with the model's loss. At every one of Ouro's 96 unrolled layers, a small head chooses skip, once or twice for each token. It was trained end to end with straight-through Gumbel-softmax and a compute budget of 72 layers per token.

- **Training had to be stabilised.** The first two attempts collapsed to 10–18 layers per token within 25 steps: one shared budget signal flips all 96 heads to "skip" at once. A two-sided quadratic penalty with an annealed target fixed it.
- **With LoRA:** the router matched the LoRA-only control's full-compute (96-layer) accuracy on MMLU and Winogrande at 23% less compute. But the 10M-token LoRA fine-tune itself cost 4 MMLU points, so the result is still behind the original Ouro with its gate.
- **With Ouro frozen (router only):** worse than Ouro's gate on 4 of 5 tasks (ARC-C −3.2, ARC-E −1.8, HellaSwag −3.1, MMLU −4.4, all p < 0.05). Winogrande was +0.8, not significant. It also used *more* layers at evaluation (79–84) than in training (74), because argmax decisions differ from the sampled ones it trained on.

## Finding 5: why our router lost

We ran the retrained router (held-out loss 2.417, matching the first run) against Ouro's gate on 32 held-out FineWeb-Edu chunks of 1,024 tokens.

![Compute curve](figures/fig3_compute_curve.png)

*Held-out loss against layers per token. Blue: Ouro's gate at thresholds 0.05 to 0.9. Green: every token runs the same number of rounds. Orange: our router and three controls.*

- **It sits above even fixed compute.** At 78 layers per token its loss is 2.433. Running 3 rounds for every token (72 layers) gives 2.368, and Ouro's gate gives 2.351 at 70 layers.
- **It gives less compute to hard tokens.** Each token's layer count correlates *negatively* with how hard the token is for the base model (Spearman −0.23). Ouro's gate does the opposite (+0.42 at threshold 0.2).
- **It routes per token, a little.** 96% of its decisions match each layer's majority action. But replacing them with that one fixed schedule raises the loss from 2.433 to 2.542, and shuffling its decisions across tokens raises it to 2.573. The per-token signal is real; it just points the wrong way overall.
- **It never found the cheapest saving.**

![Skip map](figures/fig4_skip_map.png)

*Share of tokens skipping each of Ouro's 96 unrolled layers.*

The 4th round is worth only 0.025 nats per token on average, so dropping it whole is the cheapest compute to give up, and that is what Ouro's gate does. Our router skips 0% of round 4 and instead removes the middle of round 3, which costs more. It also never chose "run twice". Our reading, not yet tested directly: a head deciding one layer at a time sees that skipping any *single* late layer hurts, and can't see that skipping all 24 of them together is nearly free. Independent per-layer decisions trained with straight-through gradients have no way to discover coordinated, multi-layer actions like "stop here."
- **Training and evaluation disagree.** With decisions sampled as in training, the router uses 74 layers at a loss of 2.605. With its most likely decisions (how it is benchmarked) it uses 78 layers at 2.433.

## Finding 6: trained properly, a router recovers the gate, and extra loops still don't help

The diagnostic pointed to the training method, so we rebuilt the router around it:

- **Few structured actions:** at each round boundary a token stops, or stops after re-running the second half of that round once more (+12 layers).
- **The exact expected loss:** with Ouro frozen, every option's per-token loss is a fixed number, so the objective is exact. No sampling and no straight-through gradients.
- **A warm start:** the router starts as Ouro's own gate, at three compute prices, against a stop-only control trained the same way.

On held-out FineWeb-Edu, the three compute prices land within 0.001–0.004 nats of Ouro's gate at 70 layers per token (2.3372, 2.3389, and 2.3399 vs. the gate's 2.3362; the highest-price variant matches to 0.0010 nats). The per-layer router was about 0.09 nats worse at the same compute, so the training method was the problem. But the router does not beat the gate. Retraining for 12M tokens recovers what Ouro learned over 7.7T, and the stop-only control comes out identical.

The router drove the "re-run half a round" option from 0.25% down to 0.01% of tokens. A direct check shows why:

- **On average, re-running half a round raises a token's loss** by 0.99, 0.93, 0.73 and 0.68 nats after rounds 1 to 4.
- **It helps 16–20% of tokens,** reducing loss by about 0.65–0.75 nats per helped token (0.12–0.13 nats averaged unconditionally across all tokens). But those tokens can only be picked out in hindsight, the same lottery as Finding 1.

Ouro only benefits from the loop it was trained on, whole rounds, and even a whole fifth round added nothing on the benchmarks.

## Finding 7: matched random edits recover most of the hindsight gain

Finding 1 argued that the hindsight gain is mostly selection. We tested that directly, with a rule fixed before running ([E13](../EXPERIMENTS.md)). For every token we replaced each layer edit with a random nudge to the token's input to one layer, the size of that layer's own update, and took the best of the same number of nudges in hindsight.

![Noise null](figures/fig5_noise_null.png)

*Left: hindsight gain against the number of options per token, for real layer edits (solid) and random nudges (dashed). Right: the same when a window of consecutive tokens must share one choice. 4,088 held-out positions per model.*

- **Noise keeps pace with real edits.** At the full option set, random nudges recover **102%** of the real gain on Gemma-4 E2B (0.823 vs 0.806 nats per token) and **93%** on Ouro-1.4B (0.573 vs 0.617). The two curves rise together from 1 option to all of them.
- **Ouro retains a small advantage over this control.** Real edits beat random nudges by 0.044 nats/token (95% CI 0.023–0.067). On E2B, the difference was −0.017 nats/token (95% CI −0.034 to 0.000, rounded). These differences describe the tested control. How much a learned router could recover remains open.
- **Noise size matters.** At half the size, noise recovers 92% on E2B and 59% on Ouro.

Inspired by Library of Layers, which routes windows of tokens, E13b estimated what happens when neighbouring tokens must share one choice. The estimated gain falls about threefold at 8 tokens and roughly an order of magnitude at 32, for real edits and noise alike. It is near zero at one choice per 512-token chunk. Real edits beat noise by 0.018–0.038 nats/token on E2B at 8 and 32 tokens. On Ouro they beat noise by 0.007 nats/token at 8 tokens (95% CI 0.002–0.013), and the comparison at 32 was unresolved. The screen sums isolated token effects and leaves interactions among jointly edited tokens unmeasured. [Library of Layers](https://arxiv.org/abs/2611.03526) · [E13b](../EXPERIMENTS.md#e13b-window-level-selection-screen-run-2026-11-09-cpu-from-e13s-saved-files)

## E15: what should an exit gate read?

We fit exit gates on frozen Ouro-1.4B and scored them on 128 held-out FineWeb-Edu chunks (130,944 tokens). The pre-registered primary metric averaged next-token loss over nine budgets from 50 to 90 layer applications per token.

**Verdict: INCONCLUSIVE.** The attention and confidence comparisons did not satisfy their pre-registered improvement rules. The combined gate improved on hidden state alone by **0.0027 nats/token** before charging feature compute (95% CI for the loss difference −0.0030 to −0.0024). That difference fell outside the ±0.0017 equivalence band, so the rule for hidden-state sufficiency also failed.

In the pre-specified secondary comparison (after fixing a post-run compute-charging bug on source-layer counts and forced-exit round 4; see SPEC.md), the combined gate was **worse by 0.0054 nats/token** (95% CI 0.0050–0.0058) after charging 1.96 layer-equivalents for each extra vocabulary readout and 0.020 per attention-tracked layer on decision rounds 1–3. The estimates come from the model configuration. All four rounds ran to collect features and losses, and the analysis scored the loss at the selected exit. The confidence-only gate ended on its learning-rate grid boundary. Gates trained jointly with alternative signals remain an open question. [Frozen spec](../SPEC.md) · [Generated report](../results/e15/REPORT.md)

## What we take from this

1. **Ouro's jointly trained gate improved ARC-Easy at similar layer cost.** The tested frozen-model routers failed to recover the hindsight gains from individual layer edits.
2. **Ouro's round-level gate beat our finer policy on four of five benchmarks.** The finer router rarely discovered the coordinated decision to drop the last round. The additive window screen found small estimated gains at longer windows.
3. **The size of a hindsight gain depends on the options available.** In E13, matched random perturbations recovered 93–102% of the real-edit gain. A learned policy needs its own held-out evaluation.

## Open questions

- **Jointly trained layer choice.** Can a model trained to choose which block runs next outperform a model trained only to choose when to stop, at the same compute? This would test a different setting from the frozen-model routers and E15.
- **Does any of this hold at larger scale?** The next target is a loop-converted Qwen3-8B (LoopUS, arXiv 2605.11011), whose built-in halting is decided per sequence rather than per token.

## Limitations

- **Small models:** 1.4B to 2B parameters for the main results. The 20k-token oracles are quick runs.
- **Small training budget:** our router trained on about 10M tokens; Ouro's gate trained over 7.7T.
- **Benchmark scoring:** each answer token follows its path against the other tokens' normal-pass K/V. That is exact for its own prediction, and it's the same accounting as Ouro's own early-exit evaluation, but it isn't a deployed decoding loop.
- **Compute accounting:** we count layer applications and estimate E15 feature costs. These experiments did not measure deployed decoding latency.

## Reproduce

All results are in `results/`; the experiment log is `EXPERIMENTS.md`.

```bash
python -m pytest -q tests                                               # 114 CPU tests
python oracle.py --model ByteDance/Ouro-1.4B --n_tokens 20000 --out ouro_quick && python probe.py --path ouro_quick/oracle.npz --out_dir ouro_quick
python bench.py --model ByteDance/Ouro-1.4B --policies base rounds:3 gate:0.2 --out bench   # benchmarks
python routed_ouro.py --variant router --no_lora --target_layers 72 --out r5/router72_frozen  # our router
python bench_compare.py --dir bench ... --a gate:0.2 --b rounds:3 --metric acc_norm        # paired tests
python diagnose_router.py --ckpt r5/router72_frozen/model.pt --out diag                     # why the router lost
python structured_router.py train --out sr && python structured_router.py eval --heads sr/heads.pt --out sr  # Finding 6
bash run_experiments.sh noise && MODEL=ByteDance/Ouro-1.4B bash run_experiments.sh noise   # Finding 7: noise control
python window_selection.py --oracle results/gemma-4-e2b-e13/oracle.npz --noise results/gemma-4-e2b-e13/noise.npz --out ws  # window screen
python scripts/make_findings_figs.py                                      # these figures
```
