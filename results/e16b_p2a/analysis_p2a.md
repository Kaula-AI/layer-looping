# E16b Phase 1 Analysis (`google/gemma-4-E2B`)

- **Primary SPEC_E16B Gate Verdict:** `NO-GO` (SESOI = `0.01` nats/token)
- **Block-Choice Gate (`callable_tail` vs `tail_halt`):** `FAIL`

## 1. Held-out NLL, Active FLOPs, & Real Decode Latency

| Arm | Steps | Held-out NLL | Mean Tail Steps | Active Non-Readout GFLOPs | Train PFLOPs | B=1 ms/tok (Speedup) | B=8 ms/tok (Speedup) | B=8 Batch-Max | Spearman | KV Drift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `deepsup_delta_kl` | 400 | 2.1034 | 5.000 | 3.932 | 211.017 | 59.2 | 8.1 | 5.00 | +0.000 | 0.0000 |
| `tail_halt_kl_lo` | 400 | 2.2679 | 2.827 | 2.745 | 211.017 | 52.8 | 10.0 | 4.55 | +0.323 | 0.7500 |
| `tail_halt_kl_mid` | 400 | 2.4631 | 2.237 | 2.423 | 211.017 | 45.9 | 8.1 | 3.75 | +0.225 | 0.7500 |
| `tail_halt_kl_p0.12` | 400 | 2.1011 | 3.862 | 3.310 | 211.017 | 55.4 | 8.7 | 4.99 | +0.399 | 0.5625 |
| `tail_repeat_s7` | 400 | 2.0177 | 4.471 | 3.643 | 246.615 | 104.1 | 12.6 | 5.00 | +0.374 | 0.6875 |
| `uniform_trunc_2_kl` | 400 | 3.0079 | 2.000 | 2.293 | 94.296 | 42.0 | 5.1 | 2.00 | - | 0.0000 |
| `uniform_trunc_3_kl` | 400 | 2.4224 | 3.000 | 2.839 | 105.028 | 48.7 | 6.8 | 3.00 | - | 0.0000 |
| `uniform_trunc_3_kl_fm` | 720 | 2.3820 | 3.000 | 2.839 | 189.050 | 44.0 | 5.7 | 3.00 | - | 0.0000 |
| `uniform_trunc_4_kl` | 400 | 2.2138 | 4.000 | 3.386 | 115.760 | 53.7 | 7.2 | 4.00 | - | 0.0000 |

## 2. Paired Chunk-Bootstrap Comparisons (95% CI, negative = adaptive better)

| Adaptive Arm | vs Static Pareto (95% CI) | vs DeepSup-Delta (95% CI) | vs Tail-Halt (95% CI) | Shuffled Exits (+=good) | Majority Path (+=good) | Shuffled Blocks (+=good) |
|---|---|---|---|---|---|---|
| `deepsup_delta_kl` | +0.0534 [+0.0501, +0.0565] | - | - | - | - | - |
| `tail_halt_kl_lo` | -0.2558 [-0.2767, -0.2345] | -0.5951 [-0.6233, -0.5665] | - | +0.6016 [+0.5710, +0.6323] | - | - |
| `tail_halt_kl_mid` | -0.4059 [-0.4338, -0.3783] | -0.6904 [-0.7231, -0.6575] | - | +0.7105 [+0.6761, +0.7448] | - | - |
| `tail_halt_kl_p0.12` | -0.1359 [-0.1469, -0.1248] | -0.2519 [-0.2663, -0.2370] | - | +0.2998 [+0.2806, +0.3196] | - | - |
| `tail_repeat_s7` | - | - | - | +0.1519 [+0.1414, +0.1627] | - | - |

## 3. Paired Downstream Benchmarks (Stage C)

| Checkpoint | ARC-C (`acc_norm`) | MMLU (`acc`) | HellaSwag (`acc_norm`) | GSM8K (`acc`, B=1 ms/tok) |
|---|---:|---:|---:|---:|
| `base` | 49.8% (35.0L) | 55.8% (35.0L) | 72.2% (35.0L) | 22.7% (94.9ms, 35.0L) |
| `p1_tail_halt_p0.10_merged` | 45.2% (33.4L) | 50.8% (34.5L) | 71.4% (32.4L) | 25.3% (74.5ms, 26.4L) |
| `p1_tail_halt_p0.25_merged` | 44.0% (30.8L) | 39.2% (30.3L) | 69.0% (29.3L) | 22.0% (40.7ms, 23.5L) |
| `p1_uniform_trunc_4_merged` | 41.8% (31.0L) | 46.8% (31.0L) | 69.0% (31.0L) | 26.0% (79.8ms, 31.0L) |
| `tail_halt_kl_lo` | 43.0% (29.3L) | 25.8% (20.7L) | 68.2% (27.3L) | 12.0% (37.1ms, 21.6L) |
| `tail_halt_kl_mid` | 35.8% (26.3L) | 21.6% (19.0L) | 62.0% (24.5L) | 5.3% (35.9ms, 20.6L) |
| `tail_halt_kl_p0.12` | 46.4% (33.1L) | 53.6% (35.0L) | 71.0% (31.5L) | 20.7% (41.9ms, 24.8L) |
| `tail_repeat_s7` | 46.6% (34.3L) | 52.6% (34.9L) | 72.2% (34.0L) | 28.7% (49.9ms, 28.9L) |
| `uniform_trunc_3_kl` | 37.0% (27.0L) | 29.4% (27.0L) | 61.6% (27.0L) | 14.7% (41.6ms, 27.0L) |
| `uniform_trunc_4_kl` | 45.0% (31.0L) | 53.8% (31.0L) | 69.4% (31.0L) | 20.7% (48.6ms, 31.0L) |
