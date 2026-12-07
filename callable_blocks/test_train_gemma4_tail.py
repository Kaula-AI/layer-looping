"""End-to-end CPU tests for `callable_blocks/train_gemma4_tail.py` (zero downloads via --tiny_test).

Verifies:
  1. All 5 arms (`lora_control`, `uniform_trunc`, `deepsup_delta`, `tail_halt`, `callable_tail`)
     run cleanly with `bfloat16` base + `fp32` adapters, `grad_accum=2`, and `checkpoint_readout=True`.
  2. Atomic checkpoint save + `--resume` mid-run works cleanly.
  3. Tuning-split calibration (`majority_path`, `delta_taus`), `shuffled_exits`, `shuffled_blocks`,
     `paired_chunk_bootstrap`, Day-1 `model_info`, and `B=1`/`B=2` decode latency outputs.
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from callable_blocks.train_gemma4_tail import (  # noqa: E402
    paired_chunk_bootstrap,
    parse_args,
    run_experiment,
)


@pytest.mark.parametrize(
    "arm,extra",
    [
        ("lora_control", []),
        ("uniform_trunc", ["--max_steps", "2"]),
        ("deepsup_delta", ["--delta_taus", "0.05,0.2,0.5"]),
        ("tail_halt", ["--eval_halt_qs", "0.3,0.5,0.8"]),
        ("callable_tail", ["--eval_halt_qs", "0.5", "--route_mode", "top1_pair"]),
    ],
)
def test_all_five_arms_tiny_e2e_bfloat16(tmp_path, arm, extra):
    out_dir = str(tmp_path / arm)
    argv = [
        "--tiny_test",
        "--arm", arm,
        "--dtype", "bfloat16",
        "--device", "cpu",
        "--steps", "4",
        "--batch", "2",
        "--grad_accum", "2",
        "--seq_len", "20",
        "--tune_chunks", "4",
        "--eval_chunks", "6",
        "--eval_batch", "2",
        "--token_chunk_size", "16",
        "--decode_n_prompts", "2",
        "--decode_prompt_len", "10",
        "--decode_new_tokens", "4",
        "--decode_batch_sizes", "1,2",
        "--log_every", "2",
        "--save_every", "2",
        "--out", out_dir,
    ] + extra
    res = run_experiment(parse_args(argv))

    assert os.path.exists(os.path.join(out_dir, "results.json"))
    assert os.path.exists(os.path.join(out_dir, "adapter_state.pt"))
    assert os.path.exists(os.path.join(out_dir, "train_state.pt"))
    assert res["model_info"]["num_kv_shared_layers"] == 6
    assert res["eval"]["primary"]["nll"] > 0
    assert len(res["eval"]["primary"]["chunk_nlls"]) == 6
    assert "B1" in res["decode_latency"] and "B2" in res["decode_latency"]

    if arm == "deepsup_delta":
        assert "selected_tau" in res["eval"]
        assert len(res["eval"]["eval_delta_curve"]) == 3
    if arm == "tail_halt":
        assert "shuffled_exits" in res["eval"]["controls"]
        assert "spearman_steps_vs_base_nll" in res["eval"]["primary"]
    if arm == "callable_tail":
        assert "tuning_majority_path" in res["eval"]["controls"]
        assert "majority_path" in res["eval"]["controls"]
        assert "shuffled_blocks" in res["eval"]["controls"]


def test_atomic_resume_and_paired_bootstrap(tmp_path):
    out_dir = str(tmp_path / "resume_run")
    base_argv = [
        "--tiny_test",
        "--arm", "tail_halt",
        "--dtype", "float32",
        "--device", "cpu",
        "--batch", "2",
        "--grad_accum", "1",
        "--seq_len", "18",
        "--tune_chunks", "4",
        "--eval_chunks", "4",
        "--eval_batch", "2",
        "--eval_halt_qs", "0.5",
        "--decode_n_prompts", "2",
        "--decode_prompt_len", "8",
        "--decode_new_tokens", "3",
        "--log_every", "1",
        "--save_every", "2",
        "--out", out_dir,
    ]
    # Run first 2 steps
    r1 = run_experiment(parse_args(base_argv + ["--steps", "2"]))
    assert len(r1["step_logs"]) == 2

    # Resume for 2 more steps (steps 2 and 3)
    r2 = run_experiment(parse_args(base_argv + ["--steps", "4", "--resume"]))
    assert len(r2["step_logs"]) == 4
    assert [x["step"] for x in r2["step_logs"]] == [0, 1, 2, 3]

    # Paired bootstrap sanity
    ci = paired_chunk_bootstrap(r2["eval"]["primary"]["chunk_nlls"], r1["eval"]["primary"]["chunk_nlls"], n_boot=500)
    assert ci["ci95_lo"] <= ci["mean_diff"] <= ci["ci95_hi"]
    # Verify JSON on disk is valid and parseable
    with open(os.path.join(out_dir, "results.json")) as f:
        disk = json.load(f)
    assert disk["args"]["steps"] == 4



def test_train_distill_gated_repeat_and_merged_bench(tmp_path):
    """End-to-end test: teacher KL distillation + S_max > n_blocks gated repeat + merged LoRA decode & bench."""
    from callable_blocks.eval_gemma4_bench import parse_args as bench_parse, run_benchmark

    out_dir = str(tmp_path / "tail_kl_repeat")
    res = run_experiment(parse_args([
        "--tiny_test",
        "--arm", "tail_halt",
        "--n_blocks", "3",
        "--max_steps", "5",
        "--steps", "4",
        "--batch", "2",
        "--grad_accum", "1",
        "--seq_len", "16",
        "--tune_chunks", "4",
        "--eval_chunks", "4",
        "--distill_alpha", "0.7",
        "--distill_temp", "1.0",
        "--step_penalty", "0.05",
        "--decode_n_prompts", "2",
        "--decode_prompt_len", "6",
        "--decode_new_tokens", "4",
        "--dtype", "float32",
        "--device", "cpu",
        "--out", out_dir,
    ]))
    assert "teacher_extra_fwd_flops" in res["train_fwd_flops_per_tok"]
    assert res["decode_latency_merged"] is not None
    assert "B1" in res["decode_latency_merged"]
    assert res["tail_config"]["max_steps"] == 5

    # Run eval_gemma4_bench with --merge_lora on the saved checkpoint
    bench_out = str(tmp_path / "bench")
    b_res = run_benchmark(bench_parse([
        "--tiny_test",
        "--adapter_dir", out_dir,
        "--merge_lora",
        "--tag", "tail_kl_merged",
        "--tasks", "arc_challenge",
        "--n_mc", "4",
        "--n_gsm8k", "2",
        "--gsm8k_max_new", "6",
        "--dtype", "float32",
        "--device", "cpu",
        "--out", bench_out,
    ]))
    assert "arc_challenge" in b_res and "gsm8k" in b_res
