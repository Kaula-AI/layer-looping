"""CPU tests for `callable_blocks/eval_gemma4_bench.py` (MC scoring, GSM8K decode, paired comparison)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from callable_blocks.eval_gemma4_bench import (  # noqa: E402
    extract_gsm8k_num,
    paired_mc_compare,
    parse_args as bench_parse_args,
    run_benchmark,
)
from callable_blocks.train_gemma4_tail import parse_args as train_parse_args, run_experiment  # noqa: E402


def test_gsm8k_extractor_and_paired_compare():
    assert extract_gsm8k_num("Work... #### 1,234") == 1234.0
    assert extract_gsm8k_num("So the answer is -42.5.") == -42.5
    assert extract_gsm8k_num("no digits here") is None

    ra = [{"acc_norm": 1}, {"acc_norm": 1}, {"acc_norm": 0}, {"acc_norm": 1}]
    rb = [{"acc_norm": 1}, {"acc_norm": 0}, {"acc_norm": 0}, {"acc_norm": 0}]
    cmp = paired_mc_compare(ra, rb, metric="acc_norm", n_boot=500)
    assert cmp["n"] == 4 and cmp["n_a_only"] == 2 and cmp["n_b_only"] == 0
    assert abs(cmp["diff_a_minus_b"] - 0.5) < 1e-9


def test_eval_bench_e2e_base_and_trained_adapters(tmp_path):
    # Train tiny tail_halt and callable_tail adapters, then run MC + GSM8K benchmarks on all 3!
    bench_out = str(tmp_path / "bench")

    # 1. Unmodified base
    s_base = run_benchmark(bench_parse_args([
        "--tiny_test", "--tag", "base", "--tasks", "arc_challenge,mmlu",
        "--n_mc", "4", "--n_gsm8k", "3", "--gsm8k_max_new", "6",
        "--dtype", "float32", "--device", "cpu", "--out", bench_out,
    ]))
    assert "arc_challenge" in s_base and "mmlu" in s_base and "gsm8k" in s_base

    # 2. Trained callable_tail adapter (normal + majority_path control)
    ad_dir = str(tmp_path / "cb_adapter")
    run_experiment(train_parse_args([
        "--tiny_test", "--arm", "callable_tail", "--dtype", "bfloat16", "--device", "cpu",
        "--steps", "2", "--batch", "2", "--grad_accum", "1", "--seq_len", "16",
        "--tune_chunks", "4", "--eval_chunks", "4", "--eval_batch", "2",
        "--eval_halt_qs", "0.5", "--decode_n_prompts", "2", "--decode_prompt_len", "8",
        "--decode_new_tokens", "3", "--save_every", "2", "--out", ad_dir,
    ]))

    s_cb = run_benchmark(bench_parse_args([
        "--tiny_test", "--adapter_dir", ad_dir, "--tag", "cb_norm", "--tasks", "arc_challenge",
        "--n_mc", "4", "--n_gsm8k", "3", "--gsm8k_max_new", "6",
        "--dtype", "bfloat16", "--device", "cpu", "--out", bench_out,
    ]))
    s_maj = run_benchmark(bench_parse_args([
        "--tiny_test", "--adapter_dir", ad_dir, "--tag", "cb_maj", "--tasks", "arc_challenge",
        "--n_mc", "4", "--n_gsm8k", "0", "--eval_mode", "majority_path",
        "--dtype", "bfloat16", "--device", "cpu", "--out", bench_out,
    ]))
    assert s_cb["gsm8k"]["b1_decode_ms_per_tok"] > 0
    assert s_maj["arc_challenge"]["n"] == 4

    # Verify JSONL outputs are valid and pairable
    rows_base = [json.loads(l) for l in open(os.path.join(bench_out, "arc_challenge_base.jsonl"))]
    rows_cb = [json.loads(l) for l in open(os.path.join(bench_out, "arc_challenge_cb_norm.jsonl"))]
    cmp = paired_mc_compare(rows_cb, rows_base, metric="acc_norm", n_boot=500)
    assert cmp["n"] == 4
