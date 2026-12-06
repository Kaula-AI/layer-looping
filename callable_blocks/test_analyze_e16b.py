"""Unit tests for E16b analysis pipeline (`callable_blocks/analyze_e16b.py`)."""

from __future__ import annotations

import json
import os

import numpy as np

from callable_blocks.analyze_e16b import (
    analyze_e16b,
    exact_mcnemar_p,
    interpolate_paired_curve,
    paired_bootstrap_ci,
    plot_pareto,
    render_markdown,
)


def _write_arm(root: str, name: str, arm_type: str, nll: float, steps: float, flops: float, b1: float, extra_eval=None):
    d = os.path.join(root, name)
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(123)
    base_chunks = 2.0 + rng.normal(0.0, 0.2, size=64)
    chunks = (base_chunks - base_chunks.mean() + nll).tolist()
    ev = {
        "primary": {
            "nll": float(np.mean(chunks)),
            "chunk_nlls": chunks,
            "mean_steps": steps,
            "active_non_readout_flops": flops,
            "active_total_flops": flops + 8e8,
            "batch_max_steps": {"1": steps, "8": min(5.0, steps + 0.8)},
            "spearman_steps_vs_base_nll": 0.35 if arm_type in ("tail_halt", "callable_tail") else None,
            "kv_mismatch_max_diff": 0.0,
            "exit_shares": {"step_1": 0.0, "step_2": 0.0, "step_3": 0.5, "step_4": 0.0, "step_5": 0.5},
            "block_exec_freq": [1.0, 1.0, 1.0, 0.5, 0.5],
        },
        "controls": {},
    }
    if extra_eval:
        ev.update(extra_eval)
    obj = {
        "args": {"arm": arm_type, "steps": 400},
        "train_fwd_flops_per_tok": 4e9,
        "total_train_tokens": 6_553_600,
        "eval": ev,
        "decode_latency": {
            "B1": {"ms_per_tok": b1},
            "B8": {"ms_per_tok": b1 / 7.0},
        },
    }
    with open(os.path.join(d, "results.json"), "w") as f:
        json.dump(obj, f)


def test_paired_bootstrap_and_mcnemar():
    rng = np.random.default_rng(0)
    b = rng.normal(2.0, 0.3, size=256)
    a = b - 0.05  # strictly better by -0.05 on every chunk
    ci = paired_bootstrap_ci(a, b, n_boot=2000, seed=1)
    assert abs(ci["mean_diff"] - (-0.05)) < 1e-12
    assert ci["ci_hi"] < -0.049
    assert ci["p_boot"] == 0.0

    # McNemar: 10 wins vs 0 losses -> exact two-sided p = 2 / 2^10 = 2/1024
    mc = exact_mcnemar_p([1] * 10 + [0] * 10, [0] * 20)
    assert mc["n10"] == 10 and mc["n01"] == 0
    assert abs(mc["p_mcnemar"] - (2.0 / 1024.0)) < 1e-12


def test_interpolate_paired_curve():
    c0 = np.array([2.4, 2.6])
    c1 = np.array([2.0, 2.2])
    out = interpolate_paired_curve(3.0, [(2.0, c0, "u2"), (4.0, c1, "u4")])
    assert out is not None
    arr, desc = out
    assert np.allclose(arr, np.array([2.2, 2.4]))
    assert "u2" in desc and "u4" in desc
    assert interpolate_paired_curve(10.0, [(2.0, c0, "u2"), (4.0, c1, "u4")]) is None


def test_analyze_e16b_end_to_end_and_plot(tmp_path):
    root = str(tmp_path)
    _write_arm(root, "uniform_trunc_2", "uniform_trunc", 2.30, 2.0, 2.0e9, 40.0)
    _write_arm(root, "uniform_trunc_3", "uniform_trunc", 2.15, 3.0, 3.0e9, 48.0)
    _write_arm(root, "uniform_trunc_4", "uniform_trunc", 2.05, 4.0, 4.0e9, 55.0)
    _write_arm(root, "lora_control", "lora_control", 2.00, 5.0, 5.0e9, 62.0)

    # deepsup_delta curve (worse than tail_halt)
    rng = np.random.default_rng(123)
    base_chunks = 2.0 + rng.normal(0.0, 0.2, size=64)
    ds_curve = {
        "tau_0.05": {"nll": 2.25, "chunk_nlls": (base_chunks - base_chunks.mean() + 2.25).tolist(), "active_non_readout_flops": 2.5e9},
        "tau_0.01": {"nll": 2.10, "chunk_nlls": (base_chunks - base_chunks.mean() + 2.10).tolist(), "active_non_readout_flops": 3.5e9},
    }
    _write_arm(root, "deepsup_delta", "deepsup_delta", 2.17, 3.0, 3.0e9, 52.0, extra_eval={"eval_delta_curve": ds_curve})

    # tail_halt beating both static (2.15) and deepsup (2.175) at 3.0 GFLOPs with 1.24x speedup
    shuf_chunks = (base_chunks - base_chunks.mean() + 2.22).tolist()
    _write_arm(
        root,
        "tail_halt_p0.25",
        "tail_halt",
        2.08,
        3.0,
        3.0e9,
        50.0,
        extra_eval={"controls": {"shuffled_exits": {"nll": 2.22, "chunk_nlls": shuf_chunks}}},
    )

    rep = analyze_e16b(root, n_boot=1000, seed=0)
    assert rep["spec_gate"]["primary_verdict"] == "GO"
    cand = rep["spec_gate"]["candidates"]["tail_halt_p0.25"]
    assert cand["pass_static_pareto"] is True
    assert cand["pass_deepsup_delta"] is True
    assert cand["pass_shuffled_exits"] is True
    assert cand["pass_b1_speedup_1.15x"] is True

    md = render_markdown(rep)
    assert "GO" in md and "tail_halt_p0.25" in md

    fig_path = os.path.join(root, "pareto.png")
    plot_pareto(root, fig_path)
    assert os.path.exists(fig_path) and os.path.getsize(fig_path) > 1000
