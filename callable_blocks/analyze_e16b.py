"""E16b Phase 1 Analysis: Recompute all Pareto tables, paired bootstrap CIs, McNemar tests, and figures from raw JSON/JSONL.

Reads raw outputs from `train_gemma4_tail.py` (`<arm>/results.json`) and `eval_gemma4_bench.py`
(`bench/summary_<tag>.json` + `bench/<tag>_<task>.jsonl`) under `--results_dir`, and evaluates the
pre-registered GO/NO-GO decision rule in `callable_blocks/SPEC_E16B.md`.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def paired_bootstrap_ci(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap 95% CI for mean(a - b) (negative means a has lower NLL / better)."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    if va.shape != vb.shape or va.size == 0:
        raise ValueError(f"Mismatched or empty paired arrays: {va.shape} vs {vb.shape}")
    diff = va - vb
    n = diff.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    # Two-sided empirical bootstrap p-value against 0
    p_le = float((means <= 0.0).mean())
    p_ge = float((means >= 0.0).mean())
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "mean_diff": float(diff.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_boot": p_two,
        "n": int(n),
    }


def exact_mcnemar_p(a_correct: Sequence[int], b_correct: Sequence[int]) -> Dict[str, float]:
    """Exact two-sided McNemar test on paired binary outcomes (no scipy dependency required)."""
    va = np.asarray(a_correct, dtype=np.int64)
    vb = np.asarray(b_correct, dtype=np.int64)
    if va.shape != vb.shape:
        raise ValueError(f"Mismatched binary arrays: {va.shape} vs {vb.shape}")
    n10 = int(((va == 1) & (vb == 0)).sum())
    n01 = int(((va == 0) & (vb == 1)).sum())
    n = n10 + n01
    if n == 0:
        return {"n10": 0, "n01": 0, "p_mcnemar": 1.0}
    k = min(n10, n01)
    # Exact binomial tail P(X <= k | n, 0.5) * 2
    denom = 2.0 ** n
    tail = sum(math.comb(n, i) for i in range(k + 1)) / denom
    return {"n10": n10, "n01": n01, "p_mcnemar": float(min(1.0, 2.0 * tail))}


def interpolate_paired_curve(
    target_x: float,
    curve_points: Sequence[Tuple[float, np.ndarray, str]],
) -> Optional[Tuple[np.ndarray, str]]:
    """Linearly interpolate per-chunk NLLs along a monotonic x (FLOPs or steps) curve.

    Each curve point is `(x_val, chunk_nlls_array, label)`.
    Returns `(interpolated_chunk_nlls, bracket_description)` or `None` if outside range.
    """
    pts = sorted(curve_points, key=lambda p: p[0])
    if len(pts) < 2:
        return None
    # Clamp tiny numerical boundary drift (<= 1% of span), otherwise return None if outside hull
    span = max(1e-9, pts[-1][0] - pts[0][0])
    if target_x < pts[0][0] - 0.01 * span or target_x > pts[-1][0] + 0.01 * span:
        return None
    tx = min(max(target_x, pts[0][0]), pts[-1][0])
    for i in range(len(pts) - 1):
        x0, c0, l0 = pts[i]
        x1, c1, l1 = pts[i + 1]
        if x0 <= tx <= x1:
            if abs(x1 - x0) < 1e-12:
                return c0.copy(), f"{l0}"
            w = (tx - x0) / (x1 - x0)
            interp = (1.0 - w) * c0 + w * c1
            return interp, f"{1.0 - w:.2f}*{l0} + {w:.2f}*{l1}"
    return None


def load_stage_b_arms(results_dir: str) -> Dict[str, dict]:
    """Load all non-tuning `<arm>/results.json` runs under `results_dir`."""
    arms: Dict[str, dict] = {}
    for p in sorted(glob.glob(os.path.join(results_dir, "*", "results.json"))):
        name = os.path.basename(os.path.dirname(p))
        if name.startswith("tune_"):
            continue
        arms[name] = json.load(open(p))
    return arms


def load_stage_c_bench(results_dir: str) -> Dict[str, dict]:
    """Load all `bench/summary_<tag>.json` and paired JSONL rows under `results_dir/bench`."""
    bench_dir = os.path.join(results_dir, "bench")
    out: Dict[str, dict] = {}
    if not os.path.isdir(bench_dir):
        return out
    for p in sorted(glob.glob(os.path.join(bench_dir, "summary_*.json"))):
        tag = os.path.basename(p)[len("summary_"):-len(".json")]
        summary = json.load(open(p))
        rows_by_task: Dict[str, List[dict]] = {}
        tasks = list(summary.get("summaries", {}).keys()) or (
            list(summary.get("mc", {}).keys()) + (["gsm8k"] if summary.get("gsm8k") else [])
        )
        for task in tasks:
            for cand in (f"{task}_{tag}.jsonl", f"{tag}_{task}.jsonl"):
                jp = os.path.join(bench_dir, cand)
                if os.path.exists(jp):
                    rows_by_task[task] = [json.loads(line) for line in open(jp) if line.strip()]
                    break
        out[tag] = {"summary": summary, "rows": rows_by_task}
    return out


def analyze_e16b(results_dir: str, *, n_boot: int = 10000, seed: int = 42) -> Dict[str, object]:
    arms = load_stage_b_arms(results_dir)
    bench = load_stage_c_bench(results_dir)

    # 1. Core table rows
    arm_rows: List[Dict[str, object]] = []
    lora_b1 = arms["lora_control"]["decode_latency"]["B1"]["ms_per_tok"] if "lora_control" in arms else None
    lora_b8 = arms["lora_control"]["decode_latency"]["B8"]["ms_per_tok"] if "lora_control" in arms else None

    for name, d in arms.items():
        pr = d["eval"]["primary"]
        dec = d.get("decode_latency", {})
        b1 = dec.get("B1", {}).get("ms_per_tok")
        b8 = dec.get("B8", {}).get("ms_per_tok")
        b1_sp = (lora_b1 / b1) if (lora_b1 and b1) else None
        b8_sp = (lora_b8 / b8) if (lora_b8 and b8) else None
        tf_raw = d.get("train_fwd_flops_per_tok", 0.0)
        if isinstance(tf_raw, dict) and "train_total_flops_per_tok" in tf_raw:
            train_flops_total = float(tf_raw["train_total_flops_per_tok"]) * float(d.get("total_train_tokens", 0))
        else:
            tf_per_tok = float(tf_raw["total_flops"]) if isinstance(tf_raw, dict) else float(tf_raw)
            train_flops_total = tf_per_tok * float(d.get("total_train_tokens", 0)) * 3.0
        arm_rows.append({
            "arm": name,
            "arm_type": d["args"]["arm"],
            "steps": d["args"]["steps"],
            "nll": pr["nll"],
            "mean_steps": pr["mean_steps"],
            "active_non_readout_gflops": pr["active_non_readout_flops"] / 1e9,
            "active_total_gflops": pr["active_total_flops"] / 1e9,
            "train_total_pflops": train_flops_total / 1e15,
            "b1_ms": b1,
            "b1_speedup_vs_lora": b1_sp,
            "b8_ms": b8,
            "b8_speedup_vs_lora": b8_sp,
            "batch_max_8": pr.get("batch_max_steps", {}).get("8"),
            "spearman": pr.get("spearman_steps_vs_base_nll"),
            "kv_mismatch_max_diff": pr.get("kv_mismatch_max_diff"),
            "exit_shares": pr.get("exit_shares"),
            "block_exec_freq": pr.get("block_exec_freq"),
        })

    # 2. Build static Pareto curves dynamically (supporting both CE and KL arms + E2B/E4B block counts)
    def _build_static_curve(is_kl: bool) -> List[Tuple[float, np.ndarray, str]]:
        pts: List[Tuple[float, np.ndarray, str]] = []
        for sname, sd in arms.items():
            arm_t = sd["args"]["arm"]
            sd_kl = float(sd["args"].get("distill_alpha", 0.0)) > 0.0
            if arm_t == "uniform_trunc" and ("flopmatch" not in sname) and (sd_kl == is_kl):
                pr = sd["eval"]["primary"]
                pts.append((float(pr["active_non_readout_flops"]), np.asarray(pr["chunk_nlls"]), sname))
            elif (not is_kl) and sname == "lora_control":
                pr = sd["eval"]["primary"]
                pts.append((float(pr["active_non_readout_flops"]), np.asarray(pr["chunk_nlls"]), sname))
        if is_kl:
            # Pure-KL upper anchor: unmodified base model (KL = 0 at full M blocks)
            for sd in arms.values():
                bu = sd["eval"].get("base_unmodified")
                if bu is not None and "chunk_nlls" in bu:
                    ref_fl = max((float(x["eval"]["primary"]["active_non_readout_flops"]) for x in arms.values()), default=0.0)
                    if "lora_control" in arms:
                        ref_fl = float(arms["lora_control"]["eval"]["primary"]["active_non_readout_flops"])
                    elif ref_fl > 0.0:
                        pass
                    pts.append((ref_fl, np.asarray(bu["chunk_nlls"]), "base_unmodified"))
                    break
        return pts

    static_curve_ce = _build_static_curve(is_kl=False)
    static_curve_kl = _build_static_curve(is_kl=True)

    # Build deepsup_delta curves separately for CE and KL regimes
    def _build_deepsup_curve(is_kl: bool) -> List[Tuple[float, np.ndarray, str]]:
        pts: List[Tuple[float, np.ndarray, str]] = []
        for sname, sd in arms.items():
            if sd["args"]["arm"] == "deepsup_delta" and (float(sd["args"].get("distill_alpha", 0.0)) > 0.0) == is_kl:
                dc = sd["eval"].get("eval_delta_curve", {})
                for tau_k, entry in dc.items():
                    if "chunk_nlls" in entry and "active_non_readout_flops" in entry:
                        pts.append((float(entry["active_non_readout_flops"]), np.asarray(entry["chunk_nlls"]), f"{sname}({tau_k})"))
        return pts

    deepsup_curve_ce = _build_deepsup_curve(is_kl=False)
    deepsup_curve_kl = _build_deepsup_curve(is_kl=True)

    # Build tail_halt curve for callable_tail comparison
    tail_halt_curve: List[Tuple[float, np.ndarray, str]] = []
    for name, d in arms.items():
        if d["args"]["arm"] == "tail_halt":
            pr = d["eval"]["primary"]
            tail_halt_curve.append((float(pr["active_non_readout_flops"]), np.asarray(pr["chunk_nlls"]), name))

    # 3. Paired Pareto comparisons & controls for each adaptive arm
    comparisons: Dict[str, Dict[str, object]] = {}
    for name, d in arms.items():
        if d["args"]["arm"] not in ("tail_halt", "callable_tail", "deepsup_delta"):
            continue
        pr = d["eval"]["primary"]
        cn = np.asarray(pr["chunk_nlls"], dtype=np.float64)
        fl = float(pr["active_non_readout_flops"])
        comp: Dict[str, object] = {
            "nll": float(pr["nll"]),
            "mean_steps": float(pr["mean_steps"]),
            "active_non_readout_gflops": fl / 1e9,
        }

        # vs static Pareto interpolation (strictly matching KL vs CE regimes!)
        arm_is_kl = float(d["args"].get("distill_alpha", 0.0)) > 0.0
        sc_use = static_curve_kl if (arm_is_kl and len(static_curve_kl) >= 2) else static_curve_ce
        st_interp = interpolate_paired_curve(fl, sc_use)
        if st_interp is not None:
            ref_cn, desc = st_interp
            ci = paired_bootstrap_ci(cn, ref_cn, n_boot=n_boot, seed=seed)
            ci["comparator"] = desc
            comp["vs_static_pareto"] = ci

        # vs deepsup_delta curve (matching KL vs CE regime)
        ds_use = deepsup_curve_kl if (arm_is_kl and len(deepsup_curve_kl) >= 2) else deepsup_curve_ce
        if d["args"]["arm"] in ("tail_halt", "callable_tail") and len(ds_use) >= 2:
            ds_interp = interpolate_paired_curve(fl, ds_use)
            if ds_interp is not None:
                ref_cn, desc = ds_interp
                ci = paired_bootstrap_ci(cn, ref_cn, n_boot=n_boot, seed=seed)
                ci["comparator"] = desc
                comp["vs_deepsup_delta"] = ci

        # callable_tail vs tail_halt Pareto curve
        if d["args"]["arm"] == "callable_tail" and len(tail_halt_curve) >= 2:
            th_interp = interpolate_paired_curve(fl, tail_halt_curve)
            if th_interp is not None:
                ref_cn, desc = th_interp
                ci = paired_bootstrap_ci(cn, ref_cn, n_boot=n_boot, seed=seed)
                ci["comparator"] = desc
                comp["vs_tail_halt"] = ci

        # vs lora_control & lora_control_flopmatch directly
        for ref_name in ("lora_control", "lora_control_flopmatch"):
            if ref_name in arms:
                ref_cn = np.asarray(arms[ref_name]["eval"]["primary"]["chunk_nlls"], dtype=np.float64)
                comp[f"vs_{ref_name}"] = paired_bootstrap_ci(cn, ref_cn, n_boot=n_boot, seed=seed)

        # Controls: control - learned (positive means control degrades quality!)
        ctrls = d["eval"].get("controls", {})
        ctrl_out: Dict[str, object] = {}
        for cname in ("shuffled_exits", "majority_path", "shuffled_blocks"):
            if cname in ctrls and "chunk_nlls" in ctrls[cname]:
                c_cn = np.asarray(ctrls[cname]["chunk_nlls"], dtype=np.float64)
                ctrl_out[cname] = paired_bootstrap_ci(c_cn, cn, n_boot=n_boot, seed=seed)
        comp["controls_degradation"] = ctrl_out
        comparisons[name] = comp

    # 4. Stage C paired benchmark comparisons
    bench_comparisons: Dict[str, object] = {}
    if bench:
        tags = sorted(bench.keys())
        ref_tags = [t for t in ("base", "lora_control", "uniform_trunc_3") if t in bench]
        for tag in tags:
            b_item = bench[tag]
            entry: Dict[str, object] = {"summary": b_item["summary"], "paired_vs": {}}
            for ref in ref_tags:
                if ref == tag:
                    continue
                pair_tasks: Dict[str, object] = {}
                for task, rows in b_item["rows"].items():
                    if task not in bench[ref]["rows"]:
                        continue
                    r_ref = bench[ref]["rows"][task]
                    if len(rows) != len(r_ref):
                        continue
                    key = "acc_norm" if task in ("arc_challenge", "hellaswag") else "acc"
                    va = [int(r[key]) for r in rows]
                    vb = [int(r[key]) for r in r_ref]
                    ci = paired_bootstrap_ci(va, vb, n_boot=n_boot, seed=seed)
                    mc = exact_mcnemar_p(va, vb)
                    pair_tasks[task] = {**ci, **mc, "metric": key}
                entry["paired_vs"][ref] = pair_tasks
            bench_comparisons[tag] = entry

    # 5. Evaluate SPEC_E16B.md GO / NO-GO gate
    sesoi = 0.010
    gate_candidates: Dict[str, dict] = {}
    any_primary_pass = False
    for name, comp in comparisons.items():
        if arms[name]["args"]["arm"] not in ("tail_halt", "callable_tail"):
            continue
        vs_st = comp.get("vs_static_pareto")
        vs_ds = comp.get("vs_deepsup_delta")
        shuf = comp.get("controls_degradation", {}).get("shuffled_exits")
        b1 = arms[name].get("decode_latency", {}).get("B1", {}).get("ms_per_tok")
        b1_sp = (lora_b1 / b1) if (lora_b1 and b1) else 0.0

        pass_static = bool(vs_st and vs_st["ci_hi"] < 0.0 and vs_st["mean_diff"] <= -sesoi)
        pass_deepsup = bool(vs_ds and vs_ds["ci_hi"] < 0.0 and vs_ds["mean_diff"] <= -sesoi) if vs_ds else False
        pass_shuf = bool(shuf and shuf["ci_lo"] > 0.0)
        pass_speed = bool(b1_sp > 1.15)
        passed = pass_static and pass_deepsup and pass_shuf and pass_speed
        if passed:
            any_primary_pass = True
        gate_candidates[name] = {
            "pass_static_pareto": pass_static,
            "pass_deepsup_delta": pass_deepsup,
            "pass_shuffled_exits": pass_shuf,
            "pass_b1_speedup_1.15x": pass_speed,
            "b1_speedup": b1_sp,
            "overall_primary_pass": passed,
        }

    block_choice_pass = False
    for name, comp in comparisons.items():
        if arms[name]["args"]["arm"] == "callable_tail":
            vs_th = comp.get("vs_tail_halt")
            maj = comp.get("controls_degradation", {}).get("majority_path")
            shb = comp.get("controls_degradation", {}).get("shuffled_blocks")
            if (
                vs_th and vs_th["ci_hi"] < 0.0 and vs_th["mean_diff"] <= -sesoi
                and maj and maj["ci_lo"] > 0.0
                and shb and shb["ci_lo"] > 0.0
            ):
                block_choice_pass = True

    return {
        "arm_table": arm_rows,
        "comparisons": comparisons,
        "bench_comparisons": bench_comparisons,
        "spec_gate": {
            "sesoi_nats": sesoi,
            "candidates": gate_candidates,
            "primary_verdict": "GO" if any_primary_pass else "NO-GO",
            "block_choice_pass": block_choice_pass,
        },
    }


def render_markdown(report: Dict[str, object]) -> str:
    lines: List[str] = []
    lines.append("# E16b Phase 1 Analysis (`google/gemma-4-E2B`)\n")
    gate = report["spec_gate"]
    lines.append(f"- **Primary SPEC_E16B Gate Verdict:** `{gate['primary_verdict']}` (SESOI = `{gate['sesoi_nats']}` nats/token)")
    lines.append(f"- **Block-Choice Gate (`callable_tail` vs `tail_halt`):** `{'PASS' if gate['block_choice_pass'] else 'FAIL'}`\n")

    lines.append("## 1. Held-out NLL, Active FLOPs, & Real Decode Latency\n")
    lines.append("| Arm | Steps | Held-out NLL | Mean Tail Steps | Active Non-Readout GFLOPs | Train PFLOPs | B=1 ms/tok (Speedup) | B=8 ms/tok (Speedup) | B=8 Batch-Max | Spearman | KV Drift |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in report["arm_table"]:
        b1_s = f"{r['b1_ms']:.1f} ({r['b1_speedup_vs_lora']:.2f}x)" if (r["b1_ms"] and r["b1_speedup_vs_lora"]) else (f"{r['b1_ms']:.1f}" if r["b1_ms"] else "-")
        b8_s = f"{r['b8_ms']:.1f} ({r['b8_speedup_vs_lora']:.2f}x)" if (r["b8_ms"] and r["b8_speedup_vs_lora"]) else (f"{r['b8_ms']:.1f}" if r["b8_ms"] else "-")
        bm8 = f"{r['batch_max_8']:.2f}" if r["batch_max_8"] is not None else "-"
        sp = f"{r['spearman']:+.3f}" if r["spearman"] is not None else "-"
        kv = f"{r['kv_mismatch_max_diff']:.4f}" if r["kv_mismatch_max_diff"] is not None else "-"
        lines.append(
            f"| `{r['arm']}` | {r['steps']} | {r['nll']:.4f} | {r['mean_steps']:.3f} | "
            f"{r['active_non_readout_gflops']:.3f} | {r['train_total_pflops']:.3f} | {b1_s} | {b8_s} | {bm8} | {sp} | {kv} |"
        )

    lines.append("\n## 2. Paired Chunk-Bootstrap Comparisons (95% CI, negative = adaptive better)\n")
    lines.append("| Adaptive Arm | vs Static Pareto (95% CI) | vs DeepSup-Delta (95% CI) | vs Tail-Halt (95% CI) | Shuffled Exits (+=good) | Majority Path (+=good) | Shuffled Blocks (+=good) |")
    lines.append("|---|---|---|---|---|---|---|")

    def fmt_ci(d: Optional[dict]) -> str:
        if not d:
            return "-"
        return f"{d['mean_diff']:+.4f} [{d['ci_lo']:+.4f}, {d['ci_hi']:+.4f}]"

    for name, c in report["comparisons"].items():
        ctrls = c.get("controls_degradation", {})
        lines.append(
            f"| `{name}` | {fmt_ci(c.get('vs_static_pareto'))} | {fmt_ci(c.get('vs_deepsup_delta'))} | "
            f"{fmt_ci(c.get('vs_tail_halt'))} | {fmt_ci(ctrls.get('shuffled_exits'))} | "
            f"{fmt_ci(ctrls.get('majority_path'))} | {fmt_ci(ctrls.get('shuffled_blocks'))} |"
        )

    if report["bench_comparisons"]:
        lines.append("\n## 3. Paired Downstream Benchmarks (Stage C)\n")
        lines.append("| Checkpoint | ARC-C (`acc_norm`) | MMLU (`acc`) | HellaSwag (`acc_norm`) | GSM8K (`acc`, B=1 ms/tok) |")
        lines.append("|---|---:|---:|---:|---:|")
        for tag, b in report["bench_comparisons"].items():
            s = b["summary"]
            sm = s.get("summaries", {})
            mc = sm if sm else s.get("mc", {})
            arc = f"{100*mc['arc_challenge']['acc_norm']:.1f}% ({mc['arc_challenge']['layers_per_answer_token']:.1f}L)" if "arc_challenge" in mc else "-"
            mmlu = f"{100*mc['mmlu']['acc']:.1f}% ({mc['mmlu']['layers_per_answer_token']:.1f}L)" if "mmlu" in mc else "-"
            hs = f"{100*mc['hellaswag']['acc_norm']:.1f}% ({mc['hellaswag']['layers_per_answer_token']:.1f}L)" if "hellaswag" in mc else "-"
            g = sm.get("gsm8k") if sm else s.get("gsm8k")
            if g:
                ms = g.get("b1_decode_ms_per_tok", g.get("ms_per_tok", 0.0))
                lay = g.get("layers_per_gen_token", 0.0)
                gsm = f"{100*g['acc']:.1f}% ({ms:.1f}ms, {lay:.1f}L)"
            else:
                gsm = "-"
            lines.append(f"| `{tag}` | {arc} | {mmlu} | {hs} | {gsm} |")

    return "\n".join(lines) + "\n"


def plot_pareto(results_dir: str, out_fig: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms = load_stage_b_arms(results_dir)
    if not arms:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)
    ax0, ax1 = axes

    qb1_path = os.path.join(results_dir, "bench", "quiet_b1_latency.json")
    qb1 = json.load(open(qb1_path)) if os.path.exists(qb1_path) else {}

    def _b1(name: str, d: dict) -> float:
        if name in qb1 and "b1_pure_decode_ms_per_tok" in qb1[name]:
            return float(qb1[name]["b1_pure_decode_ms_per_tok"])
        m = d.get("decode_latency_merged")
        if isinstance(m, dict) and "B1" in m:
            return float(m["B1"]["ms_per_tok"])
        return float(d["decode_latency"]["B1"]["ms_per_tok"])

    has_kl = any(float(d["args"].get("distill_alpha", 0.0)) > 0.0 for d in arms.values())

    # Static frontier (CE or KL)
    static_names = sorted(
        [n for n, d in arms.items()
         if (d["args"]["arm"] == "uniform_trunc" and "flopmatch" not in n and "_fm" not in n and (float(d["args"].get("distill_alpha", 0.0)) > 0.0) == has_kl)
         or ((not has_kl) and n == "lora_control")],
        key=lambda n: arms[n]["eval"]["primary"]["active_non_readout_flops"],
    )
    if static_names:
        xs = [arms[n]["eval"]["primary"]["active_non_readout_flops"] / 1e9 for n in static_names]
        ys = [arms[n]["eval"]["primary"]["nll"] for n in static_names]
        b1s = [_b1(n, arms[n]) for n in static_names]
        b1_ys = list(ys)
        if has_kl:
            for sd in arms.values():
                bu = sd["eval"].get("base_unmodified")
                if bu is not None and "nll" in bu:
                    ref_fl = max(arms[n]["eval"]["primary"]["active_non_readout_flops"] for n in arms) / 1e9
                    xs.append(ref_fl)
                    ys.append(float(bu["nll"]))
                    if "base" in qb1:
                        b1s.append(float(qb1["base"]["b1_pure_decode_ms_per_tok"]))
                        b1_ys.append(float(bu["nll"]))
                    break
        lbl_st = "Static trunc + base (pure KL)" if has_kl else "Static trunc / LoRA (400st)"
        ax0.plot(xs, ys, "-o", color="#334155", lw=2.0, ms=6.5, label=lbl_st)
        # On controlled quiet-host panel, only plot arms measured under quiet-host sweep if qb1 exists
        if qb1:
            q_pts = [(b1, y) for n, b1, y in zip(static_names + (["base"] if "base" in qb1 else []), b1s, b1_ys) if n in qb1]
            if q_pts:
                ax1.plot([p[0] for p in q_pts], [p[1] for p in q_pts], "-o", color="#334155", lw=2.0, ms=6.5, label=lbl_st)
        else:
            ax1.plot(b1s, b1_ys, "-o", color="#334155", lw=2.0, ms=6.5, label=lbl_st)

    for fm_name in ("lora_control_flopmatch", "uniform_trunc_3_kl_fm"):
        if fm_name in arms:
            pr = arms[fm_name]["eval"]["primary"]
            ax0.scatter([pr["active_non_readout_flops"] / 1e9], [pr["nll"]], marker="s", s=65, color="#0f172a", zorder=5, label=f"{fm_name} (FLOP-matched)")
            if (not qb1) or (fm_name in qb1):
                ax1.scatter([_b1(fm_name, arms[fm_name])], [pr["nll"]], marker="s", s=65, color="#0f172a", zorder=5, label=f"{fm_name} (FLOP-matched)")

    ds_name = "deepsup_delta_kl" if ("deepsup_delta_kl" in arms and has_kl) else ("deepsup_delta" if "deepsup_delta" in arms else None)
    if ds_name:
        dc = arms[ds_name]["eval"].get("eval_delta_curve", {})
        pts = sorted(dc.values(), key=lambda e: e["active_non_readout_flops"])
        if pts:
            ax0.plot([e["active_non_readout_flops"] / 1e9 for e in pts], [e["nll"] for e in pts], "--^", color="#d97706", lw=1.6, ms=5.5, label="DeepSup + hidden-delta")
        ec = arms[ds_name]["eval"].get("eval_entropy_curve", {})
        epts = sorted(ec.values(), key=lambda e: e["active_non_readout_flops"])
        if epts:
            ax0.plot([e["active_non_readout_flops"] / 1e9 for e in epts], [e["nll"] for e in epts], ":v", color="#7c3aed", lw=1.6, ms=5.0, label="DeepSup + logit-entropy (ignores V-head cost)")
        pr = arms[ds_name]["eval"]["primary"]
        if (not qb1) or (ds_name in qb1):
            ax1.scatter([_b1(ds_name, arms[ds_name])], [pr["nll"]], marker="^", s=65, color="#d97706", zorder=5, label="DeepSup + hidden-delta")

    th_names = sorted(
        [n for n, d in arms.items() if d["args"]["arm"] == "tail_halt" and (float(d["args"].get("distill_alpha", 0.0)) > 0.0) == has_kl],
        key=lambda n: arms[n]["eval"]["primary"]["active_non_readout_flops"],
    )
    if th_names:
        xs = [arms[n]["eval"]["primary"]["active_non_readout_flops"] / 1e9 for n in th_names]
        ys = [arms[n]["eval"]["primary"]["nll"] for n in th_names]
        b1s = [_b1(n, arms[n]) for n in th_names]
        lbl_th = "tail_halt (self-distilled KL)" if has_kl else "tail_halt (learned halting)"
        ax0.plot(xs, ys, "-D", color="#2563eb", lw=2.2, ms=7, label=lbl_th)
        ax1.plot(b1s, ys, "-D", color="#2563eb", lw=2.2, ms=7, label=lbl_th)

    ct_names = sorted([n for n, d in arms.items() if d["args"]["arm"] == "callable_tail"], key=lambda n: arms[n]["eval"]["primary"]["active_non_readout_flops"])
    if ct_names:
        xs = [arms[n]["eval"]["primary"]["active_non_readout_flops"] / 1e9 for n in ct_names]
        ys = [arms[n]["eval"]["primary"]["nll"] for n in ct_names]
        b1s = [arms[n]["decode_latency"]["B1"]["ms_per_tok"] for n in ct_names]
        ax0.scatter(xs, ys, marker="*", s=160, color="#dc2626", zorder=6, label="callable_tail (block router)")
        ax1.scatter(b1s, ys, marker="*", s=160, color="#dc2626", zorder=6, label="callable_tail (block router)")

    ax0.set_xlabel("Active Non-Readout Compute (GFLOPs / token)")
    ax0.set_ylabel("Held-out NLL (nats / token, lower is better)")
    ax0.set_title("Compute–Quality Pareto (Gemma-4 E2B)")
    ax0.grid(alpha=0.25)
    ax0.legend(fontsize=8.5, frameon=True)

    ax1.set_xlabel("Real B=1 Decode Wall-Clock Latency (ms / token)")
    ax1.set_ylabel("Held-out NLL (nats / token, lower is better)")
    ax1.set_title("Wall-Clock Latency–Quality Pareto (B=1)")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.5, frameon=True)

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_fig)), exist_ok=True)
    fig.savefig(out_fig)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default="results/e16b_e2b")
    p.add_argument("--out_json", default=None)
    p.add_argument("--out_md", default=None)
    p.add_argument("--out_fig", default=None)
    p.add_argument("--n_boot", type=int, default=10000)
    args = p.parse_args()

    report = analyze_e16b(args.results_dir, n_boot=args.n_boot)
    md = render_markdown(report)
    print(md)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(report, f, indent=2)
    if args.out_md:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
        with open(args.out_md, "w") as f:
            f.write(md)
    if args.out_fig:
        plot_pareto(args.results_dir, args.out_fig)


if __name__ == "__main__":
    main()
