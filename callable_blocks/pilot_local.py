"""EXPLORATORY LOCAL CPU PILOT for E16 Callable Block Library + Attention-Signal Routing.

Fair local benchmark on a non-memorizable multi-regime in-context task over vocab 24 (data tokens 0..15):
  - Shallow ops (~66.7% of scored tokens, 2 ans tokens each):
      OP_COPY: [OP_COPY, a, b, SEP] -> [a, b]
      OP_REV:  [OP_REV,  a, b, SEP] -> [b, a]
      OP_ROT1: [OP_ROT1, a, b, SEP] -> [(a+1)%16, (b+1)%16]
  - Multi-hop pointer chase (~33.3% of scored tokens, 1 ans token each):
      OP_PTR:  [OP_PTR, k, p0..p5, s, SEP] -> [p^k(s)] for k in {1, 2, 3, 4}

Fairness protocol:
  1. Per-arm LR tuning on a separate tuning seed (seed=100) and separate tuning eval split (seed=8888),
     matching total training forward FLOPs across all arms (with attention-materialization overhead charged).
  2. Main evaluation on fresh seeds (default [0, 1, 2]) and fresh held-out eval split (seed=9999),
     matching total training forward FLOPs across all arms by computing exact step counts per arm.
  3. Full diagnostics per arm and per regime: NLL, accuracy, mean steps, uncharged vs attention-charged
     active eval FLOPs/token, hard_halt=False vs True, majority_path, shuffled_blocks, attention/norm
     signal ablation, transition breakdown (forward_adjacent / skip / repeat / jump_back), and
     synchronous batch_max_steps.

NOTE: Exploratory synthetic local pilot — NOT a natural-language pretraining claim.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from callable_blocks.model import (  # noqa: E402
    AdaptiveDepthLM,
    ModelConfig,
    count_params,
    estimate_active_flops_per_token,
    exact_stop_loss,
    matched_loop_mlp_dim,
    route_telemetry,
)

MOD = 16
OP_COPY, OP_REV, OP_ROT1, OP_PTR, SEP, EOS = 16, 17, 18, 19, 20, 21
PTR_TABLE_SIZE = 6
REGIME_NAMES = ["copy", "rev", "rot1", "ptr_k1", "ptr_k2", "ptr_k3", "ptr_k4"]

# 4-phase schedule fractions: soft -> topk -> top1 fixed-depth -> finishing-stage halting (last 30%)
PHASE_FRACS = (0.15, 0.30, 0.70)


def make_balanced_batch(
    batch_size: int, seq_len: int, rng: torch.Generator, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build non-memorizable (inputs, targets, regime_ids) with ~67% shallow ops and ~33% multi-hop OP_PTR.
    regime_ids is -1 for unscored tokens and 0..6 matching REGIME_NAMES for scored tokens."""
    xs = torch.full((batch_size, seq_len), EOS, dtype=torch.long)
    ys = torch.full((batch_size, seq_len), -100, dtype=torch.long)
    regs = torch.full((batch_size, seq_len), -1, dtype=torch.long)

    for b in range(batch_size):
        tokens: List[int] = []
        ans_reg: List[int] = []
        while len(tokens) < seq_len + 1:
            # 1/6 each for COPY, REV, ROT1 (2 scored toks each); 3/6 for OP_PTR (1 scored tok)
            draw = int(torch.randint(0, 6, (1,), generator=rng).item())
            if draw == 0:
                vals = torch.randint(0, MOD, (2,), generator=rng).tolist()
                ep = [OP_COPY, *vals, SEP, *vals, EOS]
                rg = [-1, -1, -1, -1, 0, 0, -1]
            elif draw == 1:
                vals = torch.randint(0, MOD, (2,), generator=rng).tolist()
                ep = [OP_REV, *vals, SEP, vals[1], vals[0], EOS]
                rg = [-1, -1, -1, -1, 1, 1, -1]
            elif draw == 2:
                vals = torch.randint(0, MOD, (2,), generator=rng).tolist()
                ans = [(v + 1) % MOD for v in vals]
                ep = [OP_ROT1, *vals, SEP, *ans, EOS]
                rg = [-1, -1, -1, -1, 2, 2, -1]
            else:
                k = int(torch.randint(1, 5, (1,), generator=rng).item())
                table = torch.randint(0, PTR_TABLE_SIZE, (PTR_TABLE_SIZE,), generator=rng).tolist()
                s = int(torch.randint(0, PTR_TABLE_SIZE, (1,), generator=rng).item())
                cur = s
                for _ in range(k):
                    cur = table[cur]
                ep = [OP_PTR, k, *table, s, SEP, cur, EOS]
                rg = [-1] * (2 + PTR_TABLE_SIZE + 2) + [2 + k, -1]
            tokens.extend(ep)
            ans_reg.extend(rg)
        tok_seq = tokens[:seq_len + 1]
        reg_seq = ans_reg[:seq_len + 1]
        xs[b] = torch.tensor(tok_seq[:-1], dtype=torch.long)
        for t in range(seq_len):
            if reg_seq[t + 1] >= 0:
                ys[b, t] = tok_seq[t + 1]
                regs[b, t] = reg_seq[t + 1]
    return xs.to(device), ys.to(device), regs.to(device)


def phase_for_step(step: int, n_steps: int, arch: str) -> Tuple[str, bool, float]:
    p1 = int(PHASE_FRACS[0] * n_steps)
    p2 = int(PHASE_FRACS[1] * n_steps)
    p3 = int(PHASE_FRACS[2] * n_steps)
    if step < p1:
        return "soft", False, 0.05
    if step < p2:
        return "topk", False, 0.02
    if step < p3:
        return "top1", False, 0.01
    return "top1", (arch in ("loop_halt", "callable_blocks")), 0.005


def planned_total_train_flops_per_tok(
    cfg: ModelConfig, seq_len: int, n_steps: int, charge_attn_overhead: bool = True
) -> float:
    total = 0.0
    for step in range(n_steps):
        rmode, _, _ = phase_for_step(step, n_steps, cfg.arch)
        total += estimate_active_flops_per_token(
            cfg, seq_len, float(cfg.max_steps),
            route_mode=rmode, top_k=2, hard_halt=False,
            charge_attn_overhead=charge_attn_overhead,
        )
    return total


def steps_for_flop_budget(
    cfg: ModelConfig, seq_len: int, target_total_flops_per_tok: float, charge_attn_overhead: bool = True
) -> int:
    """Find n_steps whose planned total training forward FLOPs/tok is closest to target_total_flops_per_tok."""
    avg_per_step = planned_total_train_flops_per_tok(cfg, seq_len, 200, charge_attn_overhead) / 200.0
    est = max(20, int(round(target_total_flops_per_tok / avg_per_step)))
    best_n, best_err = est, float("inf")
    for cand in range(max(20, est - 5), est + 6):
        err = abs(planned_total_train_flops_per_tok(cfg, seq_len, cand, charge_attn_overhead) - target_total_flops_per_tok)
        if err < best_err:
            best_n, best_err = cand, err
    return best_n


def lr_at(step: int, total: int, base_lr: float) -> float:
    warmup = max(10, int(0.05 * total))
    if step < warmup:
        return base_lr * (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))


@torch.no_grad()
def evaluate_arm(
    model: AdaptiveDepthLM,
    eval_x: torch.Tensor,
    eval_y: torch.Tensor,
    eval_regs: torch.Tensor,
    halt_q: float = 0.5,
    full_controls: bool = True,
) -> Dict[str, object]:
    model.eval()
    mask = eval_y != -100
    out = model(eval_x, route_mode="top1", hard_halt=False, halt_q=halt_q, eval_mode="normal")
    logits = out["logits"]
    ce = torch.nn.functional.cross_entropy(logits[mask], eval_y[mask]).item()
    preds = logits.argmax(dim=-1)
    acc = (preds[mask] == eval_y[mask]).float().mean().item()
    tel_scored = route_telemetry(out, mask=mask)
    tel_all = route_telemetry(out, mask=None)

    # Per-regime breakdown (accuracy, NLL, mean steps)
    per_regime: Dict[str, Dict[str, float]] = {}
    exit_steps_1based = (out["exit_steps"] + 1).float()
    for r_idx, r_name in enumerate(REGIME_NAMES):
        rmask = eval_regs == r_idx
        n_r = int(rmask.sum().item())
        if n_r > 0:
            per_regime[r_name] = {
                "n": n_r,
                "nll": torch.nn.functional.cross_entropy(logits[rmask], eval_y[rmask]).item(),
                "acc": (preds[rmask] == eval_y[rmask]).float().mean().item(),
                "mean_steps": exit_steps_1based[rmask].mean().item(),
            }
    shallow_mask = (eval_regs >= 0) & (eval_regs <= 2)
    ptr_mask = eval_regs >= 3
    per_regime["shallow_all"] = {
        "n": int(shallow_mask.sum().item()),
        "nll": torch.nn.functional.cross_entropy(logits[shallow_mask], eval_y[shallow_mask]).item(),
        "acc": (preds[shallow_mask] == eval_y[shallow_mask]).float().mean().item(),
        "mean_steps": exit_steps_1based[shallow_mask].mean().item(),
    }
    per_regime["ptr_all"] = {
        "n": int(ptr_mask.sum().item()),
        "nll": torch.nn.functional.cross_entropy(logits[ptr_mask], eval_y[ptr_mask]).item(),
        "acc": (preds[ptr_mask] == eval_y[ptr_mask]).float().mean().item(),
        "mean_steps": exit_steps_1based[ptr_mask].mean().item(),
    }

    res: Dict[str, object] = {
        "params": count_params(model),
        "nll": ce,
        "acc": acc,
        "scored_mean_steps": tel_scored["mean_steps"],
        "all_tok_mean_steps": tel_all["mean_steps"],
        "depth_gap_ptr_minus_shallow": per_regime["ptr_all"]["mean_steps"] - per_regime["shallow_all"]["mean_steps"],
        "active_flops_uncharged": estimate_active_flops_per_token(
            model.cfg, eval_x.shape[1], tel_scored["mean_steps"],
            route_mode="top1", hard_halt=False, charge_attn_overhead=False,
        ),
        "active_flops_charged": estimate_active_flops_per_token(
            model.cfg, eval_x.shape[1], tel_scored["mean_steps"],
            route_mode="top1", hard_halt=False, charge_attn_overhead=True,
        ),
        "per_regime": per_regime,
        "exit_shares_scored": tel_scored["exit_shares"],
        "batch_max_steps_scored": tel_scored["batch_max_steps"],
    }

    if not full_controls:
        return res

    if model.cfg.arch in ("loop_halt", "callable_blocks"):
        out_hh = model(eval_x, route_mode="top1", hard_halt=True, halt_q=halt_q, eval_mode="normal")
        tel_hh = route_telemetry(out_hh, mask=mask)
        res["hard_halt"] = {
            "nll": torch.nn.functional.cross_entropy(out_hh["logits"][mask], eval_y[mask]).item(),
            "acc": (out_hh["logits"][mask].argmax(-1) == eval_y[mask]).float().mean().item(),
            "scored_mean_steps": tel_hh["mean_steps"],
            "active_flops_charged": estimate_active_flops_per_token(
                model.cfg, eval_x.shape[1], tel_hh["mean_steps"],
                route_mode="top1", hard_halt=True, charge_attn_overhead=True,
            ),
        }

    if model.cfg.signal_dim > 0:
        res["signal_weight_norms"] = {
            "router_sig_proj": float(model.router_sig_proj.weight.norm().item()) if hasattr(model, "router_sig_proj") else 0.0,
            "halt_sig_proj": float(model.halt_sig_proj.weight.norm().item()) if hasattr(model, "halt_sig_proj") else 0.0,
        }
        # Zero-ablation control: zero out signal projections at eval to test whether model relies on signal
        saved_r = model.router_sig_proj.weight.detach().clone() if hasattr(model, "router_sig_proj") else None
        saved_h = model.halt_sig_proj.weight.detach().clone() if hasattr(model, "halt_sig_proj") else None
        if saved_r is not None:
            model.router_sig_proj.weight.zero_()
        if saved_h is not None:
            model.halt_sig_proj.weight.zero_()
        out_nosig = model(eval_x, route_mode="top1", hard_halt=False, halt_q=halt_q, eval_mode="normal")
        tel_nosig = route_telemetry(out_nosig, mask=mask)
        res["signal_ablation"] = {
            "nll": torch.nn.functional.cross_entropy(out_nosig["logits"][mask], eval_y[mask]).item(),
            "acc": (out_nosig["logits"][mask].argmax(-1) == eval_y[mask]).float().mean().item(),
            "scored_mean_steps": tel_nosig["mean_steps"],
            "delta_nll": torch.nn.functional.cross_entropy(out_nosig["logits"][mask], eval_y[mask]).item() - ce,
        }
        if saved_r is not None:
            model.router_sig_proj.weight.copy_(saved_r)
        if saved_h is not None:
            model.halt_sig_proj.weight.copy_(saved_h)

    if model.cfg.arch == "callable_blocks":
        res["transitions_scored"] = tel_scored["transitions"]
        res["majority_path_scored"] = tel_scored["majority_path"]
        res["agreement_with_majority_scored"] = tel_scored["agreement_with_majority"]
        controls = {}
        for hh_label, hh_flag, ref_out, ref_tel in (
            ("soft_kv", False, out, tel_scored),
            ("hard_halt", True, out_hh, tel_hh),
        ):
            out_maj = model(
                eval_x, route_mode="top1", hard_halt=hh_flag, halt_q=halt_q, eval_mode="majority_path",
                majority_path=ref_tel["majority_path"], fixed_exit_steps=ref_out["exit_steps"],
            )
            out_shuf = model(
                eval_x, route_mode="top1", hard_halt=hh_flag, halt_q=halt_q, eval_mode="shuffled_blocks",
                fixed_exit_steps=ref_out["exit_steps"], shuffle_seed=123,
            )
            controls[hh_label] = {
                "majority_path_nll": torch.nn.functional.cross_entropy(out_maj["logits"][mask], eval_y[mask]).item(),
                "majority_path_acc": (out_maj["logits"][mask].argmax(-1) == eval_y[mask]).float().mean().item(),
                "shuffled_blocks_nll": torch.nn.functional.cross_entropy(out_shuf["logits"][mask], eval_y[mask]).item(),
                "shuffled_blocks_acc": (out_shuf["logits"][mask].argmax(-1) == eval_y[mask]).float().mean().item(),
            }
        res["controls"] = controls
    return res


def run_single_job(job: Dict[str, object]) -> Dict[str, object]:
    """Worker entrypoint (runs with torch.set_num_threads(1) for high throughput on small tensors)."""
    torch.set_num_threads(1)
    arm_name: str = job["arm_name"]  # type: ignore
    cfg = ModelConfig(**job["cfg_dict"])  # type: ignore
    n_steps: int = job["n_steps"]  # type: ignore
    batch_size: int = job["batch_size"]  # type: ignore
    seq_len: int = job["seq_len"]  # type: ignore
    lr: float = job["lr"]  # type: ignore
    seed: int = job["seed"]  # type: ignore
    eval_seed: int = job["eval_seed"]  # type: ignore
    eval_seqs: int = job["eval_seqs"]  # type: ignore
    full_controls: bool = job["full_controls"]  # type: ignore
    step_penalty: float = job["step_penalty"]  # type: ignore
    target_mean_steps: float = job["target_mean_steps"]  # type: ignore

    device = torch.device("cpu")
    torch.manual_seed(seed)
    model = AdaptiveDepthLM(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    tr_rng = torch.Generator().manual_seed(10_000 + seed)
    ev_rng = torch.Generator().manual_seed(eval_seed)
    eval_x, eval_y, eval_regs = make_balanced_batch(eval_seqs, seq_len, ev_rng, device)

    t0 = time.time()
    train_flops_sum = 0.0
    for step in range(n_steps):
        bx, by, _ = make_balanced_batch(batch_size, seq_len, tr_rng, device)
        model.train()
        cur_lr = lr_at(step, n_steps, lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        rmode, halt_stage, lb_w = phase_for_step(step, n_steps, cfg.arch)
        deep_sup = (not halt_stage) and (cfg.arch in ("loop_halt", "callable_blocks"))
        out = model(bx, route_mode=rmode, top_k=2, hard_halt=False)
        losses = exact_stop_loss(
            out, by, halt_stage=halt_stage, deep_supervision=deep_sup,
            step_penalty=step_penalty, kl_weight=0.01, lb_weight=lb_w,
            target_mean_steps=target_mean_steps,
        )
        opt.zero_grad(set_to_none=True)
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        train_flops_sum += estimate_active_flops_per_token(
            cfg, seq_len, float(cfg.max_steps),
            route_mode=rmode, top_k=2, hard_halt=False, charge_attn_overhead=True,
        )

    ev = evaluate_arm(model, eval_x, eval_y, eval_regs, full_controls=full_controls)
    ev["arm_name"] = arm_name
    ev["lr"] = lr
    ev["seed"] = seed
    ev["n_steps"] = n_steps
    ev["total_train_fwd_flops_per_tok"] = train_flops_sum
    ev["train_seconds"] = round(time.time() - t0, 2)
    return ev


def summarize_seeds(runs: List[Dict[str, object]]) -> Dict[str, object]:
    def ms(vals: List[float]) -> Dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1) if len(arr) > 1 else 0.0)}

    summary: Dict[str, object] = {
        "n_seeds": len(runs),
        "params": runs[0]["params"],
        "lr": runs[0]["lr"],
        "n_steps": runs[0]["n_steps"],
        "total_train_fwd_flops_per_tok": runs[0]["total_train_fwd_flops_per_tok"],
        "nll": ms([float(r["nll"]) for r in runs]),
        "acc": ms([float(r["acc"]) for r in runs]),
        "scored_mean_steps": ms([float(r["scored_mean_steps"]) for r in runs]),
        "depth_gap_ptr_minus_shallow": ms([float(r["depth_gap_ptr_minus_shallow"]) for r in runs]),
        "active_flops_uncharged": ms([float(r["active_flops_uncharged"]) for r in runs]),
        "active_flops_charged": ms([float(r["active_flops_charged"]) for r in runs]),
    }

    reg_summary = {}
    for k in REGIME_NAMES + ["shallow_all", "ptr_all"]:
        if all(k in r["per_regime"] for r in runs):  # type: ignore
            reg_summary[k] = {
                "acc": ms([float(r["per_regime"][k]["acc"]) for r in runs]),  # type: ignore
                "nll": ms([float(r["per_regime"][k]["nll"]) for r in runs]),  # type: ignore
                "mean_steps": ms([float(r["per_regime"][k]["mean_steps"]) for r in runs]),  # type: ignore
            }
    summary["per_regime"] = reg_summary

    if "hard_halt" in runs[0]:
        summary["hard_halt"] = {
            "nll": ms([float(r["hard_halt"]["nll"]) for r in runs]),  # type: ignore
            "acc": ms([float(r["hard_halt"]["acc"]) for r in runs]),  # type: ignore
            "scored_mean_steps": ms([float(r["hard_halt"]["scored_mean_steps"]) for r in runs]),  # type: ignore
            "active_flops_charged": ms([float(r["hard_halt"]["active_flops_charged"]) for r in runs]),  # type: ignore
        }
    if "signal_ablation" in runs[0]:
        summary["signal_ablation"] = {
            "nll": ms([float(r["signal_ablation"]["nll"]) for r in runs]),  # type: ignore
            "delta_nll": ms([float(r["signal_ablation"]["delta_nll"]) for r in runs]),  # type: ignore
            "acc": ms([float(r["signal_ablation"]["acc"]) for r in runs]),  # type: ignore
        }
        summary["signal_weight_norms"] = {
            "router_sig_proj": ms([float(r["signal_weight_norms"]["router_sig_proj"]) for r in runs]),  # type: ignore
            "halt_sig_proj": ms([float(r["signal_weight_norms"]["halt_sig_proj"]) for r in runs]),  # type: ignore
        }
    if "controls" in runs[0]:
        summary["controls"] = {}
        for hh_label in ("soft_kv", "hard_halt"):
            summary["controls"][hh_label] = {  # type: ignore
                "majority_path_nll": ms([float(r["controls"][hh_label]["majority_path_nll"]) for r in runs]),  # type: ignore
                "majority_path_acc": ms([float(r["controls"][hh_label]["majority_path_acc"]) for r in runs]),  # type: ignore
                "shuffled_blocks_nll": ms([float(r["controls"][hh_label]["shuffled_blocks_nll"]) for r in runs]),  # type: ignore
                "shuffled_blocks_acc": ms([float(r["controls"][hh_label]["shuffled_blocks_acc"]) for r in runs]),  # type: ignore
            }
        summary["transitions_scored"] = {
            tkey: ms([float(r["transitions_scored"][tkey]) for r in runs])  # type: ignore
            for tkey in ("forward_adjacent", "skip", "repeat", "jump_back")
        }
        summary["agreement_with_majority_scored"] = ms([float(r["agreement_with_majority_scored"]) for r in runs])
    return summary


def build_arms(base: Dict[str, object], arm_filter: Optional[List[str]] = None) -> Tuple[Dict[str, ModelConfig], int]:
    cb_hidden = ModelConfig(arch="callable_blocks", route_signal="hidden", **base)  # type: ignore
    matched_mlp = matched_loop_mlp_dim(cb_hidden)
    all_arms = {
        "dense": ModelConfig(arch="dense", route_signal="hidden", **base),  # type: ignore
        "uniform_loop": ModelConfig(arch="uniform_loop", route_signal="hidden", **base),  # type: ignore
        "loop_halt_samewidth": ModelConfig(arch="loop_halt", route_signal="hidden", **base),  # type: ignore
        "loop_halt_sameparam": ModelConfig(arch="loop_halt", route_signal="hidden", block_mlp_dim=matched_mlp, **base),  # type: ignore
        "callable_blocks_hidden": cb_hidden,
        "callable_blocks_attn": ModelConfig(arch="callable_blocks", route_signal="attn", **base),  # type: ignore
        "callable_blocks_norm_twin": ModelConfig(arch="callable_blocks", route_signal="norm_twin", **base),  # type: ignore
    }
    if arm_filter:
        all_arms = {k: all_arms[k] for k in arm_filter}
    return all_arms, matched_mlp


def git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--d_model", type=int, default=48)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--mlp_dim", type=int, default=96)
    p.add_argument("--n_blocks", type=int, default=4)
    p.add_argument("--max_steps", type=int, default=6)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--seq_len", type=int, default=40)
    p.add_argument("--tune_cb_steps", type=int, default=220)
    p.add_argument("--main_cb_steps", type=int, default=400)
    p.add_argument("--step_penalty", type=float, default=0.005)
    p.add_argument("--target_mean_steps", type=float, default=3.5)
    p.add_argument("--lrs", type=str, default="5e-4,1e-3,2e-3,4e-3")
    p.add_argument("--seeds", type=str, default="0,1,2")
    p.add_argument("--arms", type=str, default="")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--out", type=str, default="callable_blocks/pilot_local_d48_v2.json")
    a = p.parse_args()

    lr_grid = [float(x) for x in a.lrs.split(",") if x.strip()]
    seeds = [int(x) for x in a.seeds.split(",") if x.strip()]
    arm_filter = [x.strip() for x in a.arms.split(",") if x.strip()] or None

    base = dict(
        vocab_size=24, d_model=a.d_model, n_heads=a.n_heads, mlp_dim=a.mlp_dim,
        n_blocks=a.n_blocks, max_steps=a.max_steps, max_seq_len=a.seq_len,
    )
    arms, matched_mlp = build_arms(base, arm_filter)
    ref_cb = ModelConfig(arch="callable_blocks", route_signal="hidden", **base)

    tune_target_flops = planned_total_train_flops_per_tok(ref_cb, a.seq_len, a.tune_cb_steps, True)
    main_target_flops = planned_total_train_flops_per_tok(ref_cb, a.seq_len, a.main_cb_steps, True)

    t_start = time.time()
    print(f"=== E16 Local Pilot (d={a.d_model}, mlp={a.mlp_dim}, matched_loop_mlp={matched_mlp}, "
          f"workers={a.workers}) ===", flush=True)

    # --- Phase 1: Separate-seed LR tuning (seed=100, eval_seed=8888) ---
    print(f"\n[Phase 1] Per-arm LR tuning on seed=100 (target_flops/tok={tune_target_flops:,.0f}, grid={lr_grid})", flush=True)
    tune_jobs = []
    for name, cfg in arms.items():
        n_st = steps_for_flop_budget(cfg, a.seq_len, tune_target_flops, True)
        for lr in lr_grid:
            tune_jobs.append({
                "arm_name": name, "cfg_dict": cfg.__dict__, "n_steps": n_st,
                "batch_size": a.batch, "seq_len": a.seq_len, "lr": lr, "seed": 100,
                "eval_seed": 8888, "eval_seqs": 96, "full_controls": False,
                "step_penalty": a.step_penalty, "target_mean_steps": a.target_mean_steps,
            })

    tune_results: Dict[str, List[Dict[str, object]]] = {name: [] for name in arms}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(run_single_job, j) for j in tune_jobs]
        for fut in as_completed(futs):
            r = fut.result()
            tune_results[r["arm_name"]].append(r)  # type: ignore
            print(f"  tune {r['arm_name']:25s} lr={r['lr']:.0e} steps={r['n_steps']:3d} "
                  f"nll={r['nll']:.4f} acc={r['acc']:.3f} ({r['train_seconds']:.1f}s)", flush=True)

    best_lrs: Dict[str, float] = {}
    lr_on_edge: Dict[str, str] = {}
    print("\nSelected LRs (by lowest tuning NLL on seed=100 / eval=8888):", flush=True)
    for name in arms:
        rows = sorted(tune_results[name], key=lambda r: float(r["lr"]))
        best = min(rows, key=lambda r: float(r["nll"]))
        best_lr = float(best["lr"])
        best_lrs[name] = best_lr
        edge = "low_edge" if best_lr == min(lr_grid) else ("high_edge" if best_lr == max(lr_grid) else "interior")
        lr_on_edge[name] = edge
        print(f"  {name:25s} -> lr={best_lr:.0e} ({edge:9s})  tune_nll={best['nll']:.4f}", flush=True)

    # --- Phase 2: Main FLOP-matched multi-seed evaluation (fresh eval_seed=9999, 192 seqs) ---
    print(f"\n[Phase 2] Matched-FLOP main runs on fresh seeds={seeds} (target_flops/tok={main_target_flops:,.0f})", flush=True)
    main_jobs = []
    for name, cfg in arms.items():
        n_st = steps_for_flop_budget(cfg, a.seq_len, main_target_flops, True)
        for sd in seeds:
            main_jobs.append({
                "arm_name": name, "cfg_dict": cfg.__dict__, "n_steps": n_st,
                "batch_size": a.batch, "seq_len": a.seq_len, "lr": best_lrs[name], "seed": sd,
                "eval_seed": 9999, "eval_seqs": 192, "full_controls": True,
                "step_penalty": a.step_penalty, "target_mean_steps": a.target_mean_steps,
            })

    main_runs: Dict[str, List[Dict[str, object]]] = {name: [] for name in arms}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(run_single_job, j) for j in main_jobs]
        for fut in as_completed(futs):
            r = fut.result()
            main_runs[r["arm_name"]].append(r)  # type: ignore
            pr = r["per_regime"]  # type: ignore
            print(
                f"  main {r['arm_name']:25s} s={r['seed']} st={r['n_steps']:3d} "
                f"nll={r['nll']:.4f} acc={r['acc']:.3f} "
                f"(sh={pr['shallow_all']['acc']:.3f}@{pr['shallow_all']['mean_steps']:.2f} "
                f"ptr={pr['ptr_all']['acc']:.3f}@{pr['ptr_all']['mean_steps']:.2f}) "
                f"({r['train_seconds']:.1f}s)",
                flush=True,
            )

    summary = {}
    for name in arms:
        runs_sorted = sorted(main_runs[name], key=lambda r: int(r["seed"]))
        main_runs[name] = runs_sorted
        summary[name] = summarize_seeds(runs_sorted)
        summary[name]["lr_grid_position"] = lr_on_edge[name]

    payload = {
        "label": "EXPLORATORY SYNTHETIC LOCAL CPU PILOT — NOT A NATURAL-LANGUAGE PRETRAINING BENCHMARK",
        "git_head": git_head(),
        "device": "cpu",
        "dtype": "float32",
        "args": vars(a),
        "matched_loop_block_mlp_dim": matched_mlp,
        "phase_fracs": PHASE_FRACS,
        "tune_target_flops_per_tok": tune_target_flops,
        "main_target_flops_per_tok": main_target_flops,
        "selected_lrs": best_lrs,
        "lr_grid_position": lr_on_edge,
        "tuning_runs": tune_results,
        "summary": summary,
        "per_seed_runs": main_runs,
        "wall_seconds": round(time.time() - t_start, 2),
    }

    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, a.out)

    print("\n=== SUMMARY (mean +/- std across fresh seeds) ===", flush=True)
    for name in arms:
        s = summary[name]
        pr = s["per_regime"]  # type: ignore
        print(
            f"{name:25s} | params={s['params']:6d} | lr={s['lr']:.0e}({s['lr_grid_position']:8s}) | "
            f"st={s['n_steps']:3d} | NLL={s['nll']['mean']:.4f}+/-{s['nll']['std']:.4f} | "
            f"acc={s['acc']['mean']:.3f} (sh={pr['shallow_all']['acc']['mean']:.3f}@{pr['shallow_all']['mean_steps']['mean']:.2f}, "
            f"ptr={pr['ptr_all']['acc']['mean']:.3f}@{pr['ptr_all']['mean_steps']['mean']:.2f}) | "
            f"FLOPs(chg)={s['active_flops_charged']['mean']/1e3:.1f}k",
            flush=True,
        )
    print(f"\nWrote {a.out} in {payload['wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
