"""Follow-up diagnostics for the E16 d=48 local pilot (callable_blocks/pilot_local_d48_v2.json):
  1. cb_hidden_eq557:            callable_blocks_hidden at equal 557 optimizer steps (1.39x train FLOPs)
                                 to isolate Stage-1 FLOP-matching step tax vs architectural gap.
  2. cb_attn_detached_380:       callable_blocks_attn with stop-grad (detached) attention telemetry
                                 to test whether backprop through softmax attention stats hurt W_Q/W_K.
  3. loop_halt_attn_detached_530: loop_halt (1 shared block) + detached attention stats for halting
                                 (FLOP-matched to d=48 v2 budget, 530 steps) to isolate halting-only effect.
"""
from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import callable_blocks.model as cbm  # noqa: E402
from callable_blocks.model import AdaptiveDepthLM, ModelConfig, exact_stop_loss  # noqa: E402
from callable_blocks.pilot_local import evaluate_arm, lr_at, make_balanced_batch, phase_for_step  # noqa: E402


def run_diag(spec):
    torch.set_num_threads(1)
    name, arch, sig, detach_sig, n_steps, lr, seed = spec
    orig = cbm.attn_probs_to_stats
    if detach_sig:
        cbm.attn_probs_to_stats = lambda p, prev_p, dtype: orig(p, prev_p, dtype).detach()
    try:
        cfg = ModelConfig(
            arch=arch, route_signal=sig, vocab_size=24, d_model=48, n_heads=4,
            mlp_dim=96, n_blocks=4, max_steps=6, max_seq_len=40,
        )
        torch.manual_seed(seed)
        m = AdaptiveDepthLM(cfg)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
        tr_rng = torch.Generator().manual_seed(10_000 + seed)
        ev_rng = torch.Generator().manual_seed(9999)
        ex, ey, er = make_balanced_batch(192, 40, ev_rng, torch.device("cpu"))
        t0 = time.time()
        for st in range(n_steps):
            bx, by, _ = make_balanced_batch(24, 40, tr_rng, torch.device("cpu"))
            m.train()
            for pg in opt.param_groups:
                pg["lr"] = lr_at(st, n_steps, lr)
            rm, hs, lb_w = phase_for_step(st, n_steps, cfg.arch)
            out = m(bx, route_mode=rm, top_k=2, hard_halt=False)
            loss = exact_stop_loss(
                out, by, halt_stage=hs,
                deep_supervision=(not hs and cfg.arch in ("loop_halt", "callable_blocks")),
                step_penalty=0.005, kl_weight=0.01, lb_weight=lb_w, target_mean_steps=3.5,
            )["loss"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        ev = evaluate_arm(m, ex, ey, er, full_controls=True)
        ev["diag_name"] = name
        ev["seed"] = seed
        ev["n_steps"] = n_steps
        ev["lr"] = lr
        ev["detach_sig"] = detach_sig
        ev["sec"] = round(time.time() - t0, 1)
        return ev
    finally:
        cbm.attn_probs_to_stats = orig


def main():
    specs = []
    for s in (0, 1, 2):
        specs.append(("cb_hidden_eq557", "callable_blocks", "hidden", False, 557, 4e-3, s))
        specs.append(("cb_attn_detached_380", "callable_blocks", "attn", True, 380, 4e-3, s))
        specs.append(("loop_halt_attn_detached_530", "loop_halt", "attn", True, 530, 2e-3, s))

    res = {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=4) as ex:
        for r in ex.map(run_diag, specs):
            res.setdefault(r["diag_name"], []).append(r)
            pr = r["per_regime"]
            print(
                f"{r['diag_name']:28s} s={r['seed']} nll={r['nll']:.4f} acc={r['acc']:.3f} "
                f"sh={pr['shallow_all']['acc']:.3f}@{pr['shallow_all']['mean_steps']:.2f} "
                f"ptr={pr['ptr_all']['acc']:.3f}@{pr['ptr_all']['mean_steps']:.2f} ({r['sec']}s)",
                flush=True,
            )

    summary = {}
    print("\n--- Diagnostic Means (3 seeds) ---", flush=True)
    for k, rows in res.items():
        nlls = [r["nll"] for r in rows]
        accs = [r["acc"] for r in rows]
        stps = [r["scored_mean_steps"] for r in rows]
        gaps = [r["depth_gap_ptr_minus_shallow"] for r in rows]
        fl_c = [r["active_flops_charged"] for r in rows]
        summary[k] = {
            "nll_mean": float(np.mean(nlls)), "nll_std": float(np.std(nlls, ddof=1)),
            "acc_mean": float(np.mean(accs)), "steps_mean": float(np.mean(stps)),
            "gap_mean": float(np.mean(gaps)), "flops_charged_mean": float(np.mean(fl_c)),
        }
        print(
            f"{k:28s}: NLL={summary[k]['nll_mean']:.4f}+/-{summary[k]['nll_std']:.4f} "
            f"acc={summary[k]['acc_mean']:.3f} steps={summary[k]['steps_mean']:.2f} "
            f"gap={summary[k]['gap_mean']:+.2f} FLOPs(chg)={summary[k]['flops_charged_mean']/1e3:.1f}k",
            flush=True,
        )

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pilot_local_diagnostics.json")
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"summary": summary, "runs": res, "wall_seconds": round(time.time() - t0, 1)}, f, indent=2)
    os.replace(tmp, out_path)
    print(f"Wrote {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
