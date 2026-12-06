"""Zero-GPU Phase 2 diagnostics on cached E15 data (results/e15/cache):
  1. Ouro exit-round distributions and simulated batch-max layer cost (B = 1, 4, 8, 16, 32),
     directly addressing Wu, Heo & Tan (arXiv:2610.32246) and Continuous Depth Batching (arXiv:2608.09444).
  2. Exploratory sensitivity check on E15's `own` arm (whose pre-registered lr_w = 0.27 finished on the
     upper grid edge after two extensions), extending lr_w upward without modifying frozen E15 outputs.

Run:
  HF_HUB_OFFLINE=1 python scripts/e15_diagnostics.py --cache results/e15/cache --out results/e15/diagnostics_phase2.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from e15_fit import (BLOCK, BUDGETS, MINIBATCH, N_LAYERS, PRICES, R, GateBank, auc_on, boot, ce_of, cost_fn,  # noqa: E402
                     curves, feats, gate_pdf, gate_rounds, load, match_budget, ouro_gate_module, readout_costs, stats)
from exit_signals import Gate, decide  # noqa: E402


def batch_max_layers(rr_np, batch_sizes=(1, 4, 8, 16, 32), seed=0):
    """Mean effective layers/token when tokens are grouped into random synchronous batches of size B
    that wait for the deepest token in each batch (Wu et al., arXiv:2610.32246)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(rr_np))
    lay = N_LAYERS * (rr_np[perm] + 1)
    out = {}
    for B in batch_sizes:
        m = (len(lay) // B) * B
        out[str(B)] = float(lay[:m].reshape(-1, B).max(axis=1).mean())
    return out


def exit_shares(rr_np):
    return {f"round_{r + 1}": float((rr_np == r).mean()) for r in range(R)}


def run_exit_diagnostics(De, og):
    T1 = De["ce"].shape[1]
    ne = De["ce"].shape[0]
    ce_e = ce_of(De, 0, ne)
    u_e = torch.rand(ce_e.shape[0], generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        g = Gate(og.in_features, R, ouro_gate=og)
        pdf = gate_pdf(g, De, "hidden_warm")

    by_q = {}
    for q in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
        rr = decide(pdf, q)
        rr_np = rr.numpy()
        nll = float(ce_e.gather(-1, rr[:, None])[:, 0].mean().item())
        by_q[str(q)] = {
            "mean_layers": float(N_LAYERS * (rr_np + 1).mean()),
            "nll": nll,
            "exit_shares": exit_shares(rr_np),
            "batch_max_layers": batch_max_layers(rr_np),
        }

    by_budget = {}
    for B_lay in (50, 60, 70, 80, 90):
        rr = match_budget(gate_rounds(pdf), 0.0, 1.0 + 1e-6, B_lay, u_e)
        rr_np = rr.numpy()
        nll = float(ce_e.gather(-1, rr[:, None])[:, 0].mean().item())
        by_budget[str(B_lay)] = {
            "mean_layers": float(N_LAYERS * (rr_np + 1).mean()),
            "nll": nll,
            "exit_shares": exit_shares(rr_np),
            "batch_max_layers": batch_max_layers(rr_np),
        }

    return {"n_eval_tokens": int(ce_e.shape[0]), "n_eval_chunks": int(ne), "by_threshold": by_q, "by_budget": by_budget}


def run_own_exploratory(Dtr, Dtu, De, gates_pt, model):
    """Exploratory sensitivity check: extend `own`'s LR grid past its pre-registered upper edge (0.27)."""
    torch.manual_seed(0)
    ntr, ntu, ne = Dtr["ce"].shape[0], Dtu["ce"].shape[0], De["ce"].shape[0]
    T1 = De["ce"].shape[1]
    ce_t, ce_e = ce_of(Dtu, 0, ntu), ce_of(De, 0, ne)
    u_t = torch.rand(ce_t.shape[0], generator=torch.Generator().manual_seed(1))
    u_e = torch.rand(ce_e.shape[0], generator=torch.Generator().manual_seed(2))
    f_tu = feats(Dtu, "own", 0, ntu)
    dim = f_tu[0].shape[-1]
    mean, std = stats(Dtr, "own")

    grid_w = [0.09, 0.27, 0.81, 2.43, 7.29]
    grid_b = [0.01, 0.1, 1.0]
    keys = [("own", w, b_, price) for w in grid_w for b_ in grid_b for price in PRICES]
    bank = GateBank(dim, keys, True, mean=mean, std=std)
    for ep in range(12):
        order = np.random.default_rng(ep).permutation(range(0, ntr, BLOCK))
        for c0 in order:
            c1 = min(c0 + BLOCK, ntr)
            f, ce = feats(Dtr, "own", c0, c1), ce_of(Dtr, c0, c1)
            perm = torch.randperm(ce.shape[0])
            for i in range(0, len(perm), MINIBATCH):
                idx = perm[i:i + MINIBATCH]
                bank.step([x[idx] for x in f], ce[idx])
        bank.check(f_tu, ce_t)
        if not bank.active.any():
            break

    with torch.no_grad():
        pdf_t = bank.pdf(f_tu, bank.best_W, bank.best_b)
    best = None
    for g_idx, key in enumerate(keys):
        auc = auc_on(pdf_t[:, g_idx], ce_t, u_t)
        if best is None or auc < best["tuning_auc"]:
            best = dict(tuning_auc=auc, lr_w=key[1], lr_b=key[2], price=key[3], state=bank.gate_state(g_idx))

    g_own = Gate(dim, R, per_round=True)
    g_own.load_state_dict(best["state"])
    sel = torch.load(gates_pt)
    g_hid = Gate(sel["hidden"]["dim"], R, per_round=False)
    g_hid.load_state_dict(sel["hidden"]["state"])
    c_lm, c_att = readout_costs(model)
    with torch.no_grad():
        pdf_own = gate_pdf(g_own, De, "own")
        pdf_hid = gate_pdf(g_hid, De, "hidden")

    m_own = curves(gate_rounds(pdf_own), ce_e, u_e, T1)
    m_hid = curves(gate_rounds(pdf_hid), ce_e, u_e, T1)
    m_own_ch = curves(gate_rounds(pdf_own), ce_e, u_e, T1, layers_of=cost_fn("own", c_lm, c_att))
    m_hid_ch = curves(gate_rounds(pdf_hid), ce_e, u_e, T1, layers_of=cost_fn("hidden", c_lm, c_att))
    d_un = m_own.mean(1) - m_hid.mean(1)
    d_ch = m_own_ch.mean(1) - m_hid_ch.mean(1)
    return {
        "exploratory_note": "Post-freeze sensitivity check extending own lr_w up to 7.29 (12 epochs max).",
        "grid_w": grid_w,
        "grid_b": grid_b,
        "selected": {"lr_w": best["lr_w"], "lr_b": best["lr_b"], "price": best["price"],
                     "tuning_auc": float(best["tuning_auc"]),
                     "on_edge": bool(best["lr_w"] in (min(grid_w), max(grid_w)) or best["lr_b"] in (min(grid_b), max(grid_b)))},
        "eval_own_auc": float(m_own.mean()),
        "eval_hidden_auc": float(m_hid.mean()),
        "own_minus_hidden_uncharged": {"delta": float(d_un.mean()), "ci95": boot(d_un)},
        "own_minus_hidden_charged": {"delta": float(d_ch.mean()), "ci95": boot(d_ch)},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default="results/e15/cache")
    p.add_argument("--gates", default="results/e15/gates.pt")
    p.add_argument("--model", default="ByteDance/Ouro-1.4B")
    p.add_argument("--out", default="results/e15/diagnostics_phase2.json")
    a = p.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() - 2))
    Dtr, Dtu, De = load(a.cache, "train"), load(a.cache, "tuning"), load(a.cache, "eval")
    og = ouro_gate_module(a.model)
    res = {
        "ouro_exit_distribution": run_exit_diagnostics(De, og),
        "own_lr_sensitivity_exploratory": run_own_exploratory(Dtr, Dtu, De, a.gates, a.model),
    }
    tmp = a.out + ".tmp"
    json.dump(res, open(tmp, "w"), indent=2)
    os.replace(tmp, a.out)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
