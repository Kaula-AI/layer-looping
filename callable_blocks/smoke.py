"""EXPLORATORY CPU SMOKE TEST for E16 Callable Block Library (zero downloads, pure synthetic task).

Clean, non-memorizable multi-regime in-context task over vocab 48 (data tokens 0..31):
  - OP_COPY:  [OP_COPY, a, b, c, SEP]               -> [a, b, c]               (shallow 1-step copy)
  - OP_REV:   [OP_REV, a, b, c, SEP]                -> [c, b, a]               (distinct attention pattern)
  - OP_ROT1:  [OP_ROT1, a, b, c, SEP]               -> [(a+1)%32, ...]         (distinct MLP transform)
  - OP_PTR:   [OP_PTR, k, p0..p7, s, SEP]           -> [p^k(s)] for k in 1..4  (in-context k-hop pointer chase!)

Every episode draws fresh random values / random 8-element tables (impossible to memorize; train & eval
use disjoint RNG seeds). Compares all 5 arms under identical batches, warmup + cosine LR, and 4-phase
staged training (soft -> topk -> top1 fixed-depth -> top1 + exact-stop halting).

NOTE: Exploratory synthetic smoke test verifying mechanics, stability, and controls — NOT an LM benchmark.

Run:
  .venv/bin/python callable_blocks/smoke.py --steps 400 --out callable_blocks/smoke_results.json
"""
import argparse
import json
import math
import os
import sys
import time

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

MOD = 32
OP_COPY, OP_REV, OP_ROT1, OP_PTR, SEP, EOS = 32, 33, 34, 35, 36, 37


def make_synthetic_batch(batch_size: int, seq_len: int, rng: torch.Generator, device: torch.device):
    """Build autoregressive (inputs, targets) mixing shallow copy/rev/rot1 and k-hop in-context pointer chase."""
    xs = torch.full((batch_size, seq_len), EOS, dtype=torch.long)
    ys = torch.full((batch_size, seq_len), -100, dtype=torch.long)

    for b in range(batch_size):
        tokens = []
        ans_mask = []
        while len(tokens) < seq_len + 1:
            op = int(torch.randint(0, 4, (1,), generator=rng).item())
            if op == 0:  # OP_COPY (shallow)
                vals = torch.randint(0, MOD, (3,), generator=rng).tolist()
                ep = [OP_COPY, *vals, SEP, *vals, EOS]
                mk = [False, False, False, False, False, True, True, True, False]
            elif op == 1:  # OP_REV (reverse)
                vals = torch.randint(0, MOD, (3,), generator=rng).tolist()
                ep = [OP_REV, *vals, SEP, vals[2], vals[1], vals[0], EOS]
                mk = [False, False, False, False, False, True, True, True, False]
            elif op == 2:  # OP_ROT1 (elementwise +1 mod 32)
                vals = torch.randint(0, MOD, (3,), generator=rng).tolist()
                ans = [(v + 1) % MOD for v in vals]
                ep = [OP_ROT1, *vals, SEP, *ans, EOS]
                mk = [False, False, False, False, False, True, True, True, False]
            else:  # OP_PTR: in-context k-hop pointer chase over random 8-element table
                k = int(torch.randint(1, 5, (1,), generator=rng).item())
                table = torch.randint(0, 8, (8,), generator=rng).tolist()
                s = int(torch.randint(0, 8, (1,), generator=rng).item())
                cur = s
                for _ in range(k):
                    cur = table[cur]
                ep = [OP_PTR, k, *table, s, SEP, cur, EOS]
                mk = [False] * (2 + 8 + 2) + [True, False]
            tokens.extend(ep)
            ans_mask.extend(mk)
        tok_seq = tokens[:seq_len + 1]
        msk_seq = ans_mask[:seq_len + 1]
        xs[b] = torch.tensor(tok_seq[:-1], dtype=torch.long)
        for t in range(seq_len):
            if msk_seq[t + 1]:
                ys[b, t] = tok_seq[t + 1]
    return xs.to(device), ys.to(device)


@torch.no_grad()
def evaluate_arm(model: AdaptiveDepthLM, eval_x: torch.Tensor, eval_y: torch.Tensor, halt_q: float = 0.5):
    model.eval()
    mask = eval_y != -100
    out = model(eval_x, route_mode="top1", hard_halt=False, halt_q=halt_q, eval_mode="normal")
    logits = out["logits"]
    ce = torch.nn.functional.cross_entropy(logits[mask], eval_y[mask]).item()
    acc = (logits[mask].argmax(-1) == eval_y[mask]).float().mean().item()
    tel_scored = route_telemetry(out, mask=mask)
    tel_all = route_telemetry(out, mask=None)

    res = {
        "params": count_params(model),
        "nll": ce,
        "acc": acc,
        "scored_mean_steps": tel_scored["mean_steps"],
        "all_tok_mean_steps": tel_all["mean_steps"],
        "active_flops_per_scored_tok": estimate_active_flops_per_token(
            model.cfg, eval_x.shape[1], tel_scored["mean_steps"], route_mode="top1", hard_halt=False
        ),
        "exit_shares_scored": tel_scored["exit_shares"],
        "batch_max_steps_scored": tel_scored["batch_max_steps"],
    }

    if model.cfg.arch in ("loop_halt", "callable_blocks"):
        out_hh = model(eval_x, route_mode="top1", hard_halt=True, halt_q=halt_q, eval_mode="normal")
        tel_hh = route_telemetry(out_hh, mask=mask)
        res["hard_halt"] = {
            "nll": torch.nn.functional.cross_entropy(out_hh["logits"][mask], eval_y[mask]).item(),
            "acc": (out_hh["logits"][mask].argmax(-1) == eval_y[mask]).float().mean().item(),
            "scored_mean_steps": tel_hh["mean_steps"],
        }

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


def lr_at(step: int, total: int, base_lr: float, warmup: int = 20) -> float:
    if step < warmup:
        return base_lr * (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))


def train_arm(name: str, cfg: ModelConfig, train_batches, eval_x, eval_y, lr: float, seed: int, device: torch.device):
    torch.manual_seed(seed)
    model = AdaptiveDepthLM(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    n_steps = len(train_batches)
    # 4-phase schedule: soft (25%) -> topk (25%) -> top1 fixed-depth (25%) -> top1 + adaptive halt (25%)
    p1 = int(0.25 * n_steps)
    p2 = int(0.50 * n_steps)
    p3 = int(0.75 * n_steps)
    t0 = time.time()
    train_flops_per_tok_sum = 0.0

    for step, (bx, by) in enumerate(train_batches):
        model.train()
        cur_lr = lr_at(step, n_steps, lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        if step < p1:
            rmode, halt_stage, lb_w = "soft", False, 0.05
        elif step < p2:
            rmode, halt_stage, lb_w = "topk", False, 0.02
        elif step < p3:
            rmode, halt_stage, lb_w = "top1", False, 0.01
        else:
            rmode, halt_stage, lb_w = "top1", (cfg.arch in ("loop_halt", "callable_blocks")), 0.005

        deep_sup = (not halt_stage) and (cfg.arch in ("loop_halt", "callable_blocks"))
        out = model(bx, route_mode=rmode, top_k=2, hard_halt=False)
        losses = exact_stop_loss(
            out, by, halt_stage=halt_stage, deep_supervision=deep_sup,
            step_penalty=0.005, kl_weight=0.01, lb_weight=lb_w,
            target_mean_steps=0.65 * cfg.max_steps,
        )
        opt.zero_grad(set_to_none=True)
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        train_flops_per_tok_sum += estimate_active_flops_per_token(
            cfg, bx.shape[1], float(cfg.max_steps), route_mode=rmode, top_k=2, hard_halt=False
        )

    ev = evaluate_arm(model, eval_x, eval_y)
    ev["train_seconds"] = round(time.time() - t0, 2)
    ev["mean_train_fwd_flops_per_tok"] = train_flops_per_tok_sum / n_steps
    print(f"[{name:20s}] params={ev['params']:7d}  nll={ev['nll']:.4f}  acc={ev['acc']:.3f}  "
          f"scored_steps={ev['scored_mean_steps']:.2f}  ({ev['train_seconds']:.1f}s)", flush=True)
    return ev


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--seq_len", type=int, default=56)
    p.add_argument("--d_model", type=int, default=48)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--mlp_dim", type=int, default=96)
    p.add_argument("--n_blocks", type=int, default=4)
    p.add_argument("--max_steps", type=int, default=6)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="callable_blocks/smoke_results.json")
    a = p.parse_args()

    device = torch.device("cpu")
    base = dict(vocab_size=48, d_model=a.d_model, n_heads=a.n_heads, mlp_dim=a.mlp_dim,
                n_blocks=a.n_blocks, max_steps=a.max_steps, max_seq_len=a.seq_len)
    cb_cfg = ModelConfig(arch="callable_blocks", **base)
    matched_mlp = matched_loop_mlp_dim(cb_cfg)

    arms = {
        "dense": ModelConfig(arch="dense", **base),
        "uniform_loop": ModelConfig(arch="uniform_loop", **base),
        "loop_halt_samewidth": ModelConfig(arch="loop_halt", **base),
        "loop_halt_sameparam": ModelConfig(arch="loop_halt", block_mlp_dim=matched_mlp, **base),
        "callable_blocks": cb_cfg,
    }

    tr_rng = torch.Generator().manual_seed(a.seed)
    train_batches = [make_synthetic_batch(a.batch, a.seq_len, tr_rng, device) for _ in range(a.steps)]
    ev_rng = torch.Generator().manual_seed(9999)
    eval_x, eval_y = make_synthetic_batch(128, a.seq_len, ev_rng, device)

    results = {
        "label": "EXPLORATORY SYNTHETIC SMOKE TEST — NOT A LANGUAGE MODEL BENCHMARK",
        "args": vars(a),
        "matched_loop_block_mlp_dim": matched_mlp,
        "arms": {},
    }
    for name, cfg in arms.items():
        results["arms"][name] = train_arm(name, cfg, train_batches, eval_x, eval_y, a.lr, a.seed, device)

    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(results, f, indent=2)
    os.replace(tmp, a.out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
