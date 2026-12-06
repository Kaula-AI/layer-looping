"""Wide-tau hidden-delta & logit-entropy early-exit sweep on a trained `deepsup_delta` checkpoint.

Because Gemma-4 E2B's non-unit `tail_layer_scalars` produce large relative hidden-state deltas
(`||h_{s+1} - h_s|| / ||h_s|| > 0.5`), the default `tau in {0.05..0.50}` grid stayed near 5.0 steps.
This script sweeps wider `tau` values covering `[1.5, 5.0]` steps on the saved `deepsup_delta`
checkpoint (zero retraining), AND evaluates a confidence/entropy early-exit baseline (honestly
accounting for its per-step `V=262,144` readout FLOPs). Updates `eval_delta_curve` inside
`<ckpt_dir>/results.json` atomically so `analyze_e16b.py` compares apples-to-apples.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from callable_blocks.gemma4_tail import (
    Gemma4AdaptiveTail,
    TailConfig,
    estimate_gemma4_tail_flops_per_token,
    load_gemma4_text_causal_lm,
)
from callable_blocks.train_gemma4_tail import (
    compute_hidden_delta_exits,
    load_trainable_state_dict,
)


@torch.no_grad()
def sweep_deepsup_baselines(
    model: Gemma4AdaptiveTail,
    chunks: np.ndarray,
    batch_size: int,
    device: torch.device,
    delta_taus: List[float],
    entropy_taus: List[float],
    use_amp: bool = True,
) -> Dict[str, Dict[str, object]]:
    model.eval()
    S = model.max_steps
    seq_len = chunks.shape[1] - 1

    # Accumulators per threshold
    delta_chunk_nlls: Dict[str, List[float]] = {f"tau_{t}": [] for t in delta_taus}
    delta_steps_all: Dict[str, List[np.ndarray]] = {f"tau_{t}": [] for t in delta_taus}
    ent_chunk_nlls: Dict[str, List[float]] = {f"ent_{t}": [] for t in entropy_taus}
    ent_steps_all: Dict[str, List[np.ndarray]] = {f"ent_{t}": [] for t in entropy_taus}

    amp_ctx = (
        torch.amp.autocast(device.type, dtype=torch.bfloat16)
        if (use_amp and device.type == "cuda")
        else torch.no_grad()
    )

    for start in range(0, len(chunks), batch_size):
        batch_np = chunks[start:start + batch_size]
        ids = torch.tensor(batch_np, dtype=torch.long, device=device)
        inp = ids[:, :-1]
        tgt = ids[:, 1:]
        B, T = inp.shape

        with amp_ctx:
            ctx_p = model._run_prelude(inp, use_cache=False)
            out_all = model(inp, hard_halt=False, sparse_exec=False, return_step_states=True)
            step_states = out_all["step_states"]  # (B, T, S, D)

            # Precompute per-step token NLL and per-step entropy in chunked fashion (VRAM-safe!)
            step_nlls = torch.empty((B, T, S), dtype=torch.float32, device=device)
            step_ents = torch.empty((B, T, S), dtype=torch.float32, device=device)
            for s in range(S):
                h_s = step_states[:, :, s, :]
                # Chunk over T (256 tokens) to keep V=262144 logits small
                for t0 in range(0, T, 256):
                    t1 = min(T, t0 + 256)
                    lg = model.readout_logits(h_s[:, t0:t1, :], step_idx=s).float()  # (B, tc, V)
                    logp = F.log_softmax(lg, dim=-1)
                    p = logp.exp()
                    step_ents[:, t0:t1, s] = -(p * logp).sum(dim=-1)
                    step_nlls[:, t0:t1, s] = -logp.gather(-1, tgt[:, t0:t1, None]).squeeze(-1)

        # 1. Hidden-delta exits for every tau
        for tau in delta_taus:
            key = f"tau_{tau}"
            ex = compute_hidden_delta_exits(step_states, ctx_p["h0"], tau=tau)  # (B, T)
            nll_bt = step_nlls.gather(2, ex.unsqueeze(-1)).squeeze(-1)
            for b in range(B):
                delta_chunk_nlls[key].append(float(nll_bt[b].mean().item()))
            delta_steps_all[key].append(ex.cpu().numpy().reshape(-1))

        # 2. Entropy-threshold exits for every tau_H
        for tau_h in entropy_taus:
            key = f"ent_{tau_h}"
            hit = step_ents < tau_h  # (B, T, S)
            ex = torch.where(
                hit.any(dim=-1),
                hit.float().argmax(dim=-1),
                torch.full((B, T), S - 1, dtype=torch.long, device=device),
            )
            nll_bt = step_nlls.gather(2, ex.unsqueeze(-1)).squeeze(-1)
            for b in range(B):
                ent_chunk_nlls[key].append(float(nll_bt[b].mean().item()))
            ent_steps_all[key].append(ex.cpu().numpy().reshape(-1))

    delta_curve: Dict[str, object] = {}
    for tau in delta_taus:
        key = f"tau_{tau}"
        ex_flat = np.concatenate(delta_steps_all[key], axis=0)
        mean_steps = float((ex_flat + 1).mean())
        flops = estimate_gemma4_tail_flops_per_token(
            model, seq_len=seq_len, mean_tail_steps=mean_steps, mode="prefill", n_readouts=1
        )
        delta_curve[key] = {
            "nll": float(np.mean(delta_chunk_nlls[key])),
            "chunk_nlls": delta_chunk_nlls[key],
            "mean_steps": mean_steps,
            "active_non_readout_flops": flops["non_readout_flops"],
            "active_total_flops": flops["total_flops"],
            "exit_shares": {f"step_{s + 1}": float((ex_flat == s).mean()) for s in range(S)},
        }

    ent_curve: Dict[str, object] = {}
    for tau_h in entropy_taus:
        key = f"ent_{tau_h}"
        ex_flat = np.concatenate(ent_steps_all[key], axis=0)
        mean_steps = float((ex_flat + 1).mean())
        # Honest FLOP accounting: entropy halting computes lm_head at EVERY executed step!
        flops = estimate_gemma4_tail_flops_per_token(
            model, seq_len=seq_len, mean_tail_steps=mean_steps, mode="prefill", n_readouts=mean_steps
        )
        ent_curve[key] = {
            "nll": float(np.mean(ent_chunk_nlls[key])),
            "chunk_nlls": ent_chunk_nlls[key],
            "mean_steps": mean_steps,
            "active_non_readout_flops": flops["non_readout_flops"],
            "active_total_flops": flops["total_flops"],
            "readout_overhead_flops": flops["readout_flops"],
            "exit_shares": {f"step_{s + 1}": float((ex_flat == s).mean()) for s in range(S)},
        }

    return {"eval_delta_curve_wide": delta_curve, "eval_entropy_curve": ent_curve}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--data_cache", required=True)
    p.add_argument("--model", default="google/gemma-4-E2B")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--delta_taus", default="0.5,0.7,0.9,1.1,1.3,1.6,2.0,2.5,3.0")
    p.add_argument("--entropy_taus", default="0.2,0.5,1.0,1.5,2.0,2.5,3.0")
    args = p.parse_args()

    res_path = os.path.join(args.ckpt_dir, "results.json")
    res = json.load(open(res_path))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = load_gemma4_text_causal_lm(args.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    tail = Gemma4AdaptiveTail(base, TailConfig(**res["tail_config"])).to(device)
    state = torch.load(os.path.join(args.ckpt_dir, "adapter_state.pt"), map_location=device, weights_only=True)
    load_trainable_state_dict(tail, state)

    data = np.load(args.data_cache)
    delta_taus = [float(x) for x in args.delta_taus.split(",")]
    ent_taus = [float(x) for x in args.entropy_taus.split(",")]

    out = sweep_deepsup_baselines(tail, data["eval"], args.batch, device, delta_taus, ent_taus)
    # Merge wide delta curve into eval_delta_curve so analyze_e16b.py picks up the full Pareto range
    res["eval"]["eval_delta_curve"].update(out["eval_delta_curve_wide"])
    res["eval"]["eval_entropy_curve"] = out["eval_entropy_curve"]

    tmp_path = res_path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(res, f, indent=2)
    os.replace(tmp_path, res_path)

    print("=== Wide Hidden-Delta Curve ===")
    for k, v in out["eval_delta_curve_wide"].items():
        print(f"  {k:10s} | nll={v['nll']:.4f} | steps={v['mean_steps']:.3f} | non_ro_gflops={v['active_non_readout_flops']/1e9:.3f}")
    print("=== Logit-Entropy Early-Exit Curve (note multi-readout total FLOPs!) ===")
    for k, v in out["eval_entropy_curve"].items():
        print(f"  {k:10s} | nll={v['nll']:.4f} | steps={v['mean_steps']:.3f} | non_ro_gflops={v['active_non_readout_flops']/1e9:.3f} | total_gflops={v['active_total_flops']/1e9:.3f}")


if __name__ == "__main__":
    main()
