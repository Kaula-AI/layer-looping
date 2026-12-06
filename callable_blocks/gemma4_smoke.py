"""Phase 0 CPU Smoke Test for E16b (`callable_blocks/gemma4_tail.py`).

EXPLORATORY SYNTHETIC CPU SMOKE TEST — NOT A REAL PRETRAINED LLM BENCHMARK.
Tests the complete Gemma-4 KV-shared tail retrofit pipeline end-to-end on a tiny synthetic
Gemma4ForCausalLM (10 layers: 4 Prelude + 6 KV-shared double-wide-MLP Tail = M=3 blocks of 2 layers):
  1. Pretrains ONE shared tiny Gemma4ForCausalLM base model on the non-memorizable multi-regime task
     (shallow COPY/REV/ROT1 + multi-hop pointer chase OP_PTR).
  2. Freezes that checkpoint and retrofits 4 arms with identity-initialized LoRA (r=8, fp32 adapters):
       - lora_control   (fixed 3 tail blocks)
       - uniform_trunc2 (fixed 2 tail blocks + single exit_ada)
       - tail_halt      (adaptive early exit over 3 tail blocks, exact stop-loss)
       - callable_tail  (M=3 callable blocks, top1_pair contrastive STE + exact stop-loss)
  3. Evaluates held-out NLL, per-regime depth separation, zero-KV-mismatch sparse parity,
     controls (`shuffled_exits`, `majority_path`, `shuffled_blocks`), AND real `B=1` autoregressive
     `generate_greedy` wall-clock latency (with dead prompt-token skipping on ALL arms).
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from typing import Dict

import torch
import torch.nn.functional as F
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from callable_blocks.gemma4_tail import (  # noqa: E402
    Gemma4AdaptiveTail,
    TailConfig,
    count_params_breakdown,
    estimate_gemma4_tail_flops_per_token,
    memory_safe_stop_loss,
    tail_route_telemetry,
)
from callable_blocks.pilot_local import make_balanced_batch  # noqa: E402


def build_base_tiny_gemma4(seed: int = 0) -> Gemma4ForCausalLM:
    S_, F_ = "sliding_attention", "full_attention"
    torch.manual_seed(seed)
    cfg = Gemma4TextConfig(
        vocab_size=24,
        vocab_size_per_layer_input=24,
        hidden_size=48,
        intermediate_size=64,
        num_hidden_layers=10,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=12,
        global_head_dim=24,
        hidden_size_per_layer_input=8,
        num_kv_shared_layers=6,
        use_double_wide_mlp=True,
        attention_k_eq_v=True,
        initializer_range=0.05,
        sliding_window=16,
        layer_types=[S_, S_, S_, F_, S_, S_, F_, S_, S_, F_],
        max_position_embeddings=128,
        final_logit_softcapping=30.0,
    )
    cfg._attn_implementation = "sdpa"
    return Gemma4ForCausalLM(cfg).float()


def cosine_lr(step: int, total: int, base_lr: float) -> float:
    w = max(10, int(0.08 * total))
    if step < w:
        return base_lr * (step + 1) / w
    p = (step - w) / max(1, total - w)
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p)))


@torch.no_grad()
def evaluate_gemma4_arm(
    wrapped: Gemma4AdaptiveTail,
    eval_x: torch.Tensor,
    eval_y: torch.Tensor,
    eval_regs: torch.Tensor,
    bench_prompts: torch.Tensor,
    gen_tokens: int = 16,
) -> Dict[str, object]:
    wrapped.eval()
    mask = eval_y != -100
    o_dense = wrapped(eval_x, hard_halt=False, sparse_exec=False, halt_q=0.5)
    o_sparse = wrapped(eval_x, hard_halt=True, sparse_exec=True, halt_q=0.5)

    kv_drift = (o_dense["logits"] - o_sparse["logits"]).abs().max().item()
    logits = o_sparse["logits"]
    nll = F.cross_entropy(logits[mask].float(), eval_y[mask]).item()
    acc = (logits[mask].argmax(-1) == eval_y[mask]).float().mean().item()

    sh_m = (eval_regs >= 0) & (eval_regs <= 2)
    ptr_m = eval_regs >= 3
    ex1 = (o_sparse["exit_steps"] + 1).float()
    sh_acc = (logits[sh_m].argmax(-1) == eval_y[sh_m]).float().mean().item()
    ptr_acc = (logits[ptr_m].argmax(-1) == eval_y[ptr_m]).float().mean().item()
    sh_st = ex1[sh_m].mean().item()
    ptr_st = ex1[ptr_m].mean().item()

    tel = tail_route_telemetry(o_sparse, mask=mask)
    flops = estimate_gemma4_tail_flops_per_token(
        wrapped, seq_len=eval_x.shape[1], mean_tail_steps=tel["mean_steps"], mode="prefill"
    )

    # Real B=1 autoregressive greedy decode wall-clock benchmark (warm up 1 prompt, time remaining)
    _ = wrapped.generate_greedy(bench_prompts[:1], max_new_tokens=4, sparse_exec=True)
    t0 = time.perf_counter()
    tot_gen_steps = 0.0
    n_bench = bench_prompts.shape[0]
    for i in range(n_bench):
        g_res = wrapped.generate_greedy(bench_prompts[i:i + 1], max_new_tokens=gen_tokens, sparse_exec=True)
        tot_gen_steps += float(g_res["mean_gen_steps"])
    decode_sec = time.perf_counter() - t0
    decode_ms_per_tok = 1000.0 * decode_sec / (n_bench * gen_tokens)

    res: Dict[str, object] = {
        "params": count_params_breakdown(wrapped),
        "nll": nll,
        "acc": acc,
        "shallow_acc": sh_acc,
        "shallow_steps": sh_st,
        "ptr_acc": ptr_acc,
        "ptr_steps": ptr_st,
        "depth_gap_ptr_minus_shallow": ptr_st - sh_st,
        "mean_steps_scored": tel["mean_steps"],
        "exit_shares_scored": tel["exit_shares"],
        "batch_max_steps_scored": tel["batch_max_steps"],
        "kv_mismatch_max_diff": kv_drift,
        "active_non_readout_flops": flops["non_readout_flops"],
        "b1_decode_ms_per_tok": round(decode_ms_per_tok, 3),
        "b1_decode_mean_steps": round(tot_gen_steps / n_bench, 3),
    }

    if wrapped.cfg.arm in ("tail_halt", "callable_tail"):
        # shuffled_exits control (exact same exit-depth histogram, permuted across tokens)
        es = o_sparse["exit_steps"]
        perm = torch.randperm(es.numel(), generator=torch.Generator().manual_seed(77))
        es_shuf = es.reshape(-1)[perm].view_as(es)
        o_shuf_ex = wrapped(eval_x, hard_halt=True, sparse_exec=True, fixed_exit_steps=es_shuf)
        res["shuffled_exits_nll"] = F.cross_entropy(o_shuf_ex["logits"][mask].float(), eval_y[mask]).item()

    if wrapped.cfg.arm == "callable_tail":
        res["transitions_scored"] = tel["transitions"]
        res["majority_path_scored"] = tel["majority_path"]
        res["agreement_with_majority_scored"] = tel["agreement_with_majority"]
        o_maj = wrapped(
            eval_x, hard_halt=True, sparse_exec=True, eval_mode="majority_path",
            majority_path=tel["majority_path"], fixed_exit_steps=o_sparse["exit_steps"],
        )
        o_shuf = wrapped(
            eval_x, hard_halt=True, sparse_exec=True, eval_mode="shuffled_blocks",
            fixed_exit_steps=o_sparse["exit_steps"], shuffle_seed=123,
        )
        res["majority_path_nll"] = F.cross_entropy(o_maj["logits"][mask].float(), eval_y[mask]).item()
        res["shuffled_blocks_nll"] = F.cross_entropy(o_shuf["logits"][mask].float(), eval_y[mask]).item()
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pretrain_steps", type=int, default=260)
    p.add_argument("--retrofit_steps", type=int, default=180)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--seq_len", type=int, default=40)
    p.add_argument("--step_penalty", type=float, default=0.04)
    p.add_argument("--lora_rank", type=int, default=8)
    p.add_argument("--out", type=str, default="callable_blocks/gemma4_smoke_results.json")
    a = p.parse_args()

    torch.set_num_threads(4)
    dev = torch.device("cpu")
    ev_rng = torch.Generator().manual_seed(9999)
    eval_x, eval_y, eval_regs = make_balanced_batch(128, a.seq_len, ev_rng, dev)
    bench_prompts = eval_x[:8, :20].contiguous()

    # 1. Pretrain one shared base tiny Gemma-4 model
    t0 = time.time()
    base = build_base_tiny_gemma4(seed=0).train()
    opt = torch.optim.AdamW(base.parameters(), lr=3e-3, weight_decay=0.01)
    pre_rng = torch.Generator().manual_seed(100)
    for st in range(a.pretrain_steps):
        bx, by, _ = make_balanced_batch(a.batch, a.seq_len, pre_rng, dev)
        for pg in opt.param_groups:
            pg["lr"] = cosine_lr(st, a.pretrain_steps, 3e-3)
        logits = base(bx, use_cache=False).logits
        m = by != -100
        loss = F.cross_entropy(logits[m], by[m])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0)
        opt.step()
    base.eval()
    with torch.no_grad():
        base_logits = base(eval_x, use_cache=False).logits
        m_ev = eval_y != -100
        base_nll = F.cross_entropy(base_logits[m_ev], eval_y[m_ev]).item()
        base_acc = (base_logits[m_ev].argmax(-1) == eval_y[m_ev]).float().mean().item()
    print(f"[Pretrain base] {a.pretrain_steps} steps in {time.time()-t0:.1f}s -> NLL={base_nll:.4f} acc={base_acc:.3f}", flush=True)

    # 2. Retrofit 4 arms from the exact same frozen base checkpoint
    arm_specs = [
        ("lora_control", TailConfig(arm="lora_control", n_blocks=3, max_steps=3, lora_rank=a.lora_rank)),
        ("uniform_trunc2", TailConfig(arm="uniform_trunc", n_blocks=3, max_steps=2, lora_rank=a.lora_rank)),
        ("tail_halt", TailConfig(arm="tail_halt", n_blocks=3, max_steps=3, lora_rank=a.lora_rank)),
        ("callable_tail", TailConfig(arm="callable_tail", n_blocks=3, max_steps=3, lora_rank=a.lora_rank)),
    ]

    results = {
        "label": "EXPLORATORY PHASE 0 TINY GEMMA-4 RETROFIT SMOKE TEST — NOT A REAL PRETRAINED LLM BENCHMARK",
        "args": vars(a),
        "pretrained_base": {"nll": base_nll, "acc": base_acc},
        "arms": {},
    }

    for name, tcfg in arm_specs:
        ta = time.time()
        wrapped = Gemma4AdaptiveTail(copy.deepcopy(base), tcfg)

        # Verify bit-exact step-0 identity on non-truncated arms!
        if name != "uniform_trunc2":
            wrapped.eval()
            with torch.no_grad():
                init_diff = (wrapped(eval_x[:4], hard_halt=True, sparse_exec=True)["logits"] - base_logits[:4]).abs().max().item()
            assert init_diff < 1e-5, f"{name} init drift {init_diff}"
        else:
            init_diff = None

        wrapped.train()
        a_opt = torch.optim.AdamW([p for p in wrapped.parameters() if p.requires_grad], lr=5e-3, weight_decay=0.01)
        tr_rng = torch.Generator().manual_seed(500)
        s1_end = int(0.35 * a.retrofit_steps)

        for st in range(a.retrofit_steps):
            bx, by, _ = make_balanced_batch(a.batch, a.seq_len, tr_rng, dev)
            for pg in a_opt.param_groups:
                pg["lr"] = cosine_lr(st, a.retrofit_steps, 5e-3)
            halt_stage = (st >= s1_end) and (tcfg.arm in ("tail_halt", "callable_tail"))
            deep_sup = (not halt_stage) and (tcfg.arm in ("tail_halt", "callable_tail"))
            out = wrapped(
                bx,
                route_mode="top1_pair",
                sparse_exec=True,
                hard_halt=False,
                compute_exit_logits=False,
                return_step_states=True,
            )
            losses = memory_safe_stop_loss(
                wrapped,
                out,
                by,
                halt_stage=halt_stage,
                deep_supervision=deep_sup,
                step_penalty=a.step_penalty,
                kl_weight=0.01,
                lb_weight=0.0,
                target_mean_steps=2.0,
                token_chunk_size=128,
                checkpoint_readout=True,
            )
            a_opt.zero_grad(set_to_none=True)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_([p for p in wrapped.parameters() if p.requires_grad], 1.0)
            a_opt.step()

        ev = evaluate_gemma4_arm(wrapped, eval_x, eval_y, eval_regs, bench_prompts, gen_tokens=16)
        ev["step0_identity_diff"] = init_diff
        ev["train_seconds"] = round(time.time() - ta, 1)
        results["arms"][name] = ev
        print(
            f"  {name:15s} | train={ev['train_seconds']:4.1f}s | NLL={ev['nll']:.4f} acc={ev['acc']:.3f} | "
            f"steps={ev['mean_steps_scored']:.2f} (sh={ev['shallow_steps']:.2f}, ptr={ev['ptr_steps']:.2f}, gap={ev['depth_gap_ptr_minus_shallow']:+.2f}) | "
            f"kv_drift={ev['kv_mismatch_max_diff']:.1e} | B=1 dec={ev['b1_decode_ms_per_tok']:.2f}ms/tok",
            flush=True,
        )

    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(results, f, indent=2)
    os.replace(tmp, a.out)
    print(f"Wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
