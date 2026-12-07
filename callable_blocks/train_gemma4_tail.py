"""E16b (Paper 2 Phase 1): Resumable Training, Pareto Eval, and Latency Harness for Gemma-4 KV-Shared Tail.

Supports all 5 pre-registered arms on any HuggingFace Gemma-4 causal LM (`google/gemma-4-E2B`,
`google/gemma-4-E4B`, or `--tiny_test` synthetic CPU model for zero-download verification):
  - lora_control   : Fixed M tail blocks + identity-init fp32 LoRA.
  - uniform_trunc  : Fixed k < M tail blocks + active-only LoRA + single exit_ada.
  - deepsup_delta  : Deep-supervised LoRA (all M blocks) + zero-param hidden-delta threshold halting
                     (||h_{s+1} - h_s|| / ||h_s|| < tau, tau calibrated on tuning split).
  - tail_halt      : Exact expected stop-loss adaptive early exit (and optional gated repeat).
  - callable_tail  : Hidden-only block router (top1_pair / top1_full) + exact expected stop-loss.

Key engineering properties:
  - Resumable atomic checkpointing of trainable-only weights (`adapter_state.pt` + `train_state.pt`).
  - Memory-safe checkpointed exact stop-loss (`O(token_chunk_size * V)` VRAM on V=262,144).
  - Honest FLOP accounting (both inference FLOPs and training FLOPs including `S * d * V` readouts).
  - Tuning-split calibration -> held-out evaluation with per-chunk paired NLLs, `shuffled_exits`,
    tuning-derived `majority_path`, `shuffled_blocks`, Spearman(steps, base_nll), and real `B=1` decode timing.
"""
import argparse
from dataclasses import asdict
import json
import math
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from callable_blocks.gemma4_tail import (  # noqa: E402
    Gemma4AdaptiveTail,
    TailConfig,
    count_params_breakdown,
    estimate_gemma4_tail_flops_per_token,
    load_gemma4_text_causal_lm,
    memory_safe_stop_loss,
    tail_route_telemetry,
)


def atomic_json_dump(obj: object, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def atomic_torch_save(obj: object, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def inspect_gemma4_model(base_model: torch.nn.Module) -> Dict[str, object]:
    """Day-1 architectural inspection (layer_types, KV-shared boundary, layer_scalar range)."""
    tcfg = getattr(base_model.config, "text_config", base_model.config)
    L = int(tcfg.num_hidden_layers)
    n_shared = int(getattr(tcfg, "num_kv_shared_layers", 0))
    first_shared = L - n_shared
    scalars = [float(layer.layer_scalar.detach().float().mean().item()) for layer in base_model.model.layers]
    store_layers = [
        (li, tcfg.layer_types[li])
        for li, layer in enumerate(base_model.model.layers)
        if getattr(layer.self_attn, "store_full_length_kv", False)
    ]
    return {
        "num_hidden_layers": L,
        "num_kv_shared_layers": n_shared,
        "first_kv_shared": first_shared,
        "hidden_size": int(tcfg.hidden_size),
        "intermediate_size": int(tcfg.intermediate_size),
        "use_double_wide_mlp": bool(getattr(tcfg, "use_double_wide_mlp", False)),
        "hidden_size_per_layer_input": int(getattr(tcfg, "hidden_size_per_layer_input", 0) or 0),
        "vocab_size": int(tcfg.vocab_size),
        "sliding_window": getattr(tcfg, "sliding_window", None),
        "store_kv_layers": store_layers,
        "tail_layer_types": list(tcfg.layer_types[first_shared:]),
        "layer_scalar_min": float(min(scalars)),
        "layer_scalar_max": float(max(scalars)),
        "tail_layer_scalars": [round(s, 5) for s in scalars[first_shared:]],
    }


def trainable_state_dict(model: Gemma4AdaptiveTail) -> Dict[str, torch.Tensor]:
    req = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k in req}


def load_trainable_state_dict(model: Gemma4AdaptiveTail, state: Dict[str, torch.Tensor]) -> None:
    missing, unexpected = model.load_state_dict(state, strict=False)
    req = {n for n, p in model.named_parameters() if p.requires_grad}
    missing_req = [k for k in missing if k in req]
    if missing_req or unexpected:
        raise RuntimeError(f"Adapter state mismatch: missing_req={missing_req}, unexpected={unexpected}")


def build_optimizer(
    model: Gemma4AdaptiveTail,
    lora_lr: float,
    head_lr: float,
    weight_decay: float = 0.01,
) -> torch.optim.AdamW:
    """Separate LR groups for LoRA adapters vs halting/router/exit-AdaLN heads (per E15/routed_ouro practice)."""
    lora_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "lora_A" in name or "lora_B" in name:
            lora_params.append(p)
        else:
            head_params.append(p)
    groups = []
    if lora_params:
        groups.append({"params": lora_params, "lr": lora_lr, "weight_decay": weight_decay})
    if head_params:
        groups.append({"params": head_params, "lr": head_lr, "weight_decay": 0.0})
    return torch.optim.AdamW(groups)


def cosine_factor(step: int, total: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / max(1, warmup_steps)
    prog = float(step - warmup_steps) / max(1, total - warmup_steps)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


# ------------------------------------------------------------------ data splits
def build_tiny_splits(
    n_train_chunks: int,
    n_tune_chunks: int,
    n_eval_chunks: int,
    seq_len: int,
    vocab_size: int = 97,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic structured synthetic token chunks (no downloads) for CPU end-to-end harness tests."""
    rng = np.random.default_rng(seed)
    total = n_train_chunks + n_tune_chunks + n_eval_chunks
    chunks = np.zeros((total, seq_len), dtype=np.int64)
    for i in range(total):
        # Mix easy repeating bigrams (first half) with harder modular transitions (second half)
        a = int(rng.integers(1, vocab_size))
        b = int(rng.integers(1, vocab_size))
        half = seq_len // 2
        for t in range(half):
            chunks[i, t] = a if (t % 2 == 0) else b
        cur = int(rng.integers(1, vocab_size))
        step = int(rng.integers(1, 7))
        for t in range(half, seq_len):
            chunks[i, t] = cur
            cur = (cur * 3 + step) % (vocab_size - 1) + 1
    ev = chunks[:n_eval_chunks]
    tu = chunks[n_eval_chunks:n_eval_chunks + n_tune_chunks]
    tr = chunks[n_eval_chunks + n_tune_chunks:]
    return tr, tu, ev


def build_text_splits(
    tokenizer,
    n_train_chunks: int,
    n_tune_chunks: int,
    n_eval_chunks: int,
    seq_len: int,
    gsm8k_frac: float = 0.25,
    cache_path: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly disjoint (train, tuning, eval) token chunks mixing FineWeb-Edu and GSM8K text.
    Saves/reloads a compact int32 .npz cache if `cache_path` is provided so all arms see identical chunks."""
    if cache_path and os.path.exists(cache_path):
        z = np.load(cache_path)
        return z["train"].astype(np.int64), z["tune"].astype(np.int64), z["eval"].astype(np.int64)

    from datasets import load_dataset

    bos = tokenizer.bos_token_id
    eos = tokenizer.eos_token_id

    def _pack_stream(texts, target_chunks: int) -> np.ndarray:
        buf: List[int] = []
        out: List[List[int]] = []
        need = seq_len - (1 if bos is not None else 0)
        for txt in texts:
            if not txt:
                continue
            ids = tokenizer.encode(txt, add_special_tokens=False)
            if eos is not None:
                ids.append(eos)
            buf.extend(ids)
            while len(buf) >= need and len(out) < target_chunks:
                ch = ([bos] if bos is not None else []) + buf[:need]
                buf = buf[need:]
                out.append(ch)
            if len(out) >= target_chunks:
                break
        return np.asarray(out, dtype=np.int64)

    n_total = n_train_chunks + n_tune_chunks + n_eval_chunks
    n_gsm_tr = int(round(n_train_chunks * gsm8k_frac))
    n_fw_tr = n_train_chunks - n_gsm_tr
    n_gsm_tu = int(round(n_tune_chunks * gsm8k_frac))
    n_fw_tu = n_tune_chunks - n_gsm_tu
    n_gsm_ev = int(round(n_eval_chunks * gsm8k_frac))
    n_fw_ev = n_eval_chunks - n_gsm_ev

    # FineWeb-Edu stream: strictly disjoint chunk indices [eval | tune | train]
    fw_ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    fw_all = _pack_stream((r["text"] for r in fw_ds), n_fw_ev + n_fw_tu + n_fw_tr)
    fw_ev = fw_all[:n_fw_ev]
    fw_tu = fw_all[n_fw_ev:n_fw_ev + n_fw_tu]
    fw_tr = fw_all[n_fw_ev + n_fw_tu:n_fw_ev + n_fw_tu + n_fw_tr]

    # GSM8K train (for train/tune) and test (for eval) — strict split separation!
    gsm_tr_ds = load_dataset("openai/gsm8k", "main", split="train")
    gsm_te_ds = load_dataset("openai/gsm8k", "main", split="test")
    gsm_tr_texts = [f"Question: {r['question']}\nAnswer: {r['answer']}\n" for r in gsm_tr_ds]
    gsm_te_texts = [f"Question: {r['question']}\nAnswer: {r['answer']}\n" for r in gsm_te_ds]
    gsm_tu_tr = _pack_stream(gsm_tr_texts * 4, n_gsm_tu + n_gsm_tr)
    gsm_tu = gsm_tu_tr[:n_gsm_tu]
    gsm_tr = gsm_tu_tr[n_gsm_tu:n_gsm_tu + n_gsm_tr]
    gsm_ev = _pack_stream(gsm_te_texts * 2, n_gsm_ev)

    def _interleave(a: np.ndarray, b: np.ndarray, seed: int) -> np.ndarray:
        if len(b) == 0:
            return a
        if len(a) == 0:
            return b
        both = np.concatenate([a, b], axis=0)
        perm = np.random.default_rng(seed).permutation(len(both))
        return both[perm]

    train_c = _interleave(fw_tr, gsm_tr, seed=1)
    tune_c = _interleave(fw_tu, gsm_tu, seed=2)
    eval_c = _interleave(fw_ev, gsm_ev, seed=3)
    assert len(train_c) > 0 and len(tune_c) > 0 and len(eval_c) > 0, f"Empty split (target {n_total})"

    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        tmp = cache_path + ".tmp.npz"
        np.savez(
            tmp,
            train=train_c.astype(np.int32),
            tune=tune_c.astype(np.int32),
            eval=eval_c.astype(np.int32),
        )
        os.replace(tmp, cache_path)
    return train_c, tune_c, eval_c


# ------------------------------------------------------------------ deepsup_delta rival
@torch.no_grad()
def compute_hidden_delta_exits(
    step_states: torch.Tensor,  # (B, T, S, D)
    h0: torch.Tensor,           # (B, T, D)
    tau: float,
) -> torch.Tensor:
    """Zero-parameter hidden-delta halting rule: exit at first step s where
    ||h^{(s+1)} - h^{(s)}|| / max(||h^{(s)}||, 1e-6) < tau (else S - 1)."""
    B, T, S, D = step_states.shape
    prev = h0.float()
    exits = torch.full((B, T), S - 1, dtype=torch.long, device=step_states.device)
    halted = torch.zeros((B, T), dtype=torch.bool, device=step_states.device)
    for s in range(S - 1):
        cur = step_states[:, :, s, :].float()
        rel = (cur - prev).norm(dim=-1) / prev.norm(dim=-1).clamp_min(1e-6)
        newly = (~halted) & (rel < tau)
        exits = torch.where(newly, torch.full_like(exits, s), exits)
        halted = halted | newly
        prev = cur
    return exits


# ------------------------------------------------------------------ evaluation & stats
def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    return float((rx * ry).sum() / (np.linalg.norm(rx) * np.linalg.norm(ry) + 1e-12))


def paired_chunk_bootstrap(
    a_chunks: Sequence[float],
    b_chunks: Sequence[float],
    n_boot: int = 2000,
    seed: int = 0,
) -> Dict[str, float]:
    """Paired chunk-bootstrap CI for mean(a - b) (negative favors a)."""
    a = np.asarray(a_chunks, dtype=np.float64)
    b = np.asarray(b_chunks, dtype=np.float64)
    diff = a - b
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return {
        "mean_diff": float(diff.mean()),
        "ci95_lo": float(np.percentile(means, 2.5)),
        "ci95_hi": float(np.percentile(means, 97.5)),
    }


@torch.no_grad()
def score_chunks(
    model: Gemma4AdaptiveTail,
    chunks: np.ndarray,
    batch_size: int,
    device: torch.device,
    *,
    halt_q: float = 0.5,
    eval_mode: str = "normal",
    majority_path: Optional[List[int]] = None,
    shuffle_exits: bool = False,
    delta_tau: Optional[float] = None,
    base_token_nll: Optional[np.ndarray] = None,
    use_amp: bool = False,
) -> Dict[str, object]:
    """Evaluate chunk-level NLL, active FLOPs, exit distribution, and difficulty correlation."""
    model.eval()
    chunk_nlls: List[float] = []
    all_exit_steps: List[np.ndarray] = []
    all_token_nlls: List[np.ndarray] = []
    block_counts = np.zeros(model.n_blocks, dtype=np.float64)
    total_scored = 0
    max_kv_drift = 0.0
    checked_drift = False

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
            if delta_tau is not None:
                # Zero-param hidden-delta halting on deep-supervised tail_halt checkpoint
                ctx_p = model._run_prelude(inp, use_cache=False)
                out_all = model(inp, hard_halt=False, sparse_exec=False, return_step_states=True)
                ex = compute_hidden_delta_exits(out_all["step_states"], ctx_p["h0"], tau=delta_tau)
                out = model(inp, hard_halt=True, sparse_exec=True, fixed_exit_steps=ex, return_step_states=False)
            else:
                out = model(
                    inp,
                    hard_halt=True,
                    sparse_exec=True,
                    halt_q=halt_q,
                    eval_mode=eval_mode,
                    majority_path=majority_path,
                    return_step_states=False,
                )
                if shuffle_exits and model.cfg.arm in ("tail_halt", "callable_tail"):
                    es = out["exit_steps"]
                    perm = torch.randperm(es.numel(), generator=torch.Generator(device=device).manual_seed(start + 77), device=device)
                    es_shuf = es.reshape(-1)[perm].view_as(es)
                    out = model(
                        inp,
                        hard_halt=True,
                        sparse_exec=True,
                        eval_mode=eval_mode,
                        majority_path=majority_path,
                        fixed_exit_steps=es_shuf,
                        return_step_states=False,
                    )

            # One-batch KV-drift verification (dense sparse_exec=False vs sparse_exec=True at identical exit_steps)
            if (not checked_drift) and eval_mode == "normal" and (not shuffle_exits) and delta_tau is None:
                if model.cfg.arm in ("tail_halt", "callable_tail"):
                    o_d = model(
                        inp,
                        hard_halt=True,
                        sparse_exec=False,
                        fixed_exit_steps=out["exit_steps"],
                        return_step_states=False,
                    )
                    diff_kv = (o_d["logits"].float() - out["logits"].float()).abs()
                    max_kv_drift = float(diff_kv.max().item())
                checked_drift = True

        logits = out["logits"].float()
        tok_nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none").view(B, T)
        for b in range(B):
            chunk_nlls.append(float(tok_nll[b].mean().item()))
        all_token_nlls.append(tok_nll.cpu().numpy().reshape(-1))
        es_np = out["exit_steps"].cpu().numpy()  # (B, T)
        all_exit_steps.append(es_np.reshape(-1))
        total_scored += B * T

        if "block_choices" in out:
            bc_np = out["block_choices"].cpu().numpy()  # (B, T, S)
            for s in range(bc_np.shape[-1]):
                act = bc_np[es_np >= s, s]
                if act.size > 0:
                    block_counts += np.bincount(act, minlength=model.n_blocks)
        else:
            for s in range(model.max_steps):
                b_id = min(s, model.n_blocks - 1)
                block_counts[b_id] += float((es_np >= s).sum())

    ex_flat = np.concatenate(all_exit_steps, axis=0)
    nll_flat = np.concatenate(all_token_nlls, axis=0)
    mean_steps = float((ex_flat + 1).mean())
    block_freq = (block_counts / max(1, total_scored)).tolist()
    flops = estimate_gemma4_tail_flops_per_token(
        model,
        seq_len=chunks.shape[1] - 1,
        mean_tail_steps=mean_steps,
        mode="prefill",
        n_readouts=1,
        block_exec_counts=block_freq,
    )

    # Batch-max simulation
    rng = np.random.default_rng(0)
    depths = (ex_flat + 1)[rng.permutation(len(ex_flat))]
    batch_max = {}
    for bsz in (1, 4, 8, 16, 32):
        m = (len(depths) // bsz) * bsz
        if m > 0:
            batch_max[str(bsz)] = float(depths[:m].reshape(-1, bsz).max(axis=1).mean())

    res: Dict[str, object] = {
        "nll": float(np.mean(chunk_nlls)),
        "chunk_nlls": chunk_nlls,
        "mean_steps": mean_steps,
        "exit_shares": {f"step_{s + 1}": float((ex_flat == s).mean()) for s in range(model.max_steps)},
        "block_exec_freq": [round(x, 4) for x in block_freq],
        "batch_max_steps": batch_max,
        "active_non_readout_flops": flops["non_readout_flops"],
        "active_total_flops": flops["total_flops"],
        "kv_mismatch_max_diff": max_kv_drift,
    }
    if base_token_nll is not None and len(base_token_nll) == len(ex_flat):
        res["spearman_steps_vs_base_nll"] = spearman_corr(ex_flat.astype(np.float64), base_token_nll)
    return res


@torch.no_grad()
def compute_majority_path_on_chunks(
    model: Gemma4AdaptiveTail,
    chunks: np.ndarray,
    batch_size: int,
    device: torch.device,
    halt_q: float = 0.5,
    use_amp: bool = False,
) -> List[int]:
    """Compute step-wise modal block path strictly on the TUNING split (zero eval leakage!)."""
    model.eval()
    S, M = model.max_steps, model.n_blocks
    counts = np.zeros((S, M), dtype=np.int64)
    amp_ctx = (
        torch.amp.autocast(device.type, dtype=torch.bfloat16)
        if (use_amp and device.type == "cuda")
        else torch.no_grad()
    )
    for start in range(0, len(chunks), batch_size):
        ids = torch.tensor(chunks[start:start + batch_size, :-1], dtype=torch.long, device=device)
        with amp_ctx:
            out = model(ids, hard_halt=True, sparse_exec=True, halt_q=halt_q, return_step_states=False)
        es = out["exit_steps"].cpu().numpy()
        bc = out["block_choices"].cpu().numpy()
        for s in range(S):
            act = bc[es >= s, s]
            if act.size > 0:
                counts[s] += np.bincount(act, minlength=M)
    return [int(counts[s].argmax()) if counts[s].sum() > 0 else min(s, M - 1) for s in range(S)]


@torch.no_grad()
def eval_decode_latency(
    model: Gemma4AdaptiveTail,
    prompts: np.ndarray,
    max_new_tokens: int,
    device: torch.device,
    *,
    halt_q: float = 0.5,
    batch_sizes: Sequence[int] = (1,),
) -> Dict[str, object]:
    """Measure real wall-clock autoregressive decode speed with dead prompt-token skipping on all arms."""
    model.eval()
    out_lat: Dict[str, object] = {}
    for bsz in batch_sizes:
        n_batches = max(1, len(prompts) // bsz)
        # Warm-up
        w_ids = torch.tensor(prompts[:bsz], dtype=torch.long, device=device)
        _ = model.generate_greedy(w_ids, max_new_tokens=min(4, max_new_tokens), halt_q=halt_q, sparse_exec=True)
        _sync(device)

        t0 = time.perf_counter()
        tot_toks = 0
        steps_acc = []
        for bi in range(n_batches):
            p_ids = torch.tensor(prompts[bi * bsz:(bi + 1) * bsz], dtype=torch.long, device=device)
            g = model.generate_greedy(p_ids, max_new_tokens=max_new_tokens, halt_q=halt_q, sparse_exec=True)
            tot_toks += int(g["generated_ids"].numel())
            steps_acc.append(float(g["mean_gen_steps"]))
        _sync(device)
        elapsed = time.perf_counter() - t0
        out_lat[f"B{bsz}"] = {
            "ms_per_tok": round(1000.0 * elapsed / max(1, tot_toks), 3),
            "toks_per_sec": round(tot_toks / max(elapsed, 1e-9), 2),
            "mean_gen_steps": round(float(np.mean(steps_acc)), 3),
            "n_tokens": tot_toks,
        }
    return out_lat


# ------------------------------------------------------------------ main training loop
def run_experiment(args: argparse.Namespace) -> Dict[str, object]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    os.makedirs(args.out, exist_ok=True)
    use_amp = (device.type == "cuda") and (args.dtype == "bfloat16")

    # 1. Load model & data
    if args.tiny_test:
        from callable_blocks.test_gemma4_tail import make_tiny_gemma4
        base_dt = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
        base_model = make_tiny_gemma4(seed=args.seed, dtype=base_dt, attn_impl="sdpa").to(device)
        tr_chunks, tu_chunks, ev_chunks = build_tiny_splits(
            n_train_chunks=max(args.steps * args.batch, 32),
            n_tune_chunks=args.tune_chunks,
            n_eval_chunks=args.eval_chunks,
            seq_len=args.seq_len,
            vocab_size=int(base_model.config.vocab_size),
            seed=args.data_seed,
        )
    else:
        from transformers import AutoTokenizer
        dt_map = {"bfloat16": torch.bfloat16, "float32": torch.float32}
        tok = AutoTokenizer.from_pretrained(args.model)
        base_model = load_gemma4_text_causal_lm(
            args.model, dtype=dt_map[args.dtype], attn_implementation="sdpa",
        ).to(device)
        tr_chunks, tu_chunks, ev_chunks = build_text_splits(
            tok,
            n_train_chunks=args.train_chunks,
            n_tune_chunks=args.tune_chunks,
            n_eval_chunks=args.eval_chunks,
            seq_len=args.seq_len,
            gsm8k_frac=args.gsm8k_frac,
            cache_path=args.data_cache or None,
        )

    model_info = inspect_gemma4_model(base_model)
    if args.n_blocks > 0:
        n_blocks = args.n_blocks
    else:
        n_kv = int(model_info["num_kv_shared_layers"])
        for cand in (5, 6, 4, 3, 2):
            if n_kv % cand == 0 and n_kv // cand >= 2:
                n_blocks = cand
                break
        else:
            n_blocks = max(2, n_kv)
    max_steps = args.max_steps if args.max_steps > 0 else n_blocks

    # Map deepsup_delta -> tail_halt trained purely in Stage-1 deep_supervision mode!
    eff_arm = "tail_halt" if args.arm == "deepsup_delta" else args.arm
    tcfg = TailConfig(
        arm=eff_arm,
        n_blocks=n_blocks,
        max_steps=max_steps,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        use_exit_ada=not args.no_exit_ada,
        exit_proj_rank=(min(args.exit_proj_rank, 16) if args.tiny_test else args.exit_proj_rank),
        router_init_kappa=args.router_init_kappa,
    )
    model = Gemma4AdaptiveTail(base_model, tcfg).to(device)
    params_info = count_params_breakdown(model)

    # Collect unmodified base-model per-token & per-chunk eval NLL (for Spearman correlation & pure-KL upper anchor)
    base_token_nll = None
    base_eval_chunk_nlls: Optional[List[float]] = None
    if args.arm != "uniform_trunc":
        model.eval()
        with torch.no_grad():
            nlls_b = []
            chunk_nlls_b: List[float] = []
            for start in range(0, len(ev_chunks), args.eval_batch):
                ids = torch.tensor(ev_chunks[start:start + args.eval_batch], dtype=torch.long, device=device)
                out_b = model(ids[:, :-1], hard_halt=True, sparse_exec=True, halt_q=0.5, return_step_states=False)
                lg = out_b["logits"].float()
                B_b, T_b = ids.shape[0], ids.shape[1] - 1
                tn = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), ids[:, 1:].reshape(-1), reduction="none").view(B_b, T_b)
                for bi in range(B_b):
                    chunk_nlls_b.append(float(tn[bi].mean().item()))
                nlls_b.append(tn.reshape(-1).cpu().numpy())
            base_token_nll = np.concatenate(nlls_b, axis=0)
            base_eval_chunk_nlls = chunk_nlls_b

    # 2. Setup optimizer + optional resume
    opt = build_optimizer(model, lora_lr=args.lora_lr, head_lr=args.head_lr, weight_decay=args.weight_decay)
    state_path = os.path.join(args.out, "train_state.pt")
    adapter_path = os.path.join(args.out, "adapter_state.pt")

    start_step = 0
    step_logs: List[Dict[str, object]] = []
    elapsed_prev = 0.0
    rng_tr = np.random.default_rng(args.seed + 12345)
    if args.resume and os.path.exists(state_path) and os.path.exists(adapter_path):
        load_trainable_state_dict(model, torch.load(adapter_path, map_location=device, weights_only=True))
        st_ckpt = torch.load(state_path, map_location=device, weights_only=False)
        opt.load_state_dict(st_ckpt["optimizer"])
        start_step = int(st_ckpt["step"]) + 1
        step_logs = list(st_ckpt.get("step_logs", []))
        elapsed_prev = float(st_ckpt.get("elapsed_seconds", 0.0))
        if "rng_state" in st_ckpt:
            rng_tr.bit_generator.state = st_ckpt["rng_state"]
        print(f"[Resume] Loaded step {start_step - 1} from {args.out}", flush=True)

    # 3. Honest training FLOPs/token (separating 3x student fwd+bwd, 1x ckpt readout recompute, 1x teacher tail, 2x teacher readout)
    n_readouts_train = max_steps if eff_arm in ("tail_halt", "callable_tail") else 1
    train_flops_step = estimate_gemma4_tail_flops_per_token(
        model,
        seq_len=args.seq_len - 1,
        mean_tail_steps=float(max_steps),
        mode="prefill",
        route_mode=args.route_mode,
        n_readouts=n_readouts_train,
    )
    # Base student fwd+bwd (3x) + 1x checkpointed readout recomputation for adaptive / distilled arms
    student_total_per_tok = 3.0 * float(train_flops_step["total_flops"])
    if eff_arm in ("tail_halt", "callable_tail") or args.distill_alpha > 0.0:
        student_total_per_tok += float(train_flops_step["readout_flops"])
    if args.distill_alpha > 0.0:
        teacher_flops = estimate_gemma4_tail_flops_per_token(
            model,
            seq_len=args.seq_len - 1,
            mean_tail_steps=float(model.n_blocks),
            mode="prefill",
            include_lora=False,
            n_readouts=1,
        )
        # Prelude is shared; teacher tail runs once (no_grad), teacher readout runs 2x (fwd + ckpt bwd recompute)
        t_extra_total = float(teacher_flops["tail_flops"]) + 2.0 * float(teacher_flops["readout_flops"])
        train_flops_step["teacher_extra_fwd_flops"] = float(teacher_flops["tail_flops"] + teacher_flops["readout_flops"])
        train_flops_step["teacher_extra_total_flops"] = t_extra_total
        train_flops_step["train_total_flops_per_tok"] = float(student_total_per_tok + t_extra_total)
    else:
        train_flops_step["train_total_flops_per_tok"] = float(student_total_per_tok)

    # 4. Training loop (gradient accumulation + atomic periodic checkpoints)
    t0 = time.time()
    warmup_steps = max(5, int(args.warmup_frac * args.steps))
    s1_steps = int(args.stage1_frac * args.steps)
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    model.train()
    for step in range(start_step, args.steps):
        lr_scale = cosine_factor(step, args.steps, warmup_steps)
        opt.param_groups[0]["lr"] = args.lora_lr * lr_scale
        if len(opt.param_groups) > 1:
            opt.param_groups[1]["lr"] = args.head_lr * lr_scale

        if args.arm == "deepsup_delta":
            halt_stage, deep_sup = False, True
        elif eff_arm in ("tail_halt", "callable_tail"):
            halt_stage = step >= s1_steps
            deep_sup = not halt_stage
        else:
            halt_stage, deep_sup = False, False

        opt.zero_grad(set_to_none=True)
        loss_acc, ce_acc, st_acc = 0.0, 0.0, 0.0

        for _ga in range(args.grad_accum):
            idx = rng_tr.integers(0, len(tr_chunks), size=args.batch)
            ids = torch.tensor(tr_chunks[idx], dtype=torch.long, device=device)
            inp, tgt = ids[:, :-1], ids[:, 1:]
            amp_ctx = (
                torch.amp.autocast(device.type, dtype=torch.bfloat16)
                if use_amp
                else torch.enable_grad()
            )
            with amp_ctx:
                use_distill = args.distill_alpha > 0.0
                out = model(
                    inp,
                    route_mode=args.route_mode,
                    rival_mode=args.rival_mode,
                    tau=args.router_tau,
                    hard_halt=False,
                    sparse_exec=True,
                    compute_exit_logits=(eff_arm in ("lora_control", "uniform_trunc") and not use_distill),
                    return_step_states=True,
                    return_prelude_ctx=use_distill,
                )
                teacher_h = (
                    model.compute_teacher_hidden(inp, prelude_ctx=out["prelude_ctx"])
                    if use_distill
                    else None
                )
                losses = memory_safe_stop_loss(
                    model,
                    out,
                    tgt,
                    halt_stage=halt_stage,
                    deep_supervision=deep_sup,
                    stage1_ds_weight=args.stage1_ds_weight,
                    aux_ds_weight=args.aux_ds_weight,
                    step_penalty=args.step_penalty,
                    kl_weight=args.kl_weight,
                    lb_weight=args.lb_weight,
                    target_mean_steps=args.target_mean_steps,
                    token_chunk_size=args.token_chunk_size,
                    checkpoint_readout=True,
                    teacher_h=teacher_h,
                    distill_alpha=args.distill_alpha,
                    distill_temp=args.distill_temp,
                )
                scaled_loss = losses["loss"] / args.grad_accum
            scaled_loss.backward()
            loss_acc += float(losses["loss"].item()) / args.grad_accum
            ce_acc += float(losses["ce"].item()) / args.grad_accum
            st_acc += float(losses["expected_steps"].item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
        opt.step()

        if (step % args.log_every == 0) or (step == args.steps - 1):
            rec = {
                "step": step,
                "loss": round(loss_acc, 5),
                "ce": round(ce_acc, 5),
                "expected_steps": round(st_acc, 4),
                "halt_stage": halt_stage,
                "elapsed_sec": round(elapsed_prev + (time.time() - t0), 2),
            }
            step_logs.append(rec)
            print(json.dumps(rec), flush=True)

        if args.save_every > 0 and ((step + 1) % args.save_every == 0 or step == args.steps - 1):
            atomic_torch_save(trainable_state_dict(model), adapter_path)
            atomic_torch_save(
                {
                    "step": step,
                    "optimizer": opt.state_dict(),
                    "step_logs": step_logs,
                    "elapsed_seconds": elapsed_prev + (time.time() - t0),
                    "rng_state": rng_tr.bit_generator.state,
                },
                state_path,
            )

    total_train_sec = elapsed_prev + (time.time() - t0)

    # 5. Tuning-split calibration & Held-out Pareto + Controls Evaluation
    eval_summary: Dict[str, object] = {}
    if args.arm == "deepsup_delta":
        taus = [float(x) for x in args.delta_taus.split(",") if x.strip()]
        tune_curve = {}
        eval_curve = {}
        for tau_val in taus:
            tk = f"tau_{tau_val:g}"
            tune_curve[tk] = score_chunks(model, tu_chunks, args.eval_batch, device, delta_tau=tau_val, use_amp=use_amp)
            eval_curve[tk] = score_chunks(
                model, ev_chunks, args.eval_batch, device, delta_tau=tau_val,
                base_token_nll=base_token_nll, use_amp=use_amp,
            )
        eval_summary["tune_delta_curve"] = tune_curve
        eval_summary["eval_delta_curve"] = eval_curve
        best_tk = min(tune_curve, key=lambda k: float(tune_curve[k]["nll"]))
        eval_summary["primary"] = eval_curve[best_tk]
        eval_summary["selected_tau"] = best_tk
    elif eff_arm in ("tail_halt", "callable_tail"):
        qs = [float(x) for x in args.eval_halt_qs.split(",") if x.strip()]
        tune_q_curve = {}
        eval_q_curve = {}
        for q_val in qs:
            qk = f"q_{q_val:g}"
            tune_q_curve[qk] = score_chunks(model, tu_chunks, args.eval_batch, device, halt_q=q_val, use_amp=use_amp)
            eval_q_curve[qk] = score_chunks(
                model, ev_chunks, args.eval_batch, device, halt_q=q_val,
                base_token_nll=base_token_nll, use_amp=use_amp,
            )
        eval_summary["tune_q_curve"] = tune_q_curve
        eval_summary["eval_q_curve"] = eval_q_curve
        eval_summary["primary"] = eval_q_curve.get("q_0.5", eval_q_curve[list(eval_q_curve.keys())[0]])

        # Causal controls at halt_q=0.5 (majority_path derived strictly on TUNING split!)
        controls: Dict[str, object] = {}
        controls["shuffled_exits"] = score_chunks(
            model, ev_chunks, args.eval_batch, device, halt_q=0.5, shuffle_exits=True, use_amp=use_amp
        )
        if eff_arm == "callable_tail":
            maj_path = compute_majority_path_on_chunks(model, tu_chunks, args.eval_batch, device, halt_q=0.5, use_amp=use_amp)
            controls["tuning_majority_path"] = maj_path
            controls["majority_path"] = score_chunks(
                model, ev_chunks, args.eval_batch, device, halt_q=0.5,
                eval_mode="majority_path", majority_path=maj_path, use_amp=use_amp,
            )
            controls["shuffled_blocks"] = score_chunks(
                model, ev_chunks, args.eval_batch, device, halt_q=0.5,
                eval_mode="shuffled_blocks", use_amp=use_amp,
            )
        eval_summary["controls"] = controls
    else:
        eval_summary["tune"] = score_chunks(model, tu_chunks, args.eval_batch, device, use_amp=use_amp)
        eval_summary["primary"] = score_chunks(
            model, ev_chunks, args.eval_batch, device, base_token_nll=base_token_nll, use_amp=use_amp
        )

    # 6. Real autoregressive decode latency benchmark (unmerged AND merged LoRA + merged NLL parity check!)
    prompt_len = min(args.decode_prompt_len, ev_chunks.shape[1] - 1)
    prompts = ev_chunks[:args.decode_n_prompts, :prompt_len]
    bszs = [int(x) for x in args.decode_batch_sizes.split(",") if x.strip()]
    decode_lat = eval_decode_latency(model, prompts, args.decode_new_tokens, device, halt_q=0.5, batch_sizes=bszs)
    decode_lat_merged = None
    merged_nll_parity = None
    if model.iter_lora_modules():
        model.merge_lora_weights(keep_orig=False, unwrap=True)
        # Verify held-out NLL parity after bfloat16 LoRA merge (checks for silent bf16 quantization drift!)
        if args.arm != "deepsup_delta":
            m_ev = score_chunks(model, ev_chunks, args.eval_batch, device, halt_q=0.5, use_amp=use_amp)
            merged_nll_parity = {
                "merged_nll": float(m_ev["nll"]),
                "unmerged_nll": float(eval_summary["primary"]["nll"]),
                "nll_diff": float(m_ev["nll"] - eval_summary["primary"]["nll"]),
                "merged_mean_steps": float(m_ev["mean_steps"]),
                "unmerged_mean_steps": float(eval_summary["primary"]["mean_steps"]),
            }
        decode_lat_merged = eval_decode_latency(model, prompts, args.decode_new_tokens, device, halt_q=0.5, batch_sizes=bszs)

    if base_eval_chunk_nlls is not None:
        eval_summary["base_unmodified"] = {
            "nll": float(np.mean(base_eval_chunk_nlls)),
            "chunk_nlls": base_eval_chunk_nlls,
            "mean_steps": float(model.n_blocks),
        }

    payload = {
        "git_head": git_head(),
        "device": str(device),
        "args": vars(args),
        "tail_config": asdict(tcfg),
        "model_info": model_info,
        "params": params_info,
        "train_fwd_flops_per_tok": train_flops_step,
        "total_train_tokens": int(args.steps * args.batch * args.grad_accum * (args.seq_len - 1)),
        "total_train_seconds": round(total_train_sec, 2),
        "step_logs": step_logs,
        "eval": eval_summary,
        "merged_nll_parity": merged_nll_parity,
        "decode_latency": decode_lat,
        "decode_latency_merged": decode_lat_merged,
    }
    atomic_json_dump(payload, os.path.join(args.out, "results.json"))
    print(
        f"[DONE] arm={args.arm} nll={eval_summary['primary']['nll']:.4f} "
        f"steps={eval_summary['primary']['mean_steps']:.2f} "
        f"B1_dec={decode_lat.get('B1', {}).get('ms_per_tok', -1)}ms/tok -> {args.out}/results.json",
        flush=True,
    )
    return payload


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="google/gemma-4-E2B")
    p.add_argument("--tiny_test", action="store_true", help="Use tiny synthetic CPU Gemma4ForCausalLM (zero downloads)")
    p.add_argument("--arm", choices=["lora_control", "uniform_trunc", "deepsup_delta", "tail_halt", "callable_tail"], required=True)
    p.add_argument("--n_blocks", type=int, default=0, help="0 -> auto (5 for E2B, 3 for tiny_test)")
    p.add_argument("--max_steps", type=int, default=0, help="0 -> n_blocks (for uniform_trunc, set fixed k < n_blocks)")
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--lora_alpha", type=float, default=32.0)
    p.add_argument("--lora_dropout", type=float, default=0.0)
    p.add_argument("--no_exit_ada", action="store_true")
    p.add_argument("--exit_proj_rank", type=int, default=256)
    p.add_argument("--router_init_kappa", type=float, default=2.0)
    p.add_argument("--route_mode", choices=["top1_pair", "top1_full"], default="top1_pair")
    p.add_argument("--rival_mode", choices=["sample", "runner_up"], default="sample")
    p.add_argument("--router_tau", type=float, default=1.0)
    p.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    p.add_argument("--device", type=str, default="auto")

    # Optimization & schedule
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--seq_len", type=int, default=1024)
    p.add_argument("--lora_lr", type=float, default=2e-4)
    p.add_argument("--head_lr", type=float, default=2e-3)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--warmup_frac", type=float, default=0.08)
    p.add_argument("--stage1_frac", type=float, default=0.45)
    p.add_argument("--stage1_ds_weight", type=float, default=0.50)
    p.add_argument("--aux_ds_weight", type=float, default=0.10)
    p.add_argument("--step_penalty", type=float, default=0.15)
    p.add_argument("--kl_weight", type=float, default=0.01)
    p.add_argument("--lb_weight", type=float, default=0.0)
    p.add_argument("--target_mean_steps", type=float, default=3.0)
    p.add_argument("--token_chunk_size", type=int, default=256)
    p.add_argument("--distill_alpha", type=float, default=0.0, help="Weight on frozen full-depth teacher KL (0=pure CE, 1=pure self-distill KL)")
    p.add_argument("--distill_temp", type=float, default=1.0, help="Distillation temperature T")

    # Data & eval
    p.add_argument("--train_chunks", type=int, default=16384)
    p.add_argument("--tune_chunks", type=int, default=128)
    p.add_argument("--eval_chunks", type=int, default=256)
    p.add_argument("--gsm8k_frac", type=float, default=0.25)
    p.add_argument("--data_cache", type=str, default="")
    p.add_argument("--eval_batch", type=int, default=4)
    p.add_argument("--eval_halt_qs", type=str, default="0.2,0.35,0.5,0.7,0.85")
    p.add_argument("--delta_taus", type=str, default="0.05,0.1,0.2,0.35,0.5")
    p.add_argument("--decode_n_prompts", type=int, default=8)
    p.add_argument("--decode_prompt_len", type=int, default=64)
    p.add_argument("--decode_new_tokens", type=int, default=32)
    p.add_argument("--decode_batch_sizes", type=str, default="1")

    # Provenance & resume
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data_seed", type=int, default=0)
    p.add_argument("--log_every", type=int, default=25)
    p.add_argument("--save_every", type=int, default=100)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out", type=str, required=True)
    return p.parse_args(argv)


if __name__ == "__main__":
    run_experiment(parse_args())
