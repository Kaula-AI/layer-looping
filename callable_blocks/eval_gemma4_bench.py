"""E16b (Paper 2 Stage C): Paired Downstream Benchmarks (MC + GSM8K Generation) for Gemma-4 KV-Shared Tail.

Evaluates unmodified base Gemma-4 or any trained `adapter_state.pt` checkpoint from `train_gemma4_tail.py`:
  1. Multiple-choice tasks (`arc_challenge`, `mmlu`, `hellaswag`, `arc_easy`, `winogrande`):
     - Reuses `bench.load_task` for identical prompts and `acc` / `acc_norm` scoring.
     - Uses `active_positions_mask` so dead prompt tokens skip the tail for ALL arms (baseline honesty!).
     - Writes per-item JSONL for exact paired bootstrap CIs and McNemar tests.
  2. GSM8K autoregressive greedy generation (4-shot, `max_new_tokens=256`):
     - Uses `Gemma4AdaptiveTail.generate_greedy` (`DynamicCache` Prelude + true sparse early-exit tail).
     - Measures exact-match accuracy, mean tail steps/token, and real `B=1` wall-clock `ms/tok` & `tok/s`.
  3. Paired comparison utility (`--compare` mode) reporting Δ, 95% item-bootstrap CI, exact McNemar p,
     active layers/token, and decode speedup.
"""
import argparse
import json
import os
import re
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from callable_blocks.gemma4_tail import (  # noqa: E402
    Gemma4AdaptiveTail,
    TailConfig,
    estimate_gemma4_tail_flops_per_token,
    load_gemma4_text_causal_lm,
)
from callable_blocks.train_gemma4_tail import (  # noqa: E402
    atomic_json_dump,
    compute_hidden_delta_exits,
    load_trainable_state_dict,
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def extract_gsm8k_num(text: str) -> Optional[float]:
    m = re.search(r"####\s*(-?[\d,]*\.?\d+)", text)
    if m:
        s = m.group(1)
    else:
        nums = re.findall(r"-?[\d,]*\.?\d+", text)
        if not nums:
            return None
        s = nums[-1]
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def paired_mc_compare(
    rows_a: Sequence[Dict[str, object]],
    rows_b: Sequence[Dict[str, object]],
    metric: str = "acc_norm",
    n_boot: int = 10000,
    seed: int = 0,
) -> Dict[str, object]:
    """Paired item-level bootstrap CI and exact McNemar p-value for A minus B."""
    assert len(rows_a) == len(rows_b) and len(rows_a) > 0
    ra = np.array([int(r[metric]) for r in rows_a], dtype=np.float64)
    rb = np.array([int(r[metric]) for r in rows_b], dtype=np.float64)
    diff = ra - rb
    boot = np.random.default_rng(seed).integers(0, len(diff), size=(n_boot, len(diff)))
    lo, hi = np.percentile(diff[boot].mean(axis=1), [2.5, 97.5])
    n01 = int(((ra == 1) & (rb == 0)).sum())
    n10 = int(((ra == 0) & (rb == 1)).sum())
    pval = float(binomtest(n01, n01 + n10, 0.5).pvalue) if (n01 + n10) > 0 else 1.0
    return {
        "n": int(len(diff)),
        "acc_a": float(ra.mean()),
        "acc_b": float(rb.mean()),
        "diff_a_minus_b": float(diff.mean()),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "n_a_only": n01,
        "n_b_only": n10,
        "mcnemar_p": pval,
    }


@torch.no_grad()
def score_continuation(
    model: Gemma4AdaptiveTail,
    ctx_ids: List[int],
    cont_ids: List[int],
    device: torch.device,
    *,
    halt_q: float = 0.5,
    eval_mode: str = "normal",
    majority_path: Optional[List[int]] = None,
    delta_tau: Optional[float] = None,
    use_amp: bool = False,
) -> Tuple[float, float]:
    """Exact log-likelihood of `cont_ids` given `ctx_ids` + mean tail steps per continuation token.

    Only the positions predicting `cont_ids` (`len(ctx_ids)-1 .. len(full)-2`) enter the tail
    (`active_positions_mask`), skipping dead prompt tokens identically for all arms.
    """
    full = ctx_ids + cont_ids
    ids = torch.tensor([full[:-1]], dtype=torch.long, device=device)  # (1, T)
    tgt = torch.tensor(cont_ids, dtype=torch.long, device=device)     # (K,)
    T = ids.shape[1]
    K = len(cont_ids)
    start_pos = T - K  # positions start_pos .. T-1 predict cont_ids[0 .. K-1]

    pos_mask = torch.zeros((1, T), dtype=torch.bool, device=device)
    pos_mask[0, start_pos:] = True

    amp_ctx = (
        torch.amp.autocast(device.type, dtype=torch.bfloat16)
        if (use_amp and device.type == "cuda")
        else torch.no_grad()
    )
    with amp_ctx:
        if delta_tau is not None:
            ctx_p = model._run_prelude(ids, use_cache=False)
            o_all = model(ids, hard_halt=False, sparse_exec=False, return_step_states=True)
            ex = compute_hidden_delta_exits(o_all["step_states"], ctx_p["h0"], tau=delta_tau)
            out = model(
                ids, hard_halt=True, sparse_exec=True,
                fixed_exit_steps=ex, active_positions_mask=pos_mask, return_step_states=False,
            )
        else:
            out = model(
                ids, hard_halt=True, sparse_exec=True, halt_q=halt_q,
                eval_mode=eval_mode, majority_path=majority_path,
                active_positions_mask=pos_mask, return_step_states=False,
            )

    logits = out["logits"][0, start_pos:, :].float()  # (K, V)
    log_probs = F.log_softmax(logits, dim=-1)
    tok_lp = log_probs[torch.arange(K, device=device), tgt]
    total_lp = float(tok_lp.sum().item())
    mean_tail_steps = float((out["exit_steps"][0, start_pos:] + 1).float().mean().item())
    return total_lp, mean_tail_steps


@torch.no_grad()
def eval_mc_items(
    model: Gemma4AdaptiveTail,
    encode_fn,
    items: Sequence[Tuple[object, List[str], int]],
    device: torch.device,
    *,
    halt_q: float = 0.5,
    eval_mode: str = "normal",
    majority_path: Optional[List[int]] = None,
    delta_tau: Optional[float] = None,
    use_amp: bool = False,
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    """Score multiple-choice items formatted as (ctx_or_ctxs, [continuations], gold_idx)."""
    model.eval()
    rows: List[Dict[str, object]] = []
    t0 = time.perf_counter()

    for idx, (ctx, conts, gold) in enumerate(items):
        lps, lp_norms, steps_opts = [], [], []
        for c_i, cont in enumerate(conts):
            c_str = ctx[c_i] if isinstance(ctx, list) else ctx
            ctx_ids = encode_fn(c_str, add_bos=True)
            cont_ids = encode_fn(cont, add_bos=False)
            if not cont_ids:
                cont_ids = [ctx_ids[-1]]
            lp, mst = score_continuation(
                model, ctx_ids, cont_ids, device,
                halt_q=halt_q, eval_mode=eval_mode, majority_path=majority_path,
                delta_tau=delta_tau, use_amp=use_amp,
            )
            lps.append(lp)
            lp_norms.append(lp / max(1, len(cont.encode("utf-8"))))
            steps_opts.append(mst)

        pred = int(np.argmax(lps))
        pred_norm = int(np.argmax(lp_norms))
        mean_st = float(np.mean(steps_opts))
        total_layers = model.first_kv_shared + mean_st * model.layers_per_block
        rows.append({
            "idx": idx,
            "gold": int(gold),
            "pred": pred,
            "pred_norm": pred_norm,
            "acc": int(pred == gold),
            "acc_norm": int(pred_norm == gold),
            "mean_tail_steps": round(mean_st, 4),
            "layers_per_answer_token": round(total_layers, 3),
        })

    _sync(device)
    elapsed = time.perf_counter() - t0
    accs = [r["acc"] for r in rows]
    acc_ns = [r["acc_norm"] for r in rows]
    m_st = float(np.mean([r["mean_tail_steps"] for r in rows]))
    m_lay = float(np.mean([r["layers_per_answer_token"] for r in rows]))
    flops = estimate_gemma4_tail_flops_per_token(model, seq_len=256, mean_tail_steps=m_st, mode="prefill")
    summary = {
        "n": len(rows),
        "acc": float(np.mean(accs)),
        "acc_norm": float(np.mean(acc_ns)),
        "mean_tail_steps": round(m_st, 4),
        "layers_per_answer_token": round(m_lay, 3),
        "active_non_readout_flops": flops["non_readout_flops"],
        "elapsed_seconds": round(elapsed, 2),
    }
    return summary, rows


@torch.no_grad()
def eval_gsm8k_generation(
    model: Gemma4AdaptiveTail,
    tokenizer,
    problems: Sequence[Tuple[str, float]],  # (prompt_text, gold_number)
    device: torch.device,
    *,
    max_new_tokens: int = 256,
    halt_q: float = 0.5,
    eval_mode: str = "normal",
    majority_path: Optional[List[int]] = None,
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    """Greedy B=1 autoregressive generation on GSM8K with real wall-clock timing."""
    model.eval()
    eos_id = getattr(tokenizer, "eos_token_id", None)
    rows: List[Dict[str, object]] = []

    # Warm-up 1 short decode
    if problems:
        w_ids = torch.tensor([tokenizer.encode(problems[0][0])], dtype=torch.long, device=device)
        _ = model.generate_greedy(w_ids, max_new_tokens=4, halt_q=halt_q, sparse_exec=True,
                                  eval_mode=eval_mode, majority_path=majority_path)
        _sync(device)

    def _gsm8k_stop(gen_id_buf: List[int]) -> bool:
        tail_txt = tokenizer.decode(gen_id_buf[-24:], skip_special_tokens=True)
        return ("\n\nQuestion:" in tail_txt) or ("\nQuestion:" in tail_txt)

    total_sec = 0.0
    total_prefill_sec = 0.0
    total_decode_sec = 0.0
    total_toks = 0
    total_decode_toks = 0
    total_weighted_steps = 0.0
    for idx, (prompt, gold_num) in enumerate(problems):
        ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
        _sync(device)
        t0 = time.perf_counter()
        gen = model.generate_greedy(
            ids, max_new_tokens=max_new_tokens, eos_token_id=eos_id,
            halt_q=halt_q, sparse_exec=True, eval_mode=eval_mode, majority_path=majority_path,
            stop_fn=_gsm8k_stop, stop_check_every=4,
        )
        _sync(device)
        dt = time.perf_counter() - t0

        gen_ids = gen["generated_ids"][0].tolist()
        text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        # Cut off at next few-shot question if model continues past answer
        if "\n\nQuestion:" in text:
            text = text.split("\n\nQuestion:")[0]
        pred_num = extract_gsm8k_num(text)
        correct = int(pred_num is not None and abs(pred_num - gold_num) < 1e-4)
        n_tok = len(gen_ids)
        pf_s = float(gen.get("prefill_seconds", 0.0))
        dec_s = float(gen.get("decode_seconds", dt))
        total_sec += dt
        total_prefill_sec += pf_s
        total_decode_sec += dec_s
        total_toks += n_tok
        total_decode_toks += max(0, n_tok - 1)
        m_st = float(gen["mean_gen_steps"])
        total_weighted_steps += m_st * n_tok
        rows.append({
            "idx": idx,
            "gold": gold_num,
            "pred": pred_num,
            "acc": correct,
            "acc_norm": correct,
            "n_gen_tokens": n_tok,
            "mean_tail_steps": round(m_st, 4),
            "layers_per_gen_token": round(model.first_kv_shared + m_st * model.layers_per_block, 3),
            "prefill_sec": round(pf_s, 4),
            "decode_sec": round(dec_s, 4),
            "elapsed_sec": round(dt, 4),
        })

    m_st_tok = float(total_weighted_steps / max(1, total_toks))
    m_st_prob = float(np.mean([r["mean_tail_steps"] for r in rows])) if rows else 0.0
    summary = {
        "n": len(rows),
        "acc": float(np.mean([r["acc"] for r in rows])) if rows else 0.0,
        "mean_tail_steps": round(m_st_tok, 4),
        "mean_tail_steps_unweighted": round(m_st_prob, 4),
        "layers_per_gen_token": round(model.first_kv_shared + m_st_tok * model.layers_per_block, 3),
        "total_gen_tokens": total_toks,
        "b1_decode_ms_per_tok": round(1000.0 * total_sec / max(1, total_toks), 3),
        "b1_pure_decode_ms_per_tok": round(1000.0 * total_decode_sec / max(1, total_decode_toks), 3),
        "b1_prefill_ms_per_prob": round(1000.0 * total_prefill_sec / max(1, len(rows)), 2),
        "b1_decode_toks_per_sec": round(total_toks / max(total_sec, 1e-9), 2),
        "b1_pure_decode_toks_per_sec": round(total_decode_toks / max(total_decode_sec, 1e-9), 2),
        "elapsed_seconds": round(total_sec, 2),
    }
    return summary, rows


def build_gsm8k_4shot_problems(n: int = 250, seed: int = 0) -> List[Tuple[str, float]]:
    from datasets import load_dataset
    tr = load_dataset("openai/gsm8k", "main", split="train")
    te = load_dataset("openai/gsm8k", "main", split="test")
    shots = "".join(f"Question: {tr[i]['question']}\nAnswer: {tr[i]['answer']}\n\n" for i in range(4))
    idx = np.random.default_rng(seed).permutation(len(te))[:n] if n < len(te) else np.arange(len(te))
    out = []
    for i in sorted(idx):
        r = te[int(i)]
        gold = extract_gsm8k_num(r["answer"])
        assert gold is not None
        out.append((f"{shots}Question: {r['question']}\nAnswer:", gold))
    return out


def run_benchmark(args: argparse.Namespace) -> Dict[str, object]:
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)
    use_amp = (device.type == "cuda") and (args.dtype == "bfloat16")

    # Load model (either tiny_test or real Gemma-4 checkpoint + optional trained adapter_dir)
    majority_path = None
    if args.tiny_test:
        from callable_blocks.test_gemma4_tail import make_tiny_gemma4
        base_dt = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
        base_model = make_tiny_gemma4(seed=0, dtype=base_dt, attn_impl="sdpa").to(device)
        V = int(base_model.config.vocab_size)

        class _TinyTok:
            eos_token_id = 1
            def encode(self, s, add_special_tokens=True):
                ids = [2 + (ord(c) % (V - 3)) for c in s[:12]] or [2]
                return ([0] + ids) if add_special_tokens else ids
            def decode(self, ids, skip_special_tokens=True):
                return f"#### {sum(ids) % 10}"

        tok = _TinyTok()
        encode_fn = lambda s, add_bos=True: tok.encode(s, add_special_tokens=add_bos)
    else:
        from transformers import AutoTokenizer
        dt_map = {"bfloat16": torch.bfloat16, "float32": torch.float32}
        tok = AutoTokenizer.from_pretrained(args.model)
        base_model = load_gemma4_text_causal_lm(
            args.model, dtype=dt_map[args.dtype], attn_implementation="sdpa",
        ).to(device)
        encode_fn = lambda s, add_bos=True: tok.encode(s, add_special_tokens=add_bos)

    if args.adapter_dir:
        meta = json.load(open(os.path.join(args.adapter_dir, "results.json")))
        tcfg = TailConfig(**meta["tail_config"])
        model = Gemma4AdaptiveTail(base_model, tcfg).to(device)
        state = torch.load(os.path.join(args.adapter_dir, "adapter_state.pt"), map_location=device, weights_only=True)
        load_trainable_state_dict(model, state)
        if args.merge_lora:
            n_merged = model.merge_lora_weights(keep_orig=False, unwrap=True)
            print(f"[BENCH] Merged & unwrapped {n_merged} LoRA modules into frozen tail weights for zero-overhead decode", flush=True)
        if args.eval_mode == "majority_path":
            majority_path = meta.get("eval", {}).get("controls", {}).get("tuning_majority_path")
            if majority_path is None:
                raise ValueError("tuning_majority_path not found in adapter_dir/results.json")
    else:
        if args.n_blocks > 0:
            n_blocks = args.n_blocks
        else:
            t_cfg_obj = getattr(base_model.config, "text_config", base_model.config)
            n_kv = int(getattr(t_cfg_obj, "num_kv_shared_layers", 20))
            for cand in (5, 6, 4, 3, 2):
                if n_kv % cand == 0 and n_kv // cand >= 2:
                    n_blocks = cand
                    break
            else:
                n_blocks = max(2, n_kv)
        tcfg = TailConfig(arm="lora_control", n_blocks=n_blocks, max_steps=n_blocks, lora_rank=0)
        model = Gemma4AdaptiveTail(base_model, tcfg).to(device)

    model.eval()
    all_summaries: Dict[str, object] = {}

    mc_tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    for task in mc_tasks:
        if args.tiny_test:
            items = [(f"Q{i}:", [" A", " B", " C", " D"], i % 4) for i in range(args.n_mc)]
        else:
            from bench import load_task
            items = load_task(task, args.n_mc, seed=args.seed)
        summ, rows = eval_mc_items(
            model, encode_fn, items, device,
            halt_q=args.halt_q, eval_mode=args.eval_mode, majority_path=majority_path,
            delta_tau=args.delta_tau, use_amp=use_amp,
        )
        all_summaries[task] = summ
        jl = os.path.join(args.out, f"{task}_{args.tag}.jsonl")
        with open(jl + ".tmp", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        os.replace(jl + ".tmp", jl)
        print(f"[BENCH {task:14s}] {args.tag}: acc_norm={summ['acc_norm']:.3f} layers={summ['layers_per_answer_token']:.1f}", flush=True)

    if args.n_gsm8k > 0:
        if args.tiny_test:
            probs = [(f"Question: add {i} + 1\nAnswer:", float((i + 1) % 10)) for i in range(args.n_gsm8k)]
        else:
            probs = build_gsm8k_4shot_problems(n=args.n_gsm8k, seed=args.seed)
        g_summ, g_rows = eval_gsm8k_generation(
            model, tok, probs, device,
            max_new_tokens=args.gsm8k_max_new, halt_q=args.halt_q,
            eval_mode=args.eval_mode, majority_path=majority_path,
        )
        all_summaries["gsm8k"] = g_summ
        jl = os.path.join(args.out, f"gsm8k_{args.tag}.jsonl")
        with open(jl + ".tmp", "w") as f:
            for r in g_rows:
                f.write(json.dumps(r) + "\n")
        os.replace(jl + ".tmp", jl)
        print(
            f"[BENCH gsm8k         ] {args.tag}: acc={g_summ['acc']:.3f} layers={g_summ['layers_per_gen_token']:.1f} "
            f"B1={g_summ['b1_decode_ms_per_tok']:.2f}ms/tok",
            flush=True,
        )

    out_json = os.path.join(args.out, f"summary_{args.tag}.json")
    atomic_json_dump({"args": vars(args), "summaries": all_summaries}, out_json)
    return all_summaries


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="google/gemma-4-E2B")
    p.add_argument("--tiny_test", action="store_true")
    p.add_argument("--adapter_dir", type=str, default="", help="Output dir of train_gemma4_tail.py (empty = unmodified base)")
    p.add_argument("--n_blocks", type=int, default=0)
    p.add_argument("--tag", type=str, default="base")
    p.add_argument("--tasks", type=str, default="arc_challenge,mmlu,hellaswag")
    p.add_argument("--n_mc", type=int, default=1000)
    p.add_argument("--n_gsm8k", type=int, default=250)
    p.add_argument("--gsm8k_max_new", type=int, default=256)
    p.add_argument("--halt_q", type=float, default=0.5)
    p.add_argument("--delta_tau", type=float, default=None)
    p.add_argument("--eval_mode", choices=["normal", "majority_path", "shuffled_blocks"], default="normal")
    p.add_argument("--merge_lora", action="store_true", help="Fold LoRA weights into frozen base tail before eval/decode")
    p.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, required=True)
    return p.parse_args(argv)


if __name__ == "__main__":
    run_benchmark(parse_args())
