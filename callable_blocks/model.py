"""E16 prototype: Shared-KV Callable Block Library vs. matched Dense, Uniform-Loop, and Loop-Halt models,
with optional attention-signal ("attn") and non-attention norm-twin ("norm_twin") routing/halting inputs.

Four architectures sharing the same embedding, Prelude (1 causal transformer layer), and token-local Coda:
  - dense:           S_max distinct sequential causal transformer layers (no routing, no halting).
  - uniform_loop:    1 shared step-conditioned block repeated S_max times (no halting).
  - loop_halt:       1 shared step-conditioned block + per-token exact-stop halting head (Ouro/MoR control).
  - callable_blocks: M distinct callable blocks with step-shared K/V projections, per-step AdaLN parameters,
                     prelude anchor, per-step block router (skip / repeat / jump-back), and exact-stop halting.

Optional routing/halting signal modes (`cfg.route_signal`, for `callable_blocks` and `loop_halt`):
  - "hidden":    hidden state only (baseline).
  - "attn":      hidden state + per-head causal attention stats (norm entropy, max weight, self mass, L1 shift).
  - "norm_twin": hidden state + non-attention update/head norm stats (controls for extra signal dims without
                 materializing attention probabilities).
"""
from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    arch: str = "callable_blocks"        # dense | uniform_loop | loop_halt | callable_blocks
    route_signal: str = "hidden"         # hidden | attn | norm_twin
    vocab_size: int = 48
    d_model: int = 64
    n_heads: int = 4
    mlp_dim: int = 128
    block_mlp_dim: Optional[int] = None  # override middle block MLP dim (keeps prelude/coda fixed when param-matching)
    n_blocks: int = 4                    # M callable blocks (used by callable_blocks)
    max_steps: int = 6                   # S_max execution steps (or distinct middle layers in dense)
    max_seq_len: int = 256
    rope_theta: float = 10000.0
    use_prelude: bool = True
    use_coda_mlp: bool = True
    eps: float = 1e-6

    @property
    def eff_block_mlp_dim(self) -> int:
        return self.mlp_dim if self.block_mlp_dim is None else self.block_mlp_dim

    @property
    def signal_dim(self) -> int:
        if self.route_signal == "attn":
            return 4 * self.n_heads  # per-head: norm_entropy, max_weight, self_mass, step_L1_shift
        if self.route_signal == "norm_twin":
            return self.n_heads + 4  # per-head attn-out norm ratio + [log||da||, log||dm||, log||d||, cos(da,dm)]
        return 0


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype)
        return x * rms * self.weight


def build_rope_cache(seq_len: int, head_dim: int, theta: float, device: torch.device, dtype: torch.dtype):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, hd), cos/sin: (T, hd)
    x1, x2 = x.chunk(2, dim=-1)
    rot = torch.cat([-x2, x1], dim=-1)
    return x * cos[None, None, :, :] + rot * sin[None, None, :, :]


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, mlp_dim: int):
        super().__init__()
        self.gate = nn.Linear(d_model, mlp_dim, bias=False)
        self.up = nn.Linear(d_model, mlp_dim, bias=False)
        self.down = nn.Linear(mlp_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class StandardLayer(nn.Module):
    """Standard causal transformer layer (used for Prelude and Dense middle layers)."""

    def __init__(self, d_model: int, n_heads: int, mlp_dim: int, eps: float = 1e-6):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model, eps)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model, eps)
        self.mlp = SwiGLU(d_model, mlp_dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.o_proj(y)
        x = x + self.mlp(self.norm2(x))
        return x


class SharedKVCallableBlock(nn.Module):
    """One callable block B_m operating against a step-shared causal (K, V) bank.

    Uses direct per-step AdaLN table (S_max, 4*d), block-specific Q/O projections, and SwiGLU MLP.
    Optionally returns explicit causal attention probabilities (for route_signal='attn') or
    non-attention head/update norm ratios (for route_signal='norm_twin').
    """

    def __init__(self, d_model: int, n_heads: int, mlp_dim: int, max_steps: int, eps: float = 1e-6):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model, eps)
        self.norm2 = RMSNorm(d_model, eps)
        self.step_ada = nn.Parameter(torch.zeros(max_steps, 4 * d_model))
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.mlp = SwiGLU(d_model, mlp_dim)

    def forward(
        self,
        h_in: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        step_idx: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        return_attn_probs: bool = False,
        return_norm_stats: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        B, T, D = h_in.shape
        ga, ba, gm, bm = self.step_ada[step_idx].chunk(4, dim=-1)
        a_in = self.norm1(h_in) * (1.0 + ga) + ba
        q = self.q_proj(a_in).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)

        attn_probs = None
        if return_attn_probs:
            scores = torch.matmul(q, k.transpose(-1, -2)).float() * (self.head_dim ** -0.5)
            causal_mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=h_in.device), diagonal=1)
            scores = scores.masked_fill(causal_mask, float("-inf"))
            attn_probs = F.softmax(scores, dim=-1)  # (B, H, T, T) float32
            attn_heads = torch.matmul(attn_probs.to(v.dtype), v)  # (B, H, T, hd)
        else:
            attn_heads = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        attn = attn_heads.transpose(1, 2).contiguous().view(B, T, D)
        delta_a = self.o_proj(attn)
        mid = h_in + delta_a
        m_in = self.norm2(mid) * (1.0 + gm) + bm
        delta_m = self.mlp(m_in)
        delta = delta_a + delta_m

        norm_stats = None
        if return_norm_stats:
            xn = h_in.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)  # (B, T, 1)
            head_n = attn_heads.float().norm(dim=-1).transpose(1, 2) / xn  # (B, T, H)
            da_n = delta_a.float().norm(dim=-1, keepdim=True) / xn
            dm_n = delta_m.float().norm(dim=-1, keepdim=True) / xn
            dt_n = delta.float().norm(dim=-1, keepdim=True) / xn
            cos_am = F.cosine_similarity(delta_a.float(), delta_m.float(), dim=-1, eps=1e-6).unsqueeze(-1)
            norm_stats = torch.cat(
                [torch.log(head_n + 1e-4), torch.log(da_n + 1e-4), torch.log(dm_n + 1e-4),
                 torch.log(dt_n + 1e-4), cos_am],
                dim=-1,
            ).to(h_in.dtype)  # (B, T, H + 4)

        return delta, attn_probs, norm_stats


def attn_probs_to_stats(
    p: torch.Tensor, prev_p: Optional[torch.Tensor], dtype: torch.dtype
) -> torch.Tensor:
    """Strictly causal per-head attention summary stats (B, T, 4*H):
      [norm_entropy, max_weight, self_mass, step_L1_shift].
    Entropy is 0 at position 0 (no division by zero)."""
    B, H, T, _ = p.shape
    log_nvis = torch.log(torch.arange(1, T + 1, device=p.device, dtype=torch.float32))  # (T,)
    ent = -(p * torch.log(p.clamp_min(1e-30))).sum(dim=-1)  # (B, H, T)
    ent = torch.where(log_nvis > 0, ent / log_nvis.clamp_min(1e-9), torch.zeros_like(ent))
    max_p = p.max(dim=-1).values  # (B, H, T)
    self_p = p.diagonal(dim1=-2, dim2=-1)  # (B, H, T)
    if prev_p is None:
        shift = torch.zeros_like(max_p)
    else:
        shift = 0.5 * (p - prev_p).abs().sum(dim=-1)  # (B, H, T), bounded in [0, 1]
    stats = torch.cat([ent, max_p, self_p, shift], dim=1).transpose(1, 2)  # (B, T, 4*H)
    return stats.to(dtype)


class TokenLocalCoda(nn.Module):
    """Token-local readout (optional SwiGLU + RMSNorm + tied LM head), enabling zero-KV-overhead early exit."""

    def __init__(self, d_model: int, mlp_dim: int, use_mlp: bool = True, eps: float = 1e-6):
        super().__init__()
        self.use_mlp = use_mlp
        if use_mlp:
            self.norm_mlp = RMSNorm(d_model, eps)
            self.mlp = SwiGLU(d_model, mlp_dim)
        self.norm_out = RMSNorm(d_model, eps)

    def forward(self, x: torch.Tensor, embed_weight: torch.Tensor) -> torch.Tensor:
        if self.use_mlp:
            x = x + self.mlp(self.norm_mlp(x))
        return F.linear(self.norm_out(x), embed_weight)


def uniform_hazard_biases(max_steps: int) -> torch.Tensor:
    """Initialize halt_bias[s] = logit(1 / (S - s)) for s = 0..S-2 so initial exit_pdf is uniform 1/S."""
    if max_steps <= 1:
        return torch.empty(0)
    return torch.tensor([math.log(1.0 / (max_steps - 1 - s)) for s in range(max_steps - 1)], dtype=torch.float32)


class AdaptiveDepthLM(nn.Module):
    """Unified implementation of all 4 E16 arms: dense, uniform_loop, loop_halt, callable_blocks."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.arch not in ("dense", "uniform_loop", "loop_halt", "callable_blocks"):
            raise ValueError(f"Unknown arch: {cfg.arch}")
        if cfg.route_signal not in ("hidden", "attn", "norm_twin"):
            raise ValueError(f"Unknown route_signal: {cfg.route_signal}")
        self.cfg = cfg
        self.head_dim = cfg.d_model // cfg.n_heads
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.prelude = StandardLayer(cfg.d_model, cfg.n_heads, cfg.mlp_dim, cfg.eps) if cfg.use_prelude else None
        self.coda = TokenLocalCoda(cfg.d_model, cfg.mlp_dim, cfg.use_coda_mlp, cfg.eps)

        if cfg.arch == "dense":
            self.layers = nn.ModuleList(
                [StandardLayer(cfg.d_model, cfg.n_heads, cfg.eff_block_mlp_dim, cfg.eps) for _ in range(cfg.max_steps)]
            )
        else:
            self.step_emb = nn.Parameter(torch.randn(cfg.max_steps, cfg.d_model) * 0.02)
            self.prelude_alpha = nn.Parameter(torch.full((cfg.max_steps, cfg.d_model), 0.1))
            self.kv_norm = RMSNorm(cfg.d_model, cfg.eps)
            self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

            n_blocks = cfg.n_blocks if cfg.arch == "callable_blocks" else 1
            self.blocks = nn.ModuleList(
                [SharedKVCallableBlock(cfg.d_model, cfg.n_heads, cfg.eff_block_mlp_dim, cfg.max_steps, cfg.eps)
                 for _ in range(n_blocks)]
            )

        if cfg.arch == "callable_blocks":
            self.router_norm = RMSNorm(cfg.d_model, cfg.eps)
            self.prev_block_emb = nn.Embedding(cfg.n_blocks + 1, cfg.d_model)
            self.router = nn.Linear(cfg.d_model, cfg.n_blocks)
            if cfg.signal_dim > 0:
                self.router_sig_norm = RMSNorm(cfg.signal_dim, cfg.eps)
                self.router_sig_proj = nn.Linear(cfg.signal_dim, cfg.d_model, bias=False)

        if cfg.arch in ("loop_halt", "callable_blocks"):
            self.halt_norm = RMSNorm(cfg.d_model, cfg.eps)
            self.halt_head = nn.Linear(cfg.d_model, 1, bias=False)
            self.halt_bias = nn.Parameter(uniform_hazard_biases(cfg.max_steps))
            if cfg.signal_dim > 0:
                self.halt_sig_norm = RMSNorm(cfg.signal_dim, cfg.eps)
                self.halt_sig_proj = nn.Linear(cfg.signal_dim, 1, bias=False)

        self.apply(self._init_weights)
        if cfg.arch != "dense":
            for blk in self.blocks:
                nn.init.zeros_(blk.step_ada)
        if cfg.arch in ("loop_halt", "callable_blocks"):
            nn.init.zeros_(self.halt_head.weight)
            if cfg.signal_dim > 0:
                nn.init.zeros_(self.halt_sig_proj.weight)
        if cfg.arch == "callable_blocks" and cfg.signal_dim > 0:
            nn.init.zeros_(self.router_sig_proj.weight)

    @staticmethod
    def _init_weights(m: nn.Module):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def _project_kv(
        self, h: torch.Tensor, h0: torch.Tensor, s: int, cos: torch.Tensor, sin: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, D = h.shape
        anchored = self.kv_norm(h + self.prelude_alpha[s] * h0)
        k = self.k_proj(anchored).view(B, T, self.cfg.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(anchored).view(B, T, self.cfg.n_heads, self.head_dim).transpose(1, 2)
        k = apply_rope(k, cos, sin)
        return k, v

    def forward(
        self,
        ids: torch.Tensor,
        *,
        route_mode: str = "top1",                       # soft | topk | top1 (callable_blocks only)
        top_k: int = 2,
        tau: float = 1.0,
        hard_halt: bool = False,                        # True: freeze state & final-halted K/V once halted
        halt_q: float = 0.5,
        eval_mode: str = "normal",                      # normal | majority_path | shuffled_blocks
        majority_path: Optional[List[int]] = None,
        fixed_exit_steps: Optional[torch.Tensor] = None,
        shuffle_seed: int = 0,
        return_all_steps: bool = True,
    ) -> Dict[str, torch.Tensor]:
        B, T = ids.shape
        device = ids.device
        S = self.cfg.max_steps
        x = self.embed(ids)
        cos, sin = build_rope_cache(T, self.head_dim, self.cfg.rope_theta, device, x.dtype)

        if self.prelude is not None:
            x = self.prelude(x, cos, sin)
        h0 = x

        if self.cfg.arch == "dense":
            h = h0
            for layer in self.layers:
                h = layer(h, cos, sin)
            logits = self.coda(h, self.embed.weight)
            exit_pdf = torch.zeros(B, T, S, device=device, dtype=torch.float32)
            exit_pdf[..., -1] = 1.0
            return {
                "logits": logits,
                "step_logits": logits.unsqueeze(2),
                "exit_pdf": exit_pdf,
                "exit_steps": torch.full((B, T), S - 1, dtype=torch.long, device=device),
            }

        M = len(self.blocks)
        need_attn = self.cfg.route_signal == "attn"
        need_norm = self.cfg.route_signal == "norm_twin"
        sig_dim = self.cfg.signal_dim

        h = h0
        step_states: List[torch.Tensor] = []
        halt_lambdas: List[torch.Tensor] = []
        block_choices: List[torch.Tensor] = []
        block_probs_list: List[torch.Tensor] = []

        fixed_ex = fixed_exit_steps.to(device) if fixed_exit_steps is not None else None
        halted = torch.zeros(B, T, dtype=torch.bool, device=device)
        kv_frozen = torch.zeros(B, T, dtype=torch.bool, device=device)
        cum_exit = torch.zeros(B, T, device=device, dtype=torch.float32)
        rem_hard = torch.ones(B, T, device=device, dtype=torch.float32)
        hard_exit_step = torch.full((B, T), S - 1, dtype=torch.long, device=device)
        k_bank: Optional[torch.Tensor] = None
        v_bank: Optional[torch.Tensor] = None

        prev_sig = torch.zeros(B, T, sig_dim, device=device, dtype=x.dtype) if sig_dim > 0 else None
        prev_p: Optional[torch.Tensor] = None

        if self.cfg.arch == "callable_blocks":
            prev_vec = self.prev_block_emb.weight[M].view(1, 1, -1).expand(B, T, -1)
            shuf_gen = torch.Generator(device=device).manual_seed(shuffle_seed) if eval_mode == "shuffled_blocks" else None

        for s in range(S):
            k_new, v_new = self._project_kv(h, h0, s, cos, sin)
            if not hard_halt or k_bank is None:
                k_bank, v_bank = k_new, v_new
            else:
                keep = kv_frozen[:, None, :, None]
                k_bank = torch.where(keep, k_bank, k_new)
                v_bank = torch.where(keep, v_bank, v_new)
                kv_frozen = halted.clone()

            h_in = h + self.prelude_alpha[s] * h0
            cur_sig: Optional[torch.Tensor] = None

            if self.cfg.arch in ("uniform_loop", "loop_halt"):
                delta, ap, ns = self.blocks[0](
                    h_in, k_bank, v_bank, s, cos, sin,
                    return_attn_probs=need_attn, return_norm_stats=need_norm,
                )
                if need_attn:
                    cur_sig = attn_probs_to_stats(ap, prev_p, h.dtype)
                    prev_p = torch.where(halted[:, None, :, None], prev_p, ap) if (hard_halt and prev_p is not None) else ap
                elif need_norm:
                    cur_sig = ns
            else:
                r_in = self.router_norm(h) + self.step_emb[s] + prev_vec
                if sig_dim > 0:
                    r_in = r_in + self.router_sig_proj(self.router_sig_norm(prev_sig))
                r_logits = self.router(r_in)
                probs = F.softmax(r_logits.float() / tau, dim=-1).to(h.dtype)
                m_arg = probs.argmax(dim=-1)

                if fixed_ex is not None:
                    active_mask = fixed_ex >= s
                elif hard_halt:
                    active_mask = ~halted
                else:
                    active_mask = torch.ones(B, T, dtype=torch.bool, device=device)

                if eval_mode == "majority_path":
                    if majority_path is not None:
                        m_use = torch.full_like(m_arg, int(majority_path[s]))
                    else:
                        active_vals = m_arg[active_mask]
                        src = active_vals if active_vals.numel() > 0 else m_arg.reshape(-1)
                        vals, counts = torch.unique(src, return_counts=True)
                        m_use = torch.full_like(m_arg, int(vals[counts.argmax()].item()))
                    eff_mode = "override"
                elif eval_mode == "shuffled_blocks":
                    m_use = m_arg.clone()
                    flat_active = torch.nonzero(active_mask.reshape(-1), as_tuple=False).squeeze(-1)
                    if flat_active.numel() > 1:
                        perm = torch.randperm(flat_active.numel(), generator=shuf_gen, device=device)
                        flat_m = m_use.reshape(-1)
                        flat_m[flat_active] = flat_m[flat_active[perm]]
                        m_use = flat_m.view(B, T)
                    eff_mode = "override"
                else:
                    m_use = m_arg
                    eff_mode = route_mode

                blk_outs = [
                    blk(h_in, k_bank, v_bank, s, cos, sin, return_attn_probs=need_attn, return_norm_stats=need_norm)
                    for blk in self.blocks
                ]
                deltas = torch.stack([o[0] for o in blk_outs], dim=2)  # (B, T, M, D)

                if eff_mode == "soft":
                    w = probs  # (B, T, M)
                elif eff_mode == "topk":
                    k_eff = min(top_k, M)
                    top_p, top_idx = probs.topk(k_eff, dim=-1)
                    top_p = top_p / top_p.sum(dim=-1, keepdim=True).clamp_min(1e-9)
                    w = torch.zeros_like(probs).scatter(-1, top_idx, top_p)
                elif eff_mode == "top1":
                    one_hot = F.one_hot(m_use, M).to(probs.dtype)
                    w = one_hot + (probs - probs.detach())
                elif eff_mode == "override":
                    w = F.one_hot(m_use, M).to(probs.dtype)
                else:
                    raise ValueError(f"Unknown route_mode: {route_mode}")

                delta = (w.unsqueeze(-1) * deltas).sum(dim=2)
                prev_vec = w @ self.prev_block_emb.weight[:M]

                if need_attn:
                    # Mix causal attention probability distributions per token using routing weights w:
                    # p_stack: (B, M, H, T, T), w: (B, T, M) -> mix over M for each query position t
                    p_stack = torch.stack([o[1] for o in blk_outs], dim=1)  # (B, M, H, T, T) float32
                    w_q = w.float().permute(0, 2, 1)[:, :, None, :, None]   # (B, M, 1, T, 1)
                    ap_mix = (w_q * p_stack).sum(dim=1)                     # (B, H, T, T)
                    cur_sig = attn_probs_to_stats(ap_mix, prev_p, h.dtype)
                    prev_p = torch.where(halted[:, None, :, None], prev_p, ap_mix) if (hard_halt and prev_p is not None) else ap_mix
                elif need_norm:
                    ns_stack = torch.stack([o[2] for o in blk_outs], dim=2)  # (B, T, M, sig_dim)
                    cur_sig = (w.unsqueeze(-1) * ns_stack).sum(dim=2)

                block_choices.append(m_use)
                block_probs_list.append(probs)

            h_cand = h + delta
            h = torch.where(halted.unsqueeze(-1), h, h_cand) if hard_halt else h_cand
            if sig_dim > 0 and cur_sig is not None:
                prev_sig = torch.where(halted.unsqueeze(-1), prev_sig, cur_sig) if hard_halt else cur_sig
            step_states.append(h)

            if self.cfg.arch in ("loop_halt", "callable_blocks"):
                if s < S - 1:
                    h_logit = self.halt_head(self.halt_norm(h)).squeeze(-1).float() + self.halt_bias[s]
                    if sig_dim > 0:
                        h_logit = h_logit + self.halt_sig_proj(self.halt_sig_norm(prev_sig)).squeeze(-1).float()
                    lam = torch.sigmoid(h_logit)
                else:
                    lam = torch.ones(B, T, device=device, dtype=torch.float32)
                halt_lambdas.append(lam)
                if hard_halt:
                    if fixed_ex is not None:
                        newly_halted = (~halted) & (fixed_ex == s)
                    else:
                        p_s = lam * rem_hard if s < S - 1 else rem_hard
                        cum_exit = cum_exit + p_s
                        rem_hard = rem_hard * (1.0 - lam)
                        newly_halted = (~halted) & (cum_exit >= halt_q)
                    hard_exit_step = torch.where(newly_halted, torch.full_like(hard_exit_step, s), hard_exit_step)
                    halted = halted | newly_halted

        if self.cfg.arch in ("loop_halt", "callable_blocks"):
            rem = torch.ones(B, T, device=device, dtype=torch.float32)
            pdfs = []
            for s, lam in enumerate(halt_lambdas):
                pdfs.append(lam * rem if s < S - 1 else rem)
                rem = rem * (1.0 - lam)
            exit_pdf = torch.stack(pdfs, dim=-1)
            if fixed_ex is not None:
                exit_steps = fixed_ex
            elif hard_halt:
                exit_steps = hard_exit_step
            else:
                hit = exit_pdf.cumsum(dim=-1) >= halt_q
                exit_steps = torch.where(
                    hit.any(dim=-1), hit.float().argmax(dim=-1), torch.full((B, T), S - 1, dtype=torch.long, device=device)
                )
        else:
            exit_pdf = torch.zeros(B, T, S, device=device, dtype=torch.float32)
            exit_pdf[..., -1] = 1.0
            exit_steps = torch.full((B, T), S - 1, dtype=torch.long, device=device) if fixed_ex is None else fixed_ex

        if return_all_steps:
            step_logits = torch.stack([self.coda(hs, self.embed.weight) for hs in step_states], dim=2)
            idx = exit_steps[:, :, None, None].expand(-1, -1, 1, self.cfg.vocab_size)
            logits = step_logits.gather(2, idx).squeeze(2)
        else:
            stacked = torch.stack(step_states, dim=2)
            idx = exit_steps[:, :, None, None].expand(-1, -1, 1, self.cfg.d_model)
            h_exit = stacked.gather(2, idx).squeeze(2)
            logits = self.coda(h_exit, self.embed.weight)
            step_logits = logits.unsqueeze(2)

        out = {
            "logits": logits,
            "step_logits": step_logits,
            "exit_pdf": exit_pdf,
            "exit_steps": exit_steps,
        }
        if block_choices:
            out["block_choices"] = torch.stack(block_choices, dim=-1)
            out["block_probs"] = torch.stack(block_probs_list, dim=2)
        return out


_PRIOR_CACHE: Dict[Tuple[int, Optional[float]], torch.Tensor] = {}


def get_step_prior(S: int, target_mean_steps: Optional[float], device: torch.device) -> torch.Tensor:
    key = (S, None if target_mean_steps is None else round(float(target_mean_steps), 4))
    if key not in _PRIOR_CACHE:
        if target_mean_steps is None:
            p = torch.full((S,), 1.0 / S, dtype=torch.float32)
        else:
            steps_vec = torch.arange(1, S + 1, dtype=torch.float32)
            lo, hi = -8.0, 8.0
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                p_m = torch.softmax(mid * steps_vec, dim=0)
                if float((p_m * steps_vec).sum()) < target_mean_steps:
                    lo = mid
                else:
                    hi = mid
            p = torch.softmax(0.5 * (lo + hi) * steps_vec, dim=0)
        _PRIOR_CACHE[key] = p
    return _PRIOR_CACHE[key].to(device)


def masked_survival_lb_loss(
    out: Dict[str, torch.Tensor], mask: torch.Tensor, halt_stage: bool
) -> torch.Tensor:
    """Switch-style load balancing over scored positions, weighted by step survival probability and pooled
    across steps so blocks can specialize by step without collapsing globally."""
    device = out["logits"].device
    if "block_probs" not in out or not mask.any():
        return torch.zeros((), device=device, dtype=torch.float32)
    probs = out["block_probs"].float()
    choices = out["block_choices"]
    B, T, S, M = probs.shape
    if halt_stage:
        pdf = out["exit_pdf"].float()
        surv = torch.flip(torch.cumsum(torch.flip(pdf, dims=[-1]), dim=-1), dims=[-1])
    else:
        surv = torch.ones(B, T, S, device=device, dtype=torch.float32)
    w = surv * mask.float().unsqueeze(-1)
    w_sum = w.sum().clamp_min(1e-9)
    oh = F.one_hot(choices, M).float()
    f_m = (oh * w.unsqueeze(-1)).sum(dim=(0, 1, 2)) / w_sum
    p_bar = (probs * w.unsqueeze(-1)).sum(dim=(0, 1, 2)) / w_sum
    return M * (f_m * p_bar).sum()


def exact_stop_loss(
    out: Dict[str, torch.Tensor],
    targets: torch.Tensor,
    *,
    halt_stage: bool = True,
    deep_supervision: bool = False,
    step_penalty: float = 0.01,
    kl_weight: float = 0.01,
    lb_weight: float = 0.01,
    target_mean_steps: Optional[float] = None,
) -> Dict[str, torch.Tensor]:
    """Exact expected stop-loss (Ouro / Wu et al. 2610.32246) + cached KL prior + survival-weighted load balance."""
    step_logits = out["step_logits"]
    B, T, S_log, V = step_logits.shape
    S_pdf = out["exit_pdf"].shape[-1]
    if halt_stage and S_log != S_pdf:
        raise ValueError(f"halt_stage=True requires return_all_steps=True (got S_log={S_log} vs S_pdf={S_pdf})")

    mask = targets != -100
    if not mask.any():
        zero = step_logits.sum() * 0.0
        return {"loss": zero, "ce": zero.detach(), "expected_steps": torch.tensor(float(S_pdf), device=zero.device), "lb": zero.detach()}

    flat_t = targets.clamp_min(0)
    ce_steps = torch.stack(
        [F.cross_entropy(step_logits[:, :, s, :].reshape(-1, V), flat_t.reshape(-1), reduction="none").view(B, T)
         for s in range(S_log)],
        dim=-1,
    )

    lb = masked_survival_lb_loss(out, mask, halt_stage=halt_stage)

    if not halt_stage or S_log == 1:
        ce = ce_steps[..., -1][mask].mean()
        if deep_supervision and S_log > 1:
            ce = 0.8 * ce + 0.2 * ce_steps.mean(dim=-1)[mask].mean()
        total = ce + lb_weight * lb
        return {"loss": total, "ce": ce.detach(), "expected_steps": torch.tensor(float(S_pdf), device=ce.device), "lb": lb.detach()}

    pdf = out["exit_pdf"].float()
    steps_vec = torch.arange(1, S_log + 1, device=step_logits.device, dtype=torch.float32)
    exp_ce = (pdf * ce_steps.float()).sum(dim=-1)[mask].mean()
    exp_steps = (pdf * steps_vec).sum(dim=-1)[mask].mean()
    prior = get_step_prior(S_log, target_mean_steps, step_logits.device)
    kl = (pdf * (pdf.clamp_min(1e-8).log() - prior.clamp_min(1e-8).log())).sum(dim=-1)[mask].mean()
    total = exp_ce + step_penalty * exp_steps + kl_weight * kl + lb_weight * lb
    return {"loss": total, "ce": exp_ce.detach(), "expected_steps": exp_steps.detach(), "kl": kl.detach(), "lb": lb.detach()}


def route_telemetry(
    out: Dict[str, torch.Tensor],
    mask: Optional[torch.Tensor] = None,
    seed: int = 0,
) -> Dict[str, object]:
    """Summarize skip/repeat/jump-back transitions, active modal path, per-step exit shares, and batch-max depth."""
    es_t = out["exit_steps"].detach().cpu()
    S = out["exit_pdf"].shape[-1]
    if mask is not None:
        m_np = mask.detach().cpu().numpy().reshape(-1).astype(bool)
    else:
        m_np = np.ones(es_t.numel(), dtype=bool)
    exit_steps = es_t.numpy().reshape(-1)[m_np]
    N = len(exit_steps)

    mean_steps = float((exit_steps + 1).mean()) if N > 0 else 0.0
    exit_shares = {f"step_{s + 1}": (float((exit_steps == s).mean()) if N > 0 else 0.0) for s in range(S)}

    rng = np.random.default_rng(seed)
    depths = (exit_steps + 1)[rng.permutation(N)] if N > 0 else np.empty(0)
    batch_max = {}
    for B_sz in (1, 4, 8, 16, 32):
        m = (N // B_sz) * B_sz
        if m > 0:
            batch_max[str(B_sz)] = float(depths[:m].reshape(-1, B_sz).max(axis=1).mean())

    stats: Dict[str, object] = {
        "n_tokens": int(N),
        "mean_steps": mean_steps,
        "exit_shares": exit_shares,
        "batch_max_steps": batch_max,
    }

    if "block_choices" in out and N > 0:
        bc = out["block_choices"].detach().cpu().numpy().reshape(-1, S)[m_np]
        if S > 1:
            step_idx = np.arange(S - 1)[None, :]
            exec_mask = exit_steps[:, None] > step_idx
            a = bc[:, :-1][exec_mask]
            b = bc[:, 1:][exec_mask]
            total = int(a.size)
            denom = max(1, total)
            stats["transitions"] = {
                "forward_adjacent": float((b == a + 1).sum() / denom),
                "skip": float((b > a + 1).sum() / denom),
                "repeat": float((b == a).sum() / denom),
                "jump_back": float((b < a).sum() / denom),
                "total_transitions": total,
            }
        else:
            stats["transitions"] = {"forward_adjacent": 0.0, "skip": 0.0, "repeat": 0.0, "jump_back": 0.0, "total_transitions": 0}

        modal: List[int] = []
        agrees: List[float] = []
        for s in range(S):
            act = bc[exit_steps >= s, s]
            if act.size == 0:
                modal.append(0)
            else:
                m_s = int(np.bincount(act).argmax())
                modal.append(m_s)
                agrees.append(float((act == m_s).mean()))
        stats["majority_path"] = modal
        stats["agreement_with_majority"] = float(np.mean(agrees)) if agrees else 0.0
    return stats


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def analytic_param_count(cfg: ModelConfig) -> int:
    """Exact analytic parameter count matching AdaptiveDepthLM(cfg) without instantiating tensors."""
    d, f_base, f_blk, V, S, M, sd = (
        cfg.d_model, cfg.mlp_dim, cfg.eff_block_mlp_dim, cfg.vocab_size, cfg.max_steps, cfg.n_blocks, cfg.signal_dim
    )
    n = V * d
    if cfg.use_prelude:
        n += 4 * d * d + 3 * d * f_base + 2 * d
    n += d
    if cfg.use_coda_mlp:
        n += 3 * d * f_base + d
    if cfg.arch == "dense":
        n += S * (4 * d * d + 3 * d * f_blk + 2 * d)
    else:
        n += 2 * S * d + d + 2 * d * d
        nb = M if cfg.arch == "callable_blocks" else 1
        n += nb * (2 * d + S * 4 * d + 2 * d * d + 3 * d * f_blk)
        if cfg.arch == "callable_blocks":
            n += d + (M + 1) * d + d * M + M
            if sd > 0:
                n += sd + sd * d  # router_sig_norm, router_sig_proj
        if cfg.arch in ("loop_halt", "callable_blocks"):
            n += d + d + max(0, S - 1)
            if sd > 0:
                n += sd + sd  # halt_sig_norm, halt_sig_proj
    return int(n)


def matched_loop_mlp_dim(callable_cfg: ModelConfig) -> int:
    """Analytically choose block_mlp_dim (multiple of 8) for 1-block loop_halt matching callable_blocks params."""
    target = analytic_param_count(callable_cfg)
    base_cfg = ModelConfig(**{**callable_cfg.__dict__, "arch": "loop_halt", "route_signal": "hidden", "block_mlp_dim": 0})
    base_p = analytic_param_count(base_cfg)
    raw = max(8.0, (target - base_p) / (3.0 * callable_cfg.d_model))
    return max(8, int(round(raw / 8.0) * 8))


def estimate_active_flops_per_token(
    cfg: ModelConfig,
    seq_len: int,
    mean_steps: float,
    *,
    route_mode: str = "top1",
    top_k: int = 2,
    hard_halt: bool = False,
    charge_attn_overhead: bool = True,
) -> float:
    """Approximate multiply-add FLOPs/token (forward pass, excluding embedding lookup).
    Explicitly accounts for route_mode block multiplicity, hard_halt extra KV write, and
    explicit attention-probability materialization cost when route_signal='attn'."""
    d, f_base, f_blk, V, sd = cfg.d_model, cfg.mlp_dim, cfg.eff_block_mlp_dim, cfg.vocab_size, cfg.signal_dim
    avg_ctx = 0.5 * seq_len
    prelude = (4 * d * d + 2 * avg_ctx * d + 3 * d * f_base) if cfg.use_prelude else 0
    coda = (3 * d * f_base if cfg.use_coda_mlp else 0) + d * V
    if cfg.arch == "dense":
        mid_layer = 4 * d * d + 2 * avg_ctx * d + 3 * d * f_blk
        return float(prelude + cfg.max_steps * mid_layer + coda)

    kv_proj = 2 * d * d
    block_cost = 2 * d * d + 2 * avg_ctx * d + 3 * d * f_blk
    mult = 1
    if cfg.arch == "callable_blocks":
        mult = cfg.n_blocks if route_mode == "soft" else (min(top_k, cfg.n_blocks) if route_mode == "topk" else 1)
    router = (d * cfg.n_blocks + sd * d) if cfg.arch == "callable_blocks" else 0
    halt = (d + sd) if cfg.arch in ("loop_halt", "callable_blocks") else 0
    # Explicit attention-probability overhead (one extra pass over QK^T per block when FlashAttn can't be used)
    attn_overhead = (avg_ctx * d * mult) if (charge_attn_overhead and cfg.route_signal == "attn") else 0
    extra_kv_write = kv_proj if (hard_halt and mean_steps < cfg.max_steps) else 0
    return float(prelude + mean_steps * (kv_proj + mult * block_cost + router + halt + attn_overhead) + extra_kv_write + coda)
