"""E16b (Paper 2): Zero-KV-Mismatch Adaptive & Callable Tail Wrapper for Gemma-4.

Exploits Gemma-4's native KV-shared tail (`layers[first_kv_shared:]`, e.g., L15..34 on E2B,
L24..41 on E4B), where every tail layer has `is_kv_shared_layer=True` (no `k_proj`/`v_proj`,
zero `past_key_values` writes, double-wide SwiGLU MLP) and reads exclusively from the fixed
Prelude `shared_kv_states` ("sliding_attention" and "full_attention").

Four strictly comparable arms built on the same frozen base `Gemma4ForCausalLM`:
  - lora_control:  Standard full tail (M contiguous blocks) + identity-init LoRA.
  - uniform_trunc: Fixed truncated tail (k <= M contiguous blocks, LoRA injected ONLY in active k
                   blocks + single zero-init exit_ada) for an apples-to-apples static baseline.
  - tail_halt:     Depth-only adaptive early exit (and optional zero-init gated tail repeat when
                   max_steps > M) via exact expected stop-loss + identity-init LoRA.
  - callable_tail: M callable pretrained tail blocks with hidden-only skip / repeat / jump-back
                   router + exact expected stop-loss + identity-init LoRA.

Key invariants (verified by `callable_blocks/test_gemma4_tail.py`, including bf16 base + fp32 adapters):
  1. Bit-for-bit identity init at step 0 (`halt_q=0.5`) against unwrapped `Gemma4ForCausalLM`.
  2. Exact causality (< 1e-10 in float64) across all arms, routing modes, `hard_halt`, and `sparse_exec`.
  3. Zero KV-cache mismatch: `hard_halt=False` == `hard_halt=True` == `sparse_exec=True`, both past
     `sliding_window` and in cached autoregressive decode (with dead prompt-token tail skipping for ALL arms).
  4. True O(token_chunk_size * V) VRAM in `memory_safe_stop_loss` via activation checkpointing.
"""
from collections import UserDict
from dataclasses import dataclass
import math
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask


@dataclass
class TailConfig:
    arm: str = "tail_halt"  # lora_control | uniform_trunc | tail_halt | callable_tail
    n_blocks: int = 5       # M contiguous blocks partitioning num_kv_shared_layers
    max_steps: Optional[int] = None  # S_max; defaults to n_blocks (uniform_trunc: fixed k <= M)
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.0
    lora_targets: Tuple[str, ...] = ("q_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    use_exit_ada: bool = True
    exit_proj_rank: int = 0  # optional zero-init low-rank residual exit adapter (Tuned-Lens style, runs once at exit)
    router_init_kappa: float = 2.0
    halt_init_mass_on_base: float = 0.70  # mass on s_base=M-1 (when S_max==M; 0.55 if S_max>M)
    eps: float = 1e-6


def _master_param_dtype(base_dtype: torch.dtype) -> torch.dtype:
    """Keep fp64 for double-precision tests; force fp32 master weights for bf16/fp16/fp32 training."""
    return torch.float64 if base_dtype == torch.float64 else torch.float32


def load_gemma4_text_causal_lm(
    model_name_or_path: str,
    dtype: torch.dtype = torch.bfloat16,
    attn_implementation: str = "sdpa",
) -> nn.Module:
    """Load real pretrained Gemma-4 checkpoints (including multimodal Gemma4ForConditionalGeneration
    such as google/gemma-4-E2B / E4B) as a clean text-only Gemma4ForCausalLM with ZERO missing keys.

    Drops vision/audio towers to save VRAM and sets `_attn_implementation` on the text model only
    (since Gemma4AudioModel does not support SDPA).
    """
    from transformers import AutoModelForCausalLM, Gemma4ForCausalLM

    loaded = AutoModelForCausalLM.from_pretrained(model_name_or_path, dtype=dtype)
    if hasattr(loaded.model, "language_model"):
        tcfg = loaded.config.text_config
        tcfg._attn_implementation = attn_implementation
        loaded.model.language_model.config._attn_implementation = attn_implementation
        with torch.device("meta"):
            text_lm = Gemma4ForCausalLM(tcfg)
        text_lm.model = loaded.model.language_model
        text_lm.lm_head = loaded.lm_head
        del loaded
        return text_lm
    loaded.config._attn_implementation = attn_implementation
    return loaded


class LoRALinear(nn.Module):
    """Identity-initialized LoRA wrapper around a frozen nn.Linear (B=0 -> exact zero delta at init).
    Trainable parameters live in fp32 (or fp64 if base is fp64) to avoid bf16 AdamW underflow."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / max(1, self.rank)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        w = base.weight
        p_dt = _master_param_dtype(w.dtype)
        self.lora_A = nn.Parameter(torch.empty((self.rank, self.in_features), device=w.device, dtype=p_dt))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.rank), device=w.device, dtype=p_dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.enabled: bool = True
        self.merged: bool = False
        self._orig_weight: Optional[torch.Tensor] = None

    @torch.no_grad()
    def merge(self, keep_orig: bool = False) -> None:
        """Fold LoRA delta into `self.base.weight` for zero-overhead inference."""
        if self.merged or self.rank <= 0:
            self.merged = True
            return
        w_orig = self.base.weight.data
        if keep_orig:
            self._orig_weight = w_orig.detach().clone()
        delta = (self.lora_B.detach() @ self.lora_A.detach()) * self.scaling
        w_new = (w_orig.to(delta.dtype) + delta).to(w_orig.dtype)
        self.base.weight.data.copy_(w_new)
        self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        """Restore unmerged base weight (exact if `keep_orig=True` was passed to `merge`)."""
        if not self.merged:
            return
        if self.rank > 0:
            if self._orig_weight is not None:
                self.base.weight.data.copy_(self._orig_weight)
                self._orig_weight = None
            else:
                w_cur = self.base.weight.data
                delta = (self.lora_B.detach() @ self.lora_A.detach()) * self.scaling
                self.base.weight.data.copy_((w_cur.to(delta.dtype) - delta).to(w_cur.dtype))
        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.merged:
            raise RuntimeError("Cannot run training forward while LoRALinear is merged; call unmerge() first.")
        out = self.base(x)
        if self.merged or (not self.enabled) or self.rank <= 0:
            return out
        x_in = self.dropout(x).to(self.lora_A.dtype)
        h = F.linear(x_in, self.lora_A)
        delta = (F.linear(h, self.lora_B) * self.scaling).to(out.dtype)
        return out + delta


class TailRMSNorm(nn.Module):
    """RMSNorm computed in fp32 (or fp64), matching Gemma4RMSNorm numerical precision."""

    def __init__(self, dim: int, eps: float = 1e-6, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        comp_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
        xf = x.to(comp_dt)
        rms = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * rms * self.weight.to(comp_dt)).to(x.dtype)


class ZeroInitExitProj(nn.Module):
    """Zero-initialized low-rank residual exit projection (Tuned-Lens style) that rotates
    an intermediate tail hidden state into `lm_head`'s basis while remaining an exact identity at step 0.
    Runs ONLY ONCE per token at its chosen exit step at inference (~0.2% of 1 tail layer at r=256)."""

    def __init__(self, dim: int, rank: int, eps: float = 1e-6, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.norm = TailRMSNorm(dim, eps=eps, dtype=dtype)
        self.down = nn.Linear(dim, rank, bias=False, dtype=dtype)
        self.up = nn.Linear(rank, dim, bias=False, dtype=dtype)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x).to(self.down.weight.dtype)
        delta = self.up(F.silu(self.down(h))).to(x.dtype)
        return x + delta


def identity_preserving_hazard_biases(n_blocks: int, max_steps: int, mass_on_base: float = 0.70) -> torch.Tensor:
    """Compute non-saturating hazard logits b_0..b_{S-2} whose exit PDF puts `mass_on_base` on the
    standard exit step s_base = n_blocks - 1 and keeps CDF(s < s_base) < 0.5, CDF(s_base) >= 0.5."""
    if max_steps <= 1:
        return torch.empty(0, dtype=torch.float32)

    s_base = min(n_blocks - 1, max_steps - 1)
    pdf = torch.zeros(max_steps, dtype=torch.float32)

    if max_steps == n_blocks:
        m_base = float(min(max(mass_on_base, 0.55), 0.90))
        pdf[s_base] = m_base
        if s_base > 0:
            rem_early = 1.0 - m_base
            w = torch.linspace(1.0, 2.0, s_base)
            pdf[:s_base] = rem_early * (w / w.sum())
    else:
        early_total = 0.25 if s_base > 0 else 0.0
        late_total = 0.20
        m_base = 1.0 - early_total - late_total
        pdf[s_base] = m_base
        if s_base > 0:
            w_e = torch.linspace(1.0, 2.0, s_base)
            pdf[:s_base] = early_total * (w_e / w_e.sum())
        n_late = max_steps - 1 - s_base
        w_l = torch.linspace(2.0, 1.0, n_late)
        pdf[s_base + 1:] = late_total * (w_l / w_l.sum())

    biases = []
    surv = 1.0
    for s in range(max_steps - 1):
        lam = min(max(float(pdf[s].item()) / max(surv, 1e-8), 1e-4), 1.0 - 1e-4)
        biases.append(math.log(lam / (1.0 - lam)))
        surv *= (1.0 - lam)
    return torch.tensor(biases, dtype=torch.float32)


def _inject_tail_lora(
    layers: nn.ModuleList,
    start_idx: int,
    end_idx: int,
    targets: Sequence[str],
    rank: int,
    alpha: float,
    dropout: float,
) -> int:
    """Wrap specified target projections in layers[start_idx:end_idx] with identity-init LoRALinear."""
    injected = 0
    target_set = set(targets)
    for li in range(start_idx, end_idx):
        layer = layers[li]
        for container in (layer.self_attn, layer.mlp):
            for attr in list(target_set):
                mod = getattr(container, attr, None)
                if isinstance(mod, nn.Linear) and not isinstance(mod, LoRALinear):
                    setattr(container, attr, LoRALinear(mod, rank=rank, alpha=alpha, dropout=dropout))
                    injected += 1
    return injected


def _build_explicit_slice_mask(
    layer_type: str,
    q_cache_pos: torch.Tensor,   # (k_q,) long — cache-index positions (past_seen + act_t), NOT RoPE position_ids!
    kv_len: int,
    total_seq_len: int,          # past_seen_tokens + T
    sliding_window: Optional[int],
    is_bool: bool,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Build exact 4D (1, 1, k_q, kv_len) causal/sliding mask using cache-index coordinates."""
    if layer_type == "sliding_attention" and sliding_window is not None and kv_len < total_seq_len:
        kv_start = max(0, total_seq_len - kv_len)
    else:
        kv_start = 0
    kv_pos = torch.arange(kv_start, kv_start + kv_len, device=device, dtype=torch.long)
    diff = q_cache_pos[:, None] - kv_pos[None, :]
    allowed = diff >= 0
    if layer_type == "sliding_attention" and sliding_window is not None:
        allowed = allowed & (diff < sliding_window)
    mask_4d = allowed[None, None, :, :]
    if is_bool:
        return mask_4d
    min_val = torch.finfo(dtype).min
    return torch.where(
        mask_4d,
        torch.zeros((), dtype=dtype, device=device),
        torch.full((), min_val, dtype=dtype, device=device),
    )


class Gemma4AdaptiveTail(nn.Module):
    """Wraps a HuggingFace `Gemma4ForCausalLM` to turn its native KV-shared tail into a
    zero-KV-mismatch adaptive-depth or callable-block engine."""

    def __init__(self, base_model: nn.Module, cfg: TailConfig):
        super().__init__()
        if cfg.arm not in ("lora_control", "uniform_trunc", "tail_halt", "callable_tail"):
            raise ValueError(f"Unknown arm: {cfg.arm}")

        # Handle multimodal Gemma4ForConditionalGeneration cleanly if passed, or text Gemma4ForCausalLM
        self.base_model = base_model
        self.cfg = cfg
        tcfg = getattr(base_model.config, "text_config", base_model.config)
        self.text_config = tcfg
        attn_impl = getattr(tcfg, "_attn_implementation", "sdpa")
        if attn_impl not in ("sdpa", "eager"):
            raise ValueError(
                f"Gemma4AdaptiveTail requires _attn_implementation in ('sdpa', 'eager') for 4D sparse masks "
                f"(got {attn_impl!r})"
            )

        self.num_hidden_layers = int(tcfg.num_hidden_layers)
        self.num_kv_shared_layers = int(getattr(tcfg, "num_kv_shared_layers", 0))
        if self.num_kv_shared_layers <= 0:
            raise ValueError("Gemma4AdaptiveTail requires num_kv_shared_layers > 0")
        self.first_kv_shared = self.num_hidden_layers - self.num_kv_shared_layers

        if cfg.n_blocks < 1 or self.num_kv_shared_layers % cfg.n_blocks != 0:
            raise ValueError(
                f"num_kv_shared_layers={self.num_kv_shared_layers} must be divisible by n_blocks={cfg.n_blocks}"
            )
        if cfg.arm == "callable_tail" and cfg.n_blocks < 2:
            raise ValueError(f"callable_tail requires n_blocks >= 2 (got {cfg.n_blocks})")

        self.n_blocks = int(cfg.n_blocks)
        self.layers_per_block = self.num_kv_shared_layers // self.n_blocks
        self.block_layer_indices: List[List[int]] = [
            list(range(self.first_kv_shared + b * self.layers_per_block,
                       self.first_kv_shared + (b + 1) * self.layers_per_block))
            for b in range(self.n_blocks)
        ]

        # Sanity-check every tail layer truly has is_kv_shared_layer=True
        for li in range(self.first_kv_shared, self.num_hidden_layers):
            assert base_model.model.layers[li].self_attn.is_kv_shared_layer, (
                f"Layer {li} expected is_kv_shared_layer=True"
            )

        self.max_steps = self.n_blocks if cfg.max_steps is None else int(cfg.max_steps)
        if cfg.arm == "uniform_trunc" and not (1 <= self.max_steps <= self.n_blocks):
            raise ValueError(f"uniform_trunc requires 1 <= max_steps <= n_blocks (got {self.max_steps})")
        if cfg.arm == "lora_control" and self.max_steps != self.n_blocks:
            raise ValueError(f"lora_control requires max_steps == n_blocks (got {self.max_steps} vs {self.n_blocks})")

        # Freeze entire base model, then inject identity-init fp32 LoRA into active tail layers only
        for p in self.base_model.parameters():
            p.requires_grad_(False)
        lora_end_layer = (
            self.first_kv_shared + self.max_steps * self.layers_per_block
            if cfg.arm == "uniform_trunc"
            else self.num_hidden_layers
        )
        self.n_lora_injected = 0
        if cfg.lora_rank > 0:
            self.n_lora_injected = _inject_tail_lora(
                self.base_model.model.layers,
                start_idx=self.first_kv_shared,
                end_idx=lora_end_layer,
                targets=cfg.lora_targets,
                rank=cfg.lora_rank,
                alpha=cfg.lora_alpha,
                dropout=cfg.lora_dropout,
            )

        d = int(tcfg.hidden_size)
        dev = next(self.base_model.parameters()).device
        base_dt = next(self.base_model.parameters()).dtype
        p_dt = _master_param_dtype(base_dt)
        self.hidden_size = d
        self.vocab_size = int(tcfg.vocab_size)
        self.param_dtype = p_dt

        # Optional per-step zero-init exit adapter before model.norm:
        #   - tail_halt & callable_tail: (S_max, d) + optional ZeroInitExitProj per step
        #   - uniform_trunc: (1, d) + optional single ZeroInitExitProj (apples-to-apples static baseline!)
        if cfg.use_exit_ada and cfg.arm in ("tail_halt", "callable_tail", "uniform_trunc"):
            n_ada = 1 if cfg.arm == "uniform_trunc" else self.max_steps
            self.exit_ada_scale = nn.Parameter(torch.zeros(n_ada, d, device=dev, dtype=p_dt))
            self.exit_ada_shift = nn.Parameter(torch.zeros(n_ada, d, device=dev, dtype=p_dt))
            if cfg.exit_proj_rank > 0:
                self.exit_projs = nn.ModuleList(
                    [ZeroInitExitProj(d, cfg.exit_proj_rank, eps=cfg.eps, dtype=p_dt).to(device=dev) for _ in range(n_ada)]
                )
            else:
                self.exit_projs = None
        else:
            self.exit_ada_scale = None
            self.exit_ada_shift = None
            self.exit_projs = None

        # Zero-init per-repeat-step residual gate for tail_halt when max_steps > n_blocks
        # Prevents initial OOD CE spike when extra repeat steps s >= n_blocks re-run B_{M-1}.
        if cfg.arm == "tail_halt" and self.max_steps > self.n_blocks:
            n_rep = self.max_steps - self.n_blocks
            self.repeat_gate = nn.Parameter(torch.zeros(n_rep, d, device=dev, dtype=p_dt))
        else:
            self.repeat_gate = None

        # Exact-stop halting head (hidden-only, fp32 master weights)
        if cfg.arm in ("tail_halt", "callable_tail"):
            self.halt_norm = TailRMSNorm(d, eps=cfg.eps, dtype=p_dt).to(device=dev)
            self.halt_head = nn.Linear(d, 1, bias=False, device=dev, dtype=p_dt)
            nn.init.zeros_(self.halt_head.weight)
            self.halt_bias = nn.Parameter(
                identity_preserving_hazard_biases(
                    self.n_blocks, self.max_steps, mass_on_base=cfg.halt_init_mass_on_base
                ).to(device=dev, dtype=p_dt)
            )
        else:
            self.halt_norm = None
            self.halt_head = None
            self.halt_bias = None

        # Hidden-only per-step block router (callable_tail only; fp32 master weights, exact identity init)
        if cfg.arm == "callable_tail":
            self.router_norm = TailRMSNorm(d, eps=cfg.eps, dtype=p_dt).to(device=dev)
            self.step_emb = nn.Parameter(torch.zeros(self.max_steps, d, device=dev, dtype=p_dt))
            self.prev_block_emb = nn.Embedding(self.n_blocks + 1, d, device=dev, dtype=p_dt)
            nn.init.zeros_(self.prev_block_emb.weight)
            self.router = nn.Linear(d, self.n_blocks, bias=False, device=dev, dtype=p_dt)
            nn.init.zeros_(self.router.weight)
            init_b = torch.zeros(self.max_steps, self.n_blocks, device=dev, dtype=p_dt)
            for s in range(self.max_steps):
                init_b[s, min(s, self.n_blocks - 1)] = float(cfg.router_init_kappa)
            self.router_step_bias = nn.Parameter(init_b)
        else:
            self.router_norm = None
            self.step_emb = None
            self.prev_block_emb = None
            self.router = None
            self.router_step_bias = None

    def _apply_exit_adapter(self, h: torch.Tensor, step_idx: int) -> torch.Tensor:
        if self.exit_ada_scale is None:
            return h
        idx = 0 if self.exit_ada_scale.shape[0] == 1 else step_idx
        h = h * (1.0 + self.exit_ada_scale[idx].to(h.dtype)) + self.exit_ada_shift[idx].to(h.dtype)
        if self.exit_projs is not None:
            h = self.exit_projs[idx](h)
        return h

    def iter_lora_modules(self) -> List[LoRALinear]:
        return [m for m in self.base_model.model.layers[self.first_kv_shared:].modules() if isinstance(m, LoRALinear)]

    @property
    def is_lora_merged(self) -> bool:
        if getattr(self, "_lora_merged_unwrapped", False):
            return True
        mods = self.iter_lora_modules()
        return bool(mods) and all(m.merged for m in mods)

    def set_lora_enabled(self, enabled: bool) -> None:
        if getattr(self, "_lora_merged_unwrapped", False) and (not enabled):
            raise RuntimeError("Cannot disable LoRA after weights have been merged and unwrapped.")
        mods = self.iter_lora_modules()
        if (not enabled) and any(m.merged for m in mods):
            raise RuntimeError("Cannot disable LoRA after weights have been merged; call unmerge_lora_weights() first.")
        for m in mods:
            m.enabled = bool(enabled)

    @torch.no_grad()
    def merge_lora_weights(self, keep_orig: bool = False, unwrap: bool = False) -> int:
        """Fold all tail LoRA adapters into frozen base linear weights for zero-overhead inference.
        When `unwrap=True` (requires `keep_orig=False`), replaces `LoRALinear` with the merged `nn.Linear`
        to eliminate Python wrapper dispatch overhead completely."""
        if unwrap and keep_orig:
            raise ValueError("Cannot set both unwrap=True and keep_orig=True")
        mods = self.iter_lora_modules()
        for m in mods:
            m.merge(keep_orig=keep_orig)
        if unwrap and mods:
            for layer in self.base_model.model.layers[self.first_kv_shared:]:
                for container in (layer.self_attn, layer.mlp):
                    for attr, child in list(container.named_children()):
                        if isinstance(child, LoRALinear):
                            setattr(container, attr, child.base)
            self._lora_merged_unwrapped = True
        return len(mods)

    @torch.no_grad()
    def unmerge_lora_weights(self) -> int:
        """Restore unmerged base linear weights."""
        if getattr(self, "_lora_merged_unwrapped", False):
            raise RuntimeError("Cannot unmerge after merge_lora_weights(unwrap=True).")
        mods = self.iter_lora_modules()
        for m in mods:
            m.unmerge()
        return len(mods)

    @torch.no_grad()
    def compute_teacher_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        prelude_ctx: Optional[Dict[str, object]] = None,
    ) -> torch.Tensor:
        """Compute unmodified full-depth frozen base teacher's final hidden state (zero LoRA, eval mode, zero extra Prelude)."""
        if self.is_lora_merged:
            raise RuntimeError("Cannot compute unmodified teacher hidden state while LoRA weights are merged.")
        ctx = prelude_ctx if prelude_ctx is not None else self._run_prelude(
            input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False
        )
        h_t = ctx["h0"].detach()  # type: ignore
        mods = self.iter_lora_modules()
        prev_enabled = [m.enabled for m in mods]
        was_training = self.base_model.training
        self.base_model.eval()
        for m in mods:
            m.enabled = False
        try:
            for b in range(self.n_blocks):
                h_t = self._run_block_dense(b, h_t, ctx)
        finally:
            for m, en in zip(mods, prev_enabled):
                m.enabled = en
            if was_training:
                self.base_model.train()
        return h_t.detach()

    def readout_logits(self, h: torch.Tensor, step_idx: Optional[int] = None) -> torch.Tensor:
        """Apply optional per-step exit adapter, Gemma-4 final RMSNorm, tied LM head, and logit softcapping."""
        if step_idx is not None:
            h = self._apply_exit_adapter(h, step_idx)
        h_norm = self.base_model.model.norm(h)
        logits = self.base_model.lm_head(h_norm)
        softcap = getattr(self.text_config, "final_logit_softcapping", None)
        if softcap is not None:
            logits = torch.tanh(logits / softcap) * softcap
        return logits

    def _run_prelude(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[DynamicCache] = None,
        use_cache: bool = False,
    ) -> Dict[str, object]:
        m = self.base_model.model
        inputs_embeds = m.embed_tokens(input_ids)
        per_layer_inputs = None
        if m.hidden_size_per_layer_input:
            raw_ple = m.get_per_layer_inputs(input_ids, inputs_embeds)
            per_layer_inputs = m.project_per_layer_inputs(inputs_embeds, raw_ple)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.text_config)

        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        if position_ids is None:
            if attention_mask is not None and attention_mask.ndim == 2:
                # Standard HF left-padding-aware position_ids
                pos_full = attention_mask.long().cumsum(-1) - 1
                pos_full.masked_fill_(attention_mask == 0, 1)
                position_ids = pos_full[:, -inputs_embeds.shape[1]:]
            else:
                position_ids = (
                    torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
                ).unsqueeze(0)

        mask_kwargs = {
            "config": self.text_config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "past_key_values": past_key_values,
            "position_ids": position_ids,
        }
        causal_mask_mapping = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
        }

        position_embeddings = {}
        for layer_type in m.unique_layer_types:
            position_embeddings[layer_type] = m.rotary_emb(inputs_embeds, position_ids, layer_type)

        shared_kv_states = UserDict()
        h = inputs_embeds
        for li in range(self.first_kv_shared):
            lt = self.text_config.layer_types[li]
            pli = per_layer_inputs[:, :, li, :] if per_layer_inputs is not None else None
            h = m.layers[li](
                h,
                pli,
                shared_kv_states=shared_kv_states,
                position_embeddings=position_embeddings[lt],
                attention_mask=causal_mask_mapping[lt],
                position_ids=position_ids,
                past_key_values=past_key_values,
            )

        return {
            "h0": h,
            "per_layer_inputs": per_layer_inputs,
            "position_embeddings": position_embeddings,
            "causal_mask_mapping": causal_mask_mapping,
            "position_ids": position_ids,
            "past_key_values": past_key_values,
            "shared_kv_states": shared_kv_states,
            "past_seen_tokens": past_seen_tokens,
        }

    def _run_block_dense(self, block_idx: int, h: torch.Tensor, ctx: Dict[str, object]) -> torch.Tensor:
        """Run all layers of tail block `block_idx` on full (B, T, D) tensor."""
        m = self.base_model.model
        ple = ctx["per_layer_inputs"]
        pos_emb = ctx["position_embeddings"]
        masks = ctx["causal_mask_mapping"]
        pos_ids = ctx["position_ids"]
        skv = ctx["shared_kv_states"]

        x = h
        for li in self.block_layer_indices[block_idx]:
            lt = self.text_config.layer_types[li]
            pli = ple[:, :, li, :] if ple is not None else None
            x = m.layers[li](
                x,
                pli,
                shared_kv_states=skv,
                position_embeddings=pos_emb[lt],
                attention_mask=masks[lt],
                position_ids=pos_ids,
                past_key_values=None,
            )
        return x

    def _run_block_sparse(
        self,
        block_idx: int,
        h: torch.Tensor,
        active_mask: torch.Tensor,  # (B, T) bool
        ctx: Dict[str, object],
    ) -> torch.Tensor:
        """Execute tail block `block_idx` ONLY on active tokens (zero GEMM FLOPs on inactive tokens)."""
        if not active_mask.any():
            return h
        if active_mask.all():
            return self._run_block_dense(block_idx, h, ctx)

        B, T, D = h.shape
        m = self.base_model.model
        ple = ctx["per_layer_inputs"]
        pos_emb = ctx["position_embeddings"]
        masks = ctx["causal_mask_mapping"]
        pos_ids = ctx["position_ids"]
        skv = ctx["shared_kv_states"]
        past_seen = int(ctx["past_seen_tokens"])
        is_bool_mask = getattr(self.text_config, "_attn_implementation", "sdpa") != "eager"
        sw = getattr(self.text_config, "sliding_window", None)

        h_out = h.clone()

        # Fast path: single-token autoregressive decode (T == 1) -> slice batch dim only!
        if T == 1:
            active_b = torch.nonzero(active_mask[:, 0], as_tuple=False).squeeze(-1)
            x = h.index_select(0, active_b)
            skv_sub = UserDict({lt: (k.index_select(0, active_b), v.index_select(0, active_b)) for lt, (k, v) in skv.items()})
            pos_sub = pos_ids.index_select(0, active_b) if pos_ids.shape[0] > 1 else pos_ids
            for li in self.block_layer_indices[block_idx]:
                lt = self.text_config.layer_types[li]
                pli = ple.index_select(0, active_b)[:, :, li, :] if ple is not None else None
                cos, sin = pos_emb[lt]
                pe_sub = (
                    cos.index_select(0, active_b) if cos.shape[0] > 1 else cos,
                    sin.index_select(0, active_b) if sin.shape[0] > 1 else sin,
                )
                msk = masks[lt]
                msk_sub = msk.index_select(0, active_b) if (msk is not None and msk.shape[0] > 1) else msk
                x = m.layers[li](
                    x,
                    pli,
                    shared_kv_states=skv_sub,
                    position_embeddings=pe_sub,
                    attention_mask=msk_sub,
                    position_ids=pos_sub,
                    past_key_values=None,
                )
            h_out.index_copy_(0, active_b, x)
            return h_out

        # General path: prefill / multi-token (T > 1) -> slice active token positions per sequence
        total_seq_len = past_seen + T
        for b in range(B):
            act_t = torch.nonzero(active_mask[b], as_tuple=False).squeeze(-1)
            if act_t.numel() == 0:
                continue
            x_b = h[b:b + 1].index_select(1, act_t)
            skv_b = UserDict({lt: (k[b:b + 1], v[b:b + 1]) for lt, (k, v) in skv.items()})
            pos_b_full = pos_ids[b] if pos_ids.shape[0] > 1 else pos_ids[0]
            pos_b = pos_b_full.index_select(0, act_t).unsqueeze(0)
            # CRITICAL: use cache-index positions (past_seen + act_t) for causal mask, NOT RoPE position_ids!
            q_cache_pos = past_seen + act_t

            msk_b_map: Dict[str, torch.Tensor] = {}
            for lt in m.unique_layer_types:
                msk_full = masks[lt]
                kv_len = skv[lt][0].shape[2]
                if msk_full is not None:
                    b_idx = b if msk_full.shape[0] > 1 else 0
                    msk_b_map[lt] = msk_full[b_idx:b_idx + 1, :, :, :].index_select(2, act_t)
                else:
                    msk_b_map[lt] = _build_explicit_slice_mask(
                        lt, q_cache_pos, kv_len, total_seq_len, sw, is_bool_mask, h.dtype, h.device
                    )

            for li in self.block_layer_indices[block_idx]:
                lt = self.text_config.layer_types[li]
                pli = ple[b:b + 1, :, li, :].index_select(1, act_t) if ple is not None else None
                cos, sin = pos_emb[lt]
                c_b = cos[b:b + 1] if cos.shape[0] > 1 else cos
                s_b = sin[b:b + 1] if sin.shape[0] > 1 else sin
                pe_b = (c_b.index_select(1, act_t), s_b.index_select(1, act_t))
                x_b = m.layers[li](
                    x_b,
                    pli,
                    shared_kv_states=skv_b,
                    position_embeddings=pe_b,
                    attention_mask=msk_b_map[lt],
                    position_ids=pos_b,
                    past_key_values=None,
                )
            h_out[b:b + 1].index_copy_(1, act_t, x_b)
        return h_out

    def _compute_halt_lambda(self, h: torch.Tensor, step_idx: int) -> torch.Tensor:
        if step_idx >= self.max_steps - 1:
            return torch.ones(h.shape[:2], device=h.device, dtype=torch.float32)
        h_n = self.halt_norm(h).to(self.halt_head.weight.dtype)
        h_logit = self.halt_head(h_n).squeeze(-1).float() + self.halt_bias[step_idx].float()
        return torch.sigmoid(h_logit)

    def _select_rival_blocks(
        self,
        probs: torch.Tensor,   # (B, T, M) float32
        m_star: torch.Tensor,  # (B, T) long
        rival_mode: str = "sample",
    ) -> torch.Tensor:
        """Choose one rival block m' != m* per token for 2-block contrastive STE."""
        B, T, M = probs.shape
        mask_star = F.one_hot(m_star, M).bool()
        p_other = probs.float().masked_fill(mask_star, 0.0)
        if rival_mode == "runner_up":
            return p_other.argmax(dim=-1)
        p_sum = p_other.sum(dim=-1, keepdim=True)
        uniform_other = (~mask_star).float() / max(1, M - 1)
        p_norm = torch.where(p_sum > 1e-8, p_other / p_sum.clamp_min(1e-8), uniform_other)
        flat = torch.multinomial(p_norm.reshape(-1, M), num_samples=1).squeeze(-1)
        return flat.view(B, T)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[DynamicCache] = None,
        use_cache: bool = False,
        route_mode: str = "top1_pair",  # top1_pair | top1_full | top1_sparse
        rival_mode: str = "sample",     # sample | runner_up (for top1_pair)
        tau: float = 1.0,
        hard_halt: bool = False,
        sparse_exec: bool = False,
        halt_q: float = 0.5,
        eval_mode: str = "normal",      # normal | majority_path | shuffled_blocks
        majority_path: Optional[List[int]] = None,
        fixed_exit_steps: Optional[torch.Tensor] = None,
        shuffle_seed: int = 0,
        active_positions_mask: Optional[torch.Tensor] = None,  # (B, T) bool: e.g. last prompt token only during gen prefill
        compute_exit_logits: bool = True,
        return_step_states: bool = True,
        return_step_logits: bool = False,
        return_prelude_ctx: bool = False,
    ) -> Dict[str, object]:
        B, T = input_ids.shape
        device = input_ids.device
        S = self.max_steps
        M = self.n_blocks

        if eval_mode == "majority_path" and majority_path is None:
            raise ValueError("eval_mode='majority_path' requires an explicit precomputed majority_path (avoids future-token leakage)")

        ctx = self._run_prelude(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        h = ctx["h0"]
        pos_mask = active_positions_mask.to(device=device, dtype=torch.bool) if active_positions_mask is not None else None

        # --- Fixed-depth arms: lora_control (S == M) and uniform_trunc (S == k <= M) ---
        if self.cfg.arm in ("lora_control", "uniform_trunc"):
            tail_tokens_executed = 0
            for s in range(S):
                if pos_mask is not None and sparse_exec:
                    tail_tokens_executed += int(pos_mask.sum().item())
                    h = self._run_block_sparse(s, h, pos_mask, ctx)
                else:
                    tail_tokens_executed += int(B * T)
                    h = self._run_block_dense(s, h, ctx)
            step_idx_ro = 0 if self.cfg.arm == "uniform_trunc" else None
            logits = self.readout_logits(h, step_idx=step_idx_ro) if compute_exit_logits else None
            exit_pdf = torch.zeros(B, T, S, device=device, dtype=torch.float32)
            exit_pdf[..., -1] = 1.0
            exit_steps = torch.full((B, T), S - 1, dtype=torch.long, device=device)
            out: Dict[str, object] = {
                "logits": logits,
                "exit_pdf": exit_pdf,
                "exit_steps": exit_steps,
                "past_key_values": ctx["past_key_values"],
                "tail_tokens_executed": int(tail_tokens_executed),
            }
            if return_step_states:
                out["step_states"] = h.unsqueeze(2)
            if return_step_logits:
                out["step_logits"] = (logits if logits is not None else self.readout_logits(h, step_idx=step_idx_ro)).unsqueeze(2)
            if return_prelude_ctx:
                out["prelude_ctx"] = ctx
            return out

        # --- Adaptive arms: tail_halt and callable_tail ---
        fixed_ex = fixed_exit_steps.to(device) if fixed_exit_steps is not None else None
        halted = torch.zeros(B, T, dtype=torch.bool, device=device)
        if pos_mask is not None:
            # Skip dead positions (e.g., non-final prompt tokens during generation prefill)
            halted = ~pos_mask
        cum_exit = torch.zeros(B, T, device=device, dtype=torch.float32)
        rem_hard = torch.ones(B, T, device=device, dtype=torch.float32)
        hard_exit_step = torch.full((B, T), S - 1, dtype=torch.long, device=device)

        step_states: List[torch.Tensor] = []
        halt_lambdas: List[torch.Tensor] = []
        block_choices: List[torch.Tensor] = []
        block_probs_list: List[torch.Tensor] = []
        tail_tokens_executed = 0

        if self.cfg.arm == "callable_tail":
            prev_vec = self.prev_block_emb.weight[M].view(1, 1, -1).expand(B, T, -1)
            shuf_gen = (
                torch.Generator(device=device).manual_seed(shuffle_seed)
                if eval_mode == "shuffled_blocks"
                else None
            )

        can_early_break = hard_halt and sparse_exec and (not return_step_states) and (not return_step_logits) and (not self.training)
        steps_completed = 0

        for s in range(S):
            if can_early_break and halted.all():
                break
            steps_completed = s + 1

            if fixed_ex is not None:
                active_mask = (fixed_ex >= s) & (~halted if pos_mask is not None else True)
            elif hard_halt:
                active_mask = ~halted
            else:
                active_mask = pos_mask if pos_mask is not None else torch.ones(B, T, dtype=torch.bool, device=device)

            if self.cfg.arm == "tail_halt":
                blk_idx = min(s, M - 1)
                if sparse_exec and (hard_halt or fixed_ex is not None or pos_mask is not None):
                    tail_tokens_executed += int(active_mask.sum().item())
                    h_cand = self._run_block_sparse(blk_idx, h, active_mask, ctx)
                else:
                    tail_tokens_executed += int(B * T)
                    h_cand = self._run_block_dense(blk_idx, h, ctx)
                # Zero-init residual gate on extra repeat steps (s >= M) prevents step-0 OOD CE spike
                if s >= M and self.repeat_gate is not None:
                    gate = torch.tanh(self.repeat_gate[s - M]).to(h.dtype)
                    h_cand = h + gate * (h_cand - h)
                h = torch.where(halted.unsqueeze(-1), h, h_cand) if (hard_halt or pos_mask is not None) else h_cand
            else:
                # callable_tail: hidden-only per-step router (fp32 logits/probs for clean argmax & STE)
                r_in = (
                    self.router_norm(h).to(self.param_dtype)
                    + self.step_emb[s]
                    + prev_vec.to(self.param_dtype)
                )
                r_logits = self.router(r_in).float() + self.router_step_bias[s].float()
                probs = F.softmax(r_logits / tau, dim=-1)  # (B, T, M) float32
                m_arg = r_logits.argmax(dim=-1)            # fp32 argmax avoids bf16 ties

                if eval_mode == "majority_path":
                    m_use = torch.full_like(m_arg, int(majority_path[s]))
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
                    # At eval (not self.training), ALWAYS run hard top-1 (never stochastic top1_pair!)
                    eff_mode = "top1_sparse" if (not self.training) else route_mode

                if eff_mode in ("top1_sparse", "override"):
                    if B == 1 and T == 1 and active_mask[0, 0].item():
                        # Fast B=1, T=1 decode path: 1 scalar sync instead of M syncs!
                        m_id = int(m_use[0, 0].item())
                        tail_tokens_executed += 1
                        h_cand = self._run_block_dense(m_id, h, ctx)
                    else:
                        h_cand = h.clone()
                        for m_id in range(M):
                            m_mask = active_mask & (m_use == m_id)
                            cnt = int(m_mask.sum().item())
                            if cnt == 0:
                                continue
                            if sparse_exec:
                                tail_tokens_executed += cnt
                                out_m = self._run_block_sparse(m_id, h, m_mask, ctx)
                            else:
                                tail_tokens_executed += int(B * T)
                                out_m = self._run_block_dense(m_id, h, ctx)
                            h_cand = torch.where(m_mask.unsqueeze(-1), out_m, h_cand)
                    w_prev = F.one_hot(m_use, M).to(self.param_dtype)
                elif eff_mode == "top1_full":
                    blk_outs = torch.stack([self._run_block_dense(m_id, h, ctx) for m_id in range(M)], dim=2)
                    tail_tokens_executed += int(B * T * M)
                    deltas = blk_outs - h.unsqueeze(2)
                    one_hot = F.one_hot(m_use, M).float()
                    w_st = one_hot + (probs - probs.detach())
                    h_cand = h + (w_st.unsqueeze(-1).to(h.dtype) * deltas).sum(dim=2)
                    w_prev = w_st.to(self.param_dtype)
                elif eff_mode == "top1_pair":
                    # 2-block contrastive STE:
                    #   - Chosen block m* runs WITH grad (updates LoRA of chosen block).
                    #   - Rival-only tokens (need_rival & ~need_star) run under torch.no_grad() -> zero
                    #     activation VRAM bloat, zero rival backward pass, p.grad stays None on unused blocks!
                    #   - Contrastive router gradient uses q = sigmoid((z_{m*} - z_{m'}) / tau) with detached
                    #     (h_star - h_rival) so router gets exact pairwise contrast without touching rival LoRA.
                    m_rival = self._select_rival_blocks(probs, m_use, rival_mode=rival_mode)
                    h_star = h.clone()
                    h_rival = h.clone()
                    for m_id in range(M):
                        need_star = active_mask & (m_use == m_id)
                        need_rival_only = active_mask & (m_rival == m_id) & (~need_star)
                        cnt_s = int(need_star.sum().item())
                        cnt_r = int(need_rival_only.sum().item())

                        if cnt_s > 0:
                            if sparse_exec:
                                tail_tokens_executed += cnt_s
                                out_s = self._run_block_sparse(m_id, h, need_star, ctx)
                            else:
                                tail_tokens_executed += int(B * T)
                                out_s = self._run_block_dense(m_id, h, ctx)
                            h_star = torch.where(need_star.unsqueeze(-1), out_s, h_star)
                            # If sparse_exec=False, out_s already computed all tokens — reuse detached for rival!
                            if not sparse_exec and cnt_r > 0:
                                h_rival = torch.where(need_rival_only.unsqueeze(-1), out_s.detach(), h_rival)
                                cnt_r = 0

                        if cnt_r > 0:
                            with torch.no_grad():
                                if sparse_exec:
                                    tail_tokens_executed += cnt_r
                                    out_r = self._run_block_sparse(m_id, h, need_rival_only, ctx)
                                else:
                                    tail_tokens_executed += int(B * T)
                                    out_r = self._run_block_dense(m_id, h, ctx)
                            h_rival = torch.where(need_rival_only.unsqueeze(-1), out_r, h_rival)

                    z_star = r_logits.gather(-1, m_use.unsqueeze(-1)).squeeze(-1)
                    z_rival = r_logits.gather(-1, m_rival.unsqueeze(-1)).squeeze(-1)
                    q = torch.sigmoid((z_star - z_rival) / tau)  # float32, respects tau!
                    st_coeff = (q - q.detach()).unsqueeze(-1)
                    h_cand = h_star + st_coeff.to(h.dtype) * (h_star.detach() - h_rival.detach())

                    e_star = self.prev_block_emb.weight[m_use]
                    e_rival = self.prev_block_emb.weight[m_rival]
                    prev_vec = e_star + st_coeff.to(self.param_dtype) * (e_star.detach() - e_rival.detach())
                    w_prev = None
                else:
                    raise ValueError(f"Unknown route_mode: {eff_mode}")

                if w_prev is not None:
                    prev_vec = w_prev @ self.prev_block_emb.weight[:M]
                h = torch.where(halted.unsqueeze(-1), h, h_cand) if (hard_halt or pos_mask is not None) else h_cand
                block_choices.append(m_use)
                block_probs_list.append(probs)

            if return_step_states or return_step_logits or not can_early_break:
                step_states.append(h)

            lam = self._compute_halt_lambda(h, s)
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

        # Pad halt_lambdas if we broke out early (all tokens already halted!)
        for s_pad in range(steps_completed, S):
            halt_lambdas.append(torch.ones(B, T, device=device, dtype=torch.float32))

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
                hit.any(dim=-1),
                hit.float().argmax(dim=-1),
                torch.full((B, T), S - 1, dtype=torch.long, device=device),
            )

        stacked_states = torch.stack(step_states, dim=2) if step_states else None

        logits = None
        if compute_exit_logits:
            if can_early_break:
                # Every halted token froze h at its exit step, so current `h` IS h_exit!
                h_exit = h
            else:
                idx_h = exit_steps[:, :, None, None].expand(-1, -1, 1, self.hidden_size)
                h_exit = stacked_states.gather(2, idx_h).squeeze(2)  # type: ignore
            if self.exit_ada_scale is not None:
                if self.exit_projs is None:
                    g_ex = self.exit_ada_scale[exit_steps].to(h_exit.dtype)
                    b_ex = self.exit_ada_shift[exit_steps].to(h_exit.dtype)
                    h_exit = h_exit * (1.0 + g_ex) + b_ex
                else:
                    # Apply each step's exit adapter ONLY to tokens that exited at that step (1 adapter per token!)
                    h_ad = h_exit.clone()
                    for s_i in range(S):
                        sm = exit_steps == s_i
                        if sm.any():
                            h_ad[sm] = self._apply_exit_adapter(h_exit[sm], s_i)
                    h_exit = h_ad
            logits = self.readout_logits(h_exit, step_idx=None)

        out = {
            "logits": logits,
            "exit_pdf": exit_pdf,
            "exit_steps": exit_steps,
            "past_key_values": ctx["past_key_values"],
            "tail_tokens_executed": int(tail_tokens_executed),
            "steps_completed": int(steps_completed),
        }
        if return_step_states and stacked_states is not None:
            out["step_states"] = stacked_states
        if return_step_logits:
            out["step_logits"] = torch.stack(
                [self.readout_logits(step_states[s], step_idx=s) for s in range(len(step_states))], dim=2
            )
        if block_choices:
            # Pad block_choices/probs to S if early-broken
            while len(block_choices) < S:
                block_choices.append(torch.zeros(B, T, dtype=torch.long, device=device))
                block_probs_list.append(torch.zeros(B, T, M, dtype=torch.float32, device=device))
            out["block_choices"] = torch.stack(block_choices, dim=-1)
            out["block_probs"] = torch.stack(block_probs_list, dim=2)
        if return_prelude_ctx:
            out["prelude_ctx"] = ctx
        return out

    @torch.no_grad()
    def generate_greedy(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        attention_mask: Optional[torch.Tensor] = None,
        eos_token_id: Optional[int] = None,
        halt_q: float = 0.5,
        sparse_exec: bool = True,
        eval_mode: str = "normal",
        majority_path: Optional[List[int]] = None,
        stop_fn: Optional[Callable[[List[int]], bool]] = None,
        stop_check_every: int = 4,
    ) -> Dict[str, object]:
        """Autoregressive greedy decoding using DynamicCache for Prelude and true early-exit sparse tail.

        For baseline honesty, skips dead prompt tokens (0..T-2) in the tail during prefill for ALL arms
        (including lora_control), because Gemma-4 tail layers never write KV cache.
        """
        self.eval()
        B, T_prompt = input_ids.shape
        device = input_ids.device

        if max_new_tokens <= 0:
            return {
                "ids": input_ids.clone(),
                "generated_ids": torch.empty((B, 0), dtype=input_ids.dtype, device=device),
                "gen_exit_steps": torch.empty((B, 0), dtype=torch.long, device=device),
                "mean_gen_steps": 0.0,
                "total_tail_tokens_executed": 0,
                "elapsed_seconds": 0.0,
                "tokens_per_second": 0.0,
            }

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        # Only the final prompt position needs tail logits for generation (dead prompt-token skipping for ALL arms)
        last_tok_mask = torch.zeros((B, T_prompt), dtype=torch.bool, device=device)
        last_tok_mask[:, -1] = True

        out = self.forward(
            input_ids,
            attention_mask=attention_mask,
            use_cache=True,
            hard_halt=True,
            sparse_exec=sparse_exec,
            halt_q=halt_q,
            eval_mode=eval_mode,
            majority_path=majority_path,
            active_positions_mask=last_tok_mask,
            return_step_states=False,
        )
        pkv = out["past_key_values"]
        next_tok = out["logits"][:, -1, :].argmax(dim=-1, keepdim=True)  # type: ignore
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_prefill_end = time.perf_counter()
        prefill_seconds = t_prefill_end - t0

        cur_attn_mask = attention_mask
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        if eos_token_id is not None:
            finished = finished | (next_tok[:, 0] == eos_token_id)

        gen_tokens = [next_tok]
        gen_exit_steps = [out["exit_steps"][:, -1:]]  # type: ignore
        gen_block_choices = [out["block_choices"][:, -1:, :]] if "block_choices" in out else []  # type: ignore
        total_tail_toks = int(out["tail_tokens_executed"])  # type: ignore
        gen_id_buf: List[int] = [int(next_tok[0, 0].item())] if (stop_fn is not None and B == 1) else []

        for step_i in range(max_new_tokens - 1):
            if eos_token_id is not None and finished.all():
                break
            if stop_fn is not None and B == 1 and (len(gen_id_buf) % max(1, stop_check_every) == 0):
                if stop_fn(gen_id_buf):
                    break
            if cur_attn_mask is not None:
                cur_attn_mask = torch.cat(
                    [cur_attn_mask, torch.ones((B, 1), dtype=cur_attn_mask.dtype, device=device)], dim=1
                )
            out = self.forward(
                next_tok,
                attention_mask=cur_attn_mask,
                past_key_values=pkv,
                use_cache=True,
                hard_halt=True,
                sparse_exec=sparse_exec,
                halt_q=halt_q,
                eval_mode=eval_mode,
                majority_path=majority_path,
                return_step_states=False,
            )
            pkv = out["past_key_values"]
            next_tok = out["logits"][:, -1, :].argmax(dim=-1, keepdim=True)  # type: ignore
            if eos_token_id is not None:
                next_tok = torch.where(finished.unsqueeze(-1), torch.full_like(next_tok, eos_token_id), next_tok)
                finished = finished | (next_tok[:, 0] == eos_token_id)
            gen_tokens.append(next_tok)
            if stop_fn is not None and B == 1:
                gen_id_buf.append(int(next_tok[0, 0].item()))
            gen_exit_steps.append(out["exit_steps"])  # type: ignore
            if "block_choices" in out:
                gen_block_choices.append(out["block_choices"])  # type: ignore
            total_tail_toks += int(out["tail_tokens_executed"])  # type: ignore

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_end = time.perf_counter()
        elapsed = t_end - t0
        decode_seconds = t_end - t_prefill_end
        n_gen = len(gen_tokens)
        full_ids = torch.cat([input_ids] + gen_tokens, dim=1)
        ex_steps = torch.cat(gen_exit_steps, dim=1)
        res: Dict[str, object] = {
            "ids": full_ids,
            "generated_ids": torch.cat(gen_tokens, dim=1),
            "gen_exit_steps": ex_steps,
            "mean_gen_steps": float((ex_steps + 1).float().mean().item()),
            "total_tail_tokens_executed": total_tail_toks,
            "elapsed_seconds": elapsed,
            "prefill_seconds": prefill_seconds,
            "decode_seconds": decode_seconds,
            "tokens_per_second": float((B * n_gen) / max(elapsed, 1e-9)),
            "decode_tokens_per_second": float((B * max(0, n_gen - 1)) / max(decode_seconds, 1e-9)) if n_gen > 1 else 0.0,
        }
        if gen_block_choices:
            res["gen_block_choices"] = torch.cat(gen_block_choices, dim=1)
        return res


_TAIL_PRIOR_CACHE: Dict[Tuple[int, Optional[float]], torch.Tensor] = {}


def get_tail_step_prior(S: int, target_mean_steps: Optional[float], device: torch.device) -> torch.Tensor:
    key = (S, None if target_mean_steps is None else round(float(target_mean_steps), 4))
    if key not in _TAIL_PRIOR_CACHE:
        if target_mean_steps is None:
            p = torch.full((S,), 1.0 / S, dtype=torch.float32)
        else:
            steps_vec = torch.arange(1, S + 1, dtype=torch.float32)
            lo, hi = -8.0, 8.0
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                pm = torch.softmax(mid * steps_vec, dim=0)
                if float((pm * steps_vec).sum()) < target_mean_steps:
                    lo = mid
                else:
                    hi = mid
            p = torch.softmax(0.5 * (lo + hi) * steps_vec, dim=0)
        _TAIL_PRIOR_CACHE[key] = p
    return _TAIL_PRIOR_CACHE[key].to(device)


def tail_load_balance_loss(
    out: Dict[str, object], mask: torch.Tensor, halt_stage: bool
) -> torch.Tensor:
    """Survival-weighted Switch load-balancing loss over scored tokens.
    `surv` is strictly detached so load-balancing NEVER leaks gradients into the halting head."""
    device = out["exit_pdf"].device  # type: ignore
    if "block_probs" not in out or not mask.any():
        return torch.zeros((), device=device, dtype=torch.float32)
    probs = out["block_probs"].float()   # type: ignore  (B, T, S, M)
    choices = out["block_choices"]       # type: ignore  (B, T, S)
    B, T, S, M = probs.shape
    if halt_stage:
        pdf = out["exit_pdf"].detach().float()  # type: ignore — detached!
        surv = torch.flip(torch.cumsum(torch.flip(pdf, dims=[-1]), dim=-1), dims=[-1])
    else:
        surv = torch.ones(B, T, S, device=device, dtype=torch.float32)
    w = surv * mask.float().unsqueeze(-1)
    w_sum = w.sum().clamp_min(1e-9)
    oh = F.one_hot(choices, M).float()
    f_m = (oh * w.unsqueeze(-1)).sum(dim=(0, 1, 2)) / w_sum
    p_bar = (probs * w.unsqueeze(-1)).sum(dim=(0, 1, 2)) / w_sum
    return M * (f_m * p_bar).sum()


def memory_safe_stop_loss(
    model: Gemma4AdaptiveTail,
    out: Dict[str, object],
    targets: torch.Tensor,
    *,
    halt_stage: bool = True,
    deep_supervision: bool = False,
    stage1_ds_weight: float = 0.5,
    aux_ds_weight: float = 0.0,
    step_penalty: float = 0.01,
    kl_weight: float = 0.01,
    lb_weight: float = 0.0,
    target_mean_steps: Optional[float] = None,
    token_chunk_size: Optional[int] = None,
    checkpoint_readout: bool = True,
    teacher_h: Optional[torch.Tensor] = None,
    distill_alpha: float = 0.0,
    distill_temp: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Exact expected stop-loss with optional frozen-teacher KL distillation & checkpointed VRAM.

    When `teacher_h` is provided and `distill_alpha > 0`, each token's per-step loss becomes
    `(1 - distill_alpha) * CE(p_s, y) + distill_alpha * T^2 * KL(p_teacher(T) || p_s(T))`,
    computed chunk-by-chunk inside `torch.utils.checkpoint.checkpoint` so autograd retains ZERO
    `(N_chunk, V)` vocab-sized tensors pre-backward (and computes teacher `lm_head` only ONCE per chunk).
    """
    mask = targets != -100
    device = targets.device
    use_distill = (teacher_h is not None) and (distill_alpha > 0.0)
    t_inv = 1.0 / float(distill_temp)
    t_sq = float(distill_temp) * float(distill_temp)

    if not mask.any():
        ref_t = out["step_states"] if "step_states" in out else out["logits"]
        zero = ref_t.sum() * 0.0  # type: ignore
        return {
            "loss": zero,
            "ce": zero.detach(),
            "expected_steps": torch.tensor(float(model.max_steps), device=device),
            "lb": zero.detach(),
        }

    def _chunk_single_loss(
        h_chunk: torch.Tensor,
        y_chunk: torch.Tensor,
        ht_chunk: Optional[torch.Tensor],
        s_idx: Optional[int],
    ) -> torch.Tensor:
        logits_c = model.readout_logits(h_chunk, step_idx=s_idx).float()
        if ht_chunk is None or (not use_distill):
            return F.cross_entropy(logits_c, y_chunk, reduction="none")
        with torch.no_grad():
            t_logits = model.readout_logits(ht_chunk, step_idx=None).float()
            logp_t = F.log_softmax(t_logits * t_inv, dim=-1)
        logp_s = F.log_softmax(logits_c * t_inv, dim=-1)
        kl_c = F.kl_div(logp_s, logp_t, log_target=True, reduction="none").sum(dim=-1) * t_sq
        if distill_alpha >= 1.0:
            return kl_c
        ce_c = F.cross_entropy(logits_c, y_chunk, reduction="none")
        return (1.0 - distill_alpha) * ce_c + distill_alpha * kl_c

    # Fixed-depth arms have single readout
    if model.cfg.arm in ("lora_control", "uniform_trunc"):
        step_idx_ro = 0 if model.cfg.arm == "uniform_trunc" else None
        if (not use_distill) and (out.get("logits") is not None):
            logits = out["logits"]  # type: ignore
            ce = F.cross_entropy(logits[mask].float(), targets[mask])
        else:
            h_last: torch.Tensor = out["step_states"][:, :, 0, :]  # type: ignore
            flat_mask = mask.reshape(-1)
            active_idx = torch.nonzero(flat_mask, as_tuple=False).squeeze(-1)
            flat_y = targets.reshape(-1).index_select(0, active_idx)
            D = h_last.shape[-1]
            h_act = h_last.reshape(-1, D).index_select(0, active_idx)
            ht_act = teacher_h.reshape(-1, D).index_select(0, active_idx) if use_distill else None  # type: ignore
            N_act = int(active_idx.numel())
            csize = N_act if (token_chunk_size is None or token_chunk_size >= N_act) else token_chunk_size
            use_ckpt_f = checkpoint_readout and torch.is_grad_enabled() and h_last.requires_grad
            chunks = []
            for start in range(0, N_act, csize):
                end = min(start + csize, N_act)
                hc, yc = h_act[start:end], flat_y[start:end]
                htc = ht_act[start:end] if ht_act is not None else None
                if use_ckpt_f:
                    if htc is not None:
                        lc = grad_checkpoint(
                            lambda _h, _y, _ht: _chunk_single_loss(_h, _y, _ht, step_idx_ro),
                            hc, yc, htc, use_reentrant=False,
                        )
                    else:
                        lc = grad_checkpoint(
                            lambda _h, _y: _chunk_single_loss(_h, _y, None, step_idx_ro),
                            hc, yc, use_reentrant=False,
                        )
                else:
                    lc = _chunk_single_loss(hc, yc, htc, step_idx_ro)
                chunks.append(lc)
            ce = (torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0]).mean()
        return {
            "loss": ce,
            "ce": ce.detach(),
            "expected_steps": torch.tensor(float(model.max_steps), device=device),
            "lb": torch.zeros((), device=device),
        }

    step_states: torch.Tensor = out["step_states"]  # type: ignore  (B, T, S, D)
    pdf: torch.Tensor = out["exit_pdf"].float()     # type: ignore  (B, T, S)
    B, T, S, D = step_states.shape
    flat_mask = mask.reshape(-1)
    active_idx = torch.nonzero(flat_mask, as_tuple=False).squeeze(-1)
    flat_y = targets.reshape(-1).index_select(0, active_idx)
    N_act = int(active_idx.numel())
    csize = N_act if (token_chunk_size is None or token_chunk_size >= N_act) else token_chunk_size
    use_ckpt = checkpoint_readout and torch.is_grad_enabled() and step_states.requires_grad

    if use_distill:
        # Compute frozen teacher log-probs ONCE per token chunk across all S steps (5x faster teacher readout;
        # peak backward VRAM per chunk is O(S * token_chunk_size * V), zero vocab tensors retained pre-backward).
        h_all_act = step_states.reshape(-1, S, D).index_select(0, active_idx)  # (N_act, S, D)
        ht_act = teacher_h.reshape(-1, D).index_select(0, active_idx)         # type: ignore  (N_act, D)

        def _chunk_all_steps(h_cs: torch.Tensor, y_c: torch.Tensor, ht_c: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                t_logits = model.readout_logits(ht_c, step_idx=None).float()
                logp_t = F.log_softmax(t_logits * t_inv, dim=-1)
            step_losses = []
            for s in range(S):
                logits_c = model.readout_logits(h_cs[:, s, :], step_idx=s).float()
                logp_s = F.log_softmax(logits_c * t_inv, dim=-1)
                kl_c = F.kl_div(logp_s, logp_t, log_target=True, reduction="none").sum(dim=-1) * t_sq
                if distill_alpha >= 1.0:
                    step_losses.append(kl_c)
                else:
                    ce_c = F.cross_entropy(logits_c, y_c, reduction="none")
                    step_losses.append((1.0 - distill_alpha) * ce_c + distill_alpha * kl_c)
            return torch.stack(step_losses, dim=-1)  # (csize, S)

        chunks_2d = []
        for start in range(0, N_act, csize):
            end = min(start + csize, N_act)
            h_cs, yc, htc = h_all_act[start:end], flat_y[start:end], ht_act[start:end]
            if use_ckpt:
                c2d = grad_checkpoint(_chunk_all_steps, h_cs, yc, htc, use_reentrant=False)
            else:
                c2d = _chunk_all_steps(h_cs, yc, htc)
            chunks_2d.append(c2d)
        ce_steps = torch.cat(chunks_2d, dim=0) if len(chunks_2d) > 1 else chunks_2d[0]  # (N_act, S)
    else:
        ce_per_step: List[torch.Tensor] = []
        for s in range(S):
            h_s = step_states[:, :, s, :].reshape(-1, D).index_select(0, active_idx)
            chunks = []
            for start in range(0, N_act, csize):
                end = min(start + csize, N_act)
                hc, yc = h_s[start:end], flat_y[start:end]
                if use_ckpt:
                    # Recompute (csize, V) logits during backward -> peak vocab VRAM stays O(csize * V)!
                    ce_c = grad_checkpoint(lambda _h, _y, _s=s: _chunk_single_loss(_h, _y, None, _s), hc, yc, use_reentrant=False)
                else:
                    ce_c = _chunk_single_loss(hc, yc, None, s)
                chunks.append(ce_c)
            ce_per_step.append(torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0])
        ce_steps = torch.stack(ce_per_step, dim=-1)  # (N_act, S)

    lb = tail_load_balance_loss(out, mask, halt_stage=halt_stage) if lb_weight > 0.0 else torch.zeros((), device=device)

    if not halt_stage:
        s_base = min(model.n_blocks - 1, S - 1)
        ce = ce_steps[:, s_base].mean()
        if deep_supervision and S > 1:
            # Supervise ALL non-base steps (both early exits < s_base AND repeat steps > s_base)
            # so repeat_gate and repeat exit adapters receive clean Stage-1 gradients!
            other_cols = [i for i in range(S) if i != s_base]
            ce = (1.0 - stage1_ds_weight) * ce + stage1_ds_weight * ce_steps[:, other_cols].mean()
        total = ce + lb_weight * lb
        return {
            "loss": total,
            "ce": ce.detach(),
            "expected_steps": torch.tensor(float(s_base + 1), device=device),
            "lb": lb.detach(),
        }

    pdf_act = pdf.reshape(-1, S).index_select(0, active_idx)
    steps_vec = torch.arange(1, S + 1, device=device, dtype=torch.float32)
    exp_ce = (pdf_act * ce_steps).sum(dim=-1).mean()
    exp_steps = (pdf_act * steps_vec).sum(dim=-1).mean()
    prior = get_tail_step_prior(S, target_mean_steps, device)
    kl = (pdf_act * (pdf_act.clamp_min(1e-8).log() - prior.clamp_min(1e-8).log())).sum(dim=-1).mean()
    # Optional Stage-2 auxiliary deep-supervision floor: keeps early exits alive without touching exit_pdf/halt_head!
    aux_ds = (aux_ds_weight * ce_steps.mean()) if aux_ds_weight > 0.0 else torch.zeros((), device=device)
    total = exp_ce + aux_ds + step_penalty * exp_steps + kl_weight * kl + lb_weight * lb
    return {
        "loss": total,
        "ce": exp_ce.detach(),
        "expected_steps": exp_steps.detach(),
        "kl": kl.detach(),
        "lb": lb.detach(),
    }


def count_params_breakdown(model: Gemma4AdaptiveTail) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    lora_p = sum(
        p.numel()
        for n, p in model.named_parameters()
        if p.requires_grad and ("lora_A" in n or "lora_B" in n)
    )
    router_p = sum(
        p.numel()
        for n, p in model.named_parameters()
        if p.requires_grad and any(k in n for k in ("router", "step_emb", "prev_block_emb"))
    )
    halt_p = sum(
        p.numel()
        for n, p in model.named_parameters()
        if p.requires_grad and any(k in n for k in ("halt_", "exit_ada_", "exit_projs", "repeat_gate"))
    )
    return {
        "total": int(total),
        "trainable": int(trainable),
        "frozen_base": int(total - trainable),
        "lora": int(lora_p),
        "router": int(router_p),
        "halt_and_exit_ada": int(halt_p),
    }


def estimate_gemma4_tail_flops_per_token(
    model: Gemma4AdaptiveTail,
    seq_len: int,
    mean_tail_steps: float,
    *,
    mode: str = "prefill",                 # prefill | decode
    route_mode: str = "top1_sparse",
    include_lora: bool = True,
    n_readouts: int = 1,
    block_exec_counts: Optional[Sequence[float]] = None,  # exact mean executions per block B_0..B_{M-1}
) -> Dict[str, float]:
    """Approximate forward-pass FLOPs/token (2 * MACs), broken down into Prelude, Tail, and Readout.

    Explicitly accounts for:
      - Prelude `per_layer_model_projection` (`d * L * ple_d`) + Prelude layers (Q/K/V/O + standard MLP + PLE)
      - Exact causal sliding-window context length:
          prefill: `sw - sw*(sw-1)/(2*T)` (for T > sw) else `(T+1)/2`
          decode:  `min(T, sw)` for sliding, `T` for full
      - Tail layers (Q/O only — NO K/V projections — + double-wide MLP + PLE + LoRA)
      - Per-block exact layer-type weights (if `block_exec_counts` is given, else sequential prefix for tail_halt)
      - Hidden-only router + halting head + `n_readouts` LM-head projections (`n_readouts=1` at inference;
        `S_max` during exact stop-loss training!).
    """
    tcfg = model.text_config
    d = int(tcfg.hidden_size)
    L = int(tcfg.num_hidden_layers)
    n_q = int(tcfg.num_attention_heads)
    ple_d = int(getattr(tcfg, "hidden_size_per_layer_input", 0) or 0)
    sw = int(getattr(tcfg, "sliding_window", seq_len) or seq_len)
    r = model.cfg.lora_rank if (include_lora and not model.is_lora_merged) else 0
    V = int(tcfg.vocab_size)
    T = max(1, int(seq_len))

    def _avg_ctx(is_slide: bool) -> float:
        if mode == "decode":
            return float(min(T, sw) if is_slide else T)
        if is_slide and T > sw:
            return float(sw - (sw * (sw - 1)) / (2.0 * T))
        return 0.5 * (T + 1)

    def _layer_macs(li: int, is_tail: bool) -> float:
        lcfg = tcfg.per_layer_config[li]
        hd = int(lcfg.head_dim)
        n_kv = int(lcfg.num_key_value_heads)
        q_dim = n_q * hd
        kv_dim = n_kv * hd
        is_slide = tcfg.layer_types[li] == "sliding_attention"
        ctx = _avg_ctx(is_slide)
        alt_attn = bool(getattr(tcfg, "attention_k_eq_v", False)) and (not is_slide)

        q_o = 2 * d * q_dim
        k_v = 0 if is_tail else (d * kv_dim * (1 if alt_attn else 2))
        attn_mm = 2 * ctx * q_dim
        mult_mlp = 2 if (getattr(tcfg, "use_double_wide_mlp", False) and is_tail) else 1
        inter = int(tcfg.intermediate_size) * mult_mlp
        mlp = 3 * d * inter
        ple = (2 * d * ple_d) if ple_d > 0 else 0

        lora = 0
        if is_tail and r > 0:
            tset = set(model.cfg.lora_targets)
            if "q_proj" in tset:
                lora += r * (d + q_dim)
            if "o_proj" in tset:
                lora += r * (q_dim + d)
            if "gate_proj" in tset:
                lora += r * (d + inter)
            if "up_proj" in tset:
                lora += r * (d + inter)
            if "down_proj" in tset:
                lora += r * (inter + d)
        return float(q_o + k_v + attn_mm + mlp + ple + lora)

    ple_proj_macs = float(d * L * ple_d) if ple_d > 0 else 0.0
    prelude_macs = ple_proj_macs + sum(_layer_macs(li, is_tail=False) for li in range(model.first_kv_shared))
    per_block_macs = [
        sum(_layer_macs(li, is_tail=True) for li in idxs) for idxs in model.block_layer_indices
    ]

    if block_exec_counts is not None:
        raw_tail_macs = sum(float(c) * bm for c, bm in zip(block_exec_counts, per_block_macs))
    elif model.cfg.arm in ("lora_control", "uniform_trunc", "tail_halt"):
        # Sequential execution B_0, B_1, ..., B_{M-1}, then B_{M-1} for any repeat > M
        rem = float(mean_tail_steps)
        raw_tail_macs = 0.0
        for b_idx in range(model.n_blocks):
            use = min(1.0, max(0.0, rem))
            raw_tail_macs += use * per_block_macs[b_idx]
            rem -= use
        if rem > 0:
            raw_tail_macs += rem * per_block_macs[-1]
    else:
        raw_tail_macs = float(mean_tail_steps) * float(np.mean(per_block_macs))

    block_mult = 1.0
    if model.cfg.arm == "callable_tail":
        if route_mode == "top1_full":
            block_mult = float(model.n_blocks)
        elif route_mode == "top1_pair":
            block_mult = 2.0

    router_step = float(d * model.n_blocks) if model.cfg.arm == "callable_tail" else 0.0
    halt_step = float(d) if model.cfg.arm in ("tail_halt", "callable_tail") else 0.0
    tail_macs = block_mult * raw_tail_macs + float(mean_tail_steps) * (router_step + halt_step)
    exit_proj_macs = float(n_readouts * 2 * d * model.cfg.exit_proj_rank) if (model.exit_projs is not None) else 0.0
    readout_macs = float(n_readouts * d * V) + exit_proj_macs

    # Standard 2 FLOPs per MAC
    prelude_flops = 2.0 * prelude_macs
    tail_flops = 2.0 * tail_macs
    readout_flops = 2.0 * readout_macs
    total_flops = prelude_flops + tail_flops + readout_flops
    return {
        "prelude_flops": prelude_flops,
        "tail_flops": tail_flops,
        "readout_flops": readout_flops,
        "total_flops": total_flops,
        "non_readout_flops": prelude_flops + tail_flops,
        "tail_share_of_non_readout": tail_flops / max(prelude_flops + tail_flops, 1.0),
    }


def tail_route_telemetry(out: Dict[str, object], mask: Optional[torch.Tensor] = None, seed: int = 0) -> Dict[str, object]:
    """Summarize exit steps, exit shares, batch-max depth, and block transition types."""
    es_t = out["exit_steps"].detach().cpu()  # type: ignore
    S = out["exit_pdf"].shape[-1]            # type: ignore
    m_np = (
        mask.detach().cpu().numpy().reshape(-1).astype(bool)
        if mask is not None
        else np.ones(es_t.numel(), dtype=bool)
    )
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
        bc = out["block_choices"].detach().cpu().numpy().reshape(-1, S)[m_np]  # type: ignore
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
        modal, agrees = [], []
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
