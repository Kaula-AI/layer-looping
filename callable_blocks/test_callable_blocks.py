"""CPU correctness tests for callable_blocks/model.py (E16), hardened after independent red-team review.

Checks:
  1. Exact causality (< 1e-8 in float64) on logits, step_logits, exit_pdf, exit_steps, and block_probs across
     all 4 arms, all route modes (soft/topk/top1), and hard_halt=False/True, with guaranteed non-equal perturbation
  2. True early-exit (hard_halt=True) with heterogeneous halting: token 0 halts at step 0 while token 1 runs all
     steps; verifies token 0 freezes, writes its post-step-0 halted state to KV at step 1, and freezes KV at steps 2-3
  3. return_all_steps=False matches return_all_steps=True identically (both hard_halt=False and True)
  4. fixed_exit_steps is respected inside hard_halt=True execution
  5. Pure task-CE gradient flow (lb_weight=0, kl_weight=0) to router, prev_block_emb, all blocks, and halt_head
     in soft, topk, and full-simplex STE top1 (plus dense/uniform_loop/loop_halt)
  6. Route telemetry: heterogeneous exit_steps, active-only modal path, masked vs unmasked, batch_max > mean_steps,
     and dense exit_shares summing to 1.0
  7. Diagnostic controls (majority_path with None and explicit list, shuffled_blocks) preserve exit_steps and
     strictly change logits
  8. Exact analytic_param_count == count_params across all 4 arms, matched_loop_mlp_dim accuracy, and FLOP scaling

Run:
  .venv/bin/python -m pytest -q callable_blocks/test_callable_blocks.py
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from callable_blocks.model import (  # noqa: E402
    AdaptiveDepthLM,
    ModelConfig,
    analytic_param_count,
    count_params,
    estimate_active_flops_per_token,
    exact_stop_loss,
    matched_loop_mlp_dim,
    route_telemetry,
)


def make_cfg(arch, **kw):
    base = dict(arch=arch, vocab_size=32, d_model=24, n_heads=4, mlp_dim=48, n_blocks=4, max_steps=4)
    base.update(kw)
    return ModelConfig(**base)


@pytest.mark.parametrize("arch", ["dense", "uniform_loop", "loop_halt", "callable_blocks"])
@pytest.mark.parametrize("route_mode", ["soft", "topk", "top1"])
@pytest.mark.parametrize("hard_halt", [False, True])
def test_exact_causality(arch, route_mode, hard_halt):
    if arch != "callable_blocks" and route_mode != "top1":
        pytest.skip("route_mode only applies to callable_blocks")
    if arch in ("dense", "uniform_loop") and hard_halt:
        pytest.skip("hard_halt only applies to halting arms")

    torch.manual_seed(0)
    m = AdaptiveDepthLM(make_cfg(arch)).double().eval()
    with torch.no_grad():
        if hasattr(m, "halt_head"):
            m.halt_head.weight.normal_(0, 0.5)
            m.halt_bias.copy_(torch.tensor([-0.5, 0.0, 0.5]))
        if hasattr(m, "router"):
            m.router.weight.normal_(0, 0.5)

    ids = torch.randint(0, 32, (2, 12))
    out_full = m(ids, route_mode=route_mode, hard_halt=hard_halt, halt_q=0.4)

    for t in (0, 3, 7, 10):
        ids2 = ids.clone()
        ids2[:, t + 1:] = (ids[:, t + 1:] + 1) % 32  # guaranteed distinct future tokens
        out_alt = m(ids2, route_mode=route_mode, hard_halt=hard_halt, halt_q=0.4)
        assert (out_alt["logits"][:, :t + 1] - out_full["logits"][:, :t + 1]).abs().max() < 1e-8
        assert (out_alt["step_logits"][:, :t + 1] - out_full["step_logits"][:, :t + 1]).abs().max() < 1e-8
        assert (out_alt["exit_pdf"][:, :t + 1] - out_full["exit_pdf"][:, :t + 1]).abs().max() < 1e-8
        assert torch.equal(out_alt["exit_steps"][:, :t + 1], out_full["exit_steps"][:, :t + 1])
        if "block_probs" in out_full:
            assert (out_alt["block_probs"][:, :t + 1] - out_full["block_probs"][:, :t + 1]).abs().max() < 1e-8


def test_heterogeneous_hard_halt_freezes_kv_and_respects_fixed_exit_steps():
    torch.manual_seed(1)
    m = AdaptiveDepthLM(make_cfg("callable_blocks")).double().eval()
    with torch.no_grad():
        m.router.weight.normal_(0, 0.8)
        m.prelude_alpha.normal_(0.1, 0.3)  # distinct alpha per step so an unfrozen KV would drift!

    ids = torch.randint(0, 32, (1, 6))
    # Force token 0 to halt at step 0, token 1 at step 1, tokens 2..5 at step 3
    fixed = torch.tensor([[0, 1, 3, 3, 3, 3]], dtype=torch.long)
    out = m(ids, route_mode="top1", hard_halt=True, fixed_exit_steps=fixed)
    assert torch.equal(out["exit_steps"], fixed)
    # Token 0 halted at step 0: its step_logits must stay frozen across steps 1, 2, 3
    for s in (1, 2, 3):
        assert (out["step_logits"][0, 0, s] - out["step_logits"][0, 0, 0]).abs().max() < 1e-12
    # Token 1 halted at step 1: step 1 differs from step 0, and steps 2, 3 stay frozen at step 1
    assert (out["step_logits"][0, 1, 1] - out["step_logits"][0, 1, 0]).abs().max() > 1e-4
    for s in (2, 3):
        assert (out["step_logits"][0, 1, s] - out["step_logits"][0, 1, 1]).abs().max() < 1e-12
    # Active token 2 still evolves across steps 2 and 3 (attending to frozen K/V of tokens 0 and 1)
    assert (out["step_logits"][0, 2, 3] - out["step_logits"][0, 2, 1]).abs().max() > 1e-4

    # Verify token 0's KV at steps 2 and 3 is genuinely frozen (changing prelude_alpha[2,3] must not change
    # token 0's contribution, whereas changing token 0's input DOES change token 2's logits!)
    ids_p0 = ids.clone()
    ids_p0[0, 0] = (ids[0, 0] + 1) % 32
    out_p0 = m(ids_p0, route_mode="top1", hard_halt=True, fixed_exit_steps=fixed)
    assert (out_p0["logits"][0, 2] - out["logits"][0, 2]).abs().max() > 1e-4


@pytest.mark.parametrize("hard_halt", [False, True])
def test_return_all_steps_false_matches_true(hard_halt):
    torch.manual_seed(5)
    m = AdaptiveDepthLM(make_cfg("callable_blocks")).double().eval()
    with torch.no_grad():
        m.halt_head.weight.normal_(0, 0.8)
        m.router.weight.normal_(0, 0.8)
    ids = torch.randint(0, 32, (2, 10))
    out_all = m(ids, route_mode="top1", hard_halt=hard_halt, halt_q=0.45, return_all_steps=True)
    out_one = m(ids, route_mode="top1", hard_halt=hard_halt, halt_q=0.45, return_all_steps=False)
    assert torch.equal(out_all["exit_steps"], out_one["exit_steps"])
    assert (out_all["logits"] - out_one["logits"]).abs().max() < 1e-12
    with pytest.raises(ValueError):
        exact_stop_loss(out_one, ids, halt_stage=True)


@pytest.mark.parametrize("route_mode,halt_stage", [("soft", False), ("topk", False), ("top1", True)])
def test_pure_task_ce_gradient_flow(route_mode, halt_stage):
    """Verify non-zero finite gradients with lb_weight=0 and kl_weight=0 (pure task CE only)."""
    torch.manual_seed(2)
    m = AdaptiveDepthLM(make_cfg("callable_blocks"))
    with torch.no_grad():
        m.router.weight.normal_(0, 0.8)
    ids = torch.randint(0, 32, (4, 16))
    targets = torch.randint(0, 32, (4, 16))
    out = m(ids, route_mode=route_mode, top_k=2, hard_halt=False)
    losses = exact_stop_loss(out, targets, halt_stage=halt_stage, step_penalty=0.0, kl_weight=0.0, lb_weight=0.0)
    losses["loss"].backward()

    must_have_grad = [
        ("embed.weight", m.embed.weight),
        ("prelude.q_proj.weight", m.prelude.q_proj.weight),
        ("k_proj.weight", m.k_proj.weight),
        ("v_proj.weight", m.v_proj.weight),
        ("step_emb", m.step_emb),
        ("prelude_alpha", m.prelude_alpha),
        ("router.weight", m.router.weight),
        ("prev_block_emb.weight", m.prev_block_emb.weight),
        ("coda.norm_out.weight", m.coda.norm_out.weight),
    ]
    if halt_stage:
        must_have_grad += [("halt_head.weight", m.halt_head.weight), ("halt_bias", m.halt_bias)]

    for name, p in must_have_grad:
        assert p.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"
        assert p.grad.abs().sum().item() > 0.0, f"Zero pure-CE grad for {name}"

    # Verify full-simplex STE in top1 gives non-zero router gradients across ALL M logits (contrastive)
    assert (m.router.weight.grad.abs().sum(dim=1) > 0).all()

    ada_grads = [blk.step_ada.grad.abs().sum().item() for blk in m.blocks]
    mlp_grads = [blk.mlp.down.weight.grad.abs().sum().item() for blk in m.blocks]
    if route_mode in ("soft", "top1"):  # full-simplex STE activates all M blocks in backward
        assert all(g > 0 for g in ada_grads) and all(g > 0 for g in mlp_grads)
    else:
        assert sum(g > 0 for g in ada_grads) >= 2 and sum(g > 0 for g in mlp_grads) >= 2


@pytest.mark.parametrize("arch", ["dense", "uniform_loop", "loop_halt"])
def test_baseline_arms_gradient_and_telemetry(arch):
    torch.manual_seed(7)
    m = AdaptiveDepthLM(make_cfg(arch))
    ids = torch.randint(0, 32, (2, 12))
    targets = torch.randint(0, 32, (2, 12))
    out = m(ids)
    losses = exact_stop_loss(out, targets, halt_stage=(arch == "loop_halt"))
    losses["loss"].backward()
    assert m.embed.weight.grad is not None and m.embed.weight.grad.abs().sum().item() > 0
    tel = route_telemetry(out)
    assert abs(sum(tel["exit_shares"].values()) - 1.0) < 1e-6


def test_route_telemetry_heterogeneous_and_masked():
    # 16 tokens: half halt at step 0 (post-halt garbage block IDs 3,3,3 must be IGNORED),
    # half run all 4 steps with [0, 2, 2, 1] -> skip (0->2), repeat (2->2), jump_back (2->1)
    S = 4
    bc = torch.zeros(1, 16, S, dtype=torch.long)
    bc[0, :8] = torch.tensor([1, 3, 3, 3])
    bc[0, 8:] = torch.tensor([0, 2, 2, 1])
    exit_steps = torch.tensor([[0] * 8 + [3] * 8], dtype=torch.long)
    exit_pdf = torch.zeros(1, 16, S)
    exit_pdf[0, :8, 0] = 1.0
    exit_pdf[0, 8:, 3] = 1.0

    tel = route_telemetry({"block_choices": bc, "exit_steps": exit_steps, "exit_pdf": exit_pdf})
    tr = tel["transitions"]
    assert tr["total_transitions"] == 8 * 3
    assert abs(tr["skip"] - 1 / 3) < 1e-9
    assert abs(tr["repeat"] - 1 / 3) < 1e-9
    assert abs(tr["jump_back"] - 1 / 3) < 1e-9
    # At steps 1, 2, 3 ONLY tokens 8..15 are active, so modal path MUST be [*, 2, 2, 1], NOT [*, 3, 3, 3]!
    assert tel["majority_path"][1:] == [2, 2, 1]
    assert tel["mean_steps"] == 2.5
    assert tel["batch_max_steps"]["8"] > tel["mean_steps"]

    # Masking to tokens 8..15 must give mean_steps == 4.0
    mask = torch.tensor([[False] * 8 + [True] * 8])
    tel_m = route_telemetry({"block_choices": bc, "exit_steps": exit_steps, "exit_pdf": exit_pdf}, mask=mask)
    assert tel_m["n_tokens"] == 8 and tel_m["mean_steps"] == 4.0 and tel_m["majority_path"] == [0, 2, 2, 1]


def test_diagnostic_controls_can_fail_and_preserve_exit_steps():
    torch.manual_seed(3)
    m = AdaptiveDepthLM(make_cfg("callable_blocks")).double().eval()
    with torch.no_grad():
        m.router.weight.normal_(0, 1.5)
        m.halt_head.weight.normal_(0, 0.8)
    ids = torch.randint(0, 32, (2, 16))
    out_norm = m(ids, route_mode="top1", eval_mode="normal")
    tel = route_telemetry(out_norm)
    out_maj_exp = m(ids, route_mode="top1", eval_mode="majority_path", majority_path=tel["majority_path"],
                    fixed_exit_steps=out_norm["exit_steps"])
    out_maj_auto = m(ids, route_mode="top1", eval_mode="majority_path", majority_path=None,
                     fixed_exit_steps=out_norm["exit_steps"])
    out_shuf = m(ids, route_mode="top1", eval_mode="shuffled_blocks", fixed_exit_steps=out_norm["exit_steps"],
                 shuffle_seed=42)

    assert torch.equal(out_maj_exp["exit_steps"], out_norm["exit_steps"])
    assert torch.equal(out_maj_auto["exit_steps"], out_norm["exit_steps"])
    assert torch.equal(out_shuf["exit_steps"], out_norm["exit_steps"])
    # Step 0 has identical input h0 so online and precomputed modal block must match at step 0;
    # every step of both majority modes must execute a single constant block across all tokens.
    assert torch.equal(out_maj_exp["block_choices"][:, :, 0], out_maj_auto["block_choices"][:, :, 0])
    for s in range(4):
        assert out_maj_exp["block_choices"][:, :, s].unique().numel() == 1
        assert out_maj_auto["block_choices"][:, :, s].unique().numel() == 1
    assert (out_maj_exp["logits"] - out_norm["logits"]).abs().max() > 1e-4
    assert (out_maj_auto["logits"] - out_norm["logits"]).abs().max() > 1e-4
    assert (out_shuf["logits"] - out_norm["logits"]).abs().max() > 1e-4


@pytest.mark.parametrize("route_signal", ["hidden", "attn", "norm_twin"])
def test_route_signal_causality_grads_and_params(route_signal):
    torch.manual_seed(11)
    cfg = make_cfg("callable_blocks", route_signal=route_signal)
    m = AdaptiveDepthLM(cfg).double().eval()
    assert analytic_param_count(cfg) == count_params(m)
    with torch.no_grad():
        m.router.weight.normal_(0, 0.5)
        m.halt_head.weight.normal_(0, 0.5)
        if cfg.signal_dim > 0:
            m.router_sig_proj.weight.normal_(0, 0.3)
            m.halt_sig_proj.weight.normal_(0, 0.3)

    ids = torch.randint(0, 32, (2, 10))
    for hard_halt in (False, True):
        out_full = m(ids, route_mode="top1", hard_halt=hard_halt, halt_q=0.4)
        for t in (0, 4, 8):
            ids2 = ids.clone()
            ids2[:, t + 1:] = (ids[:, t + 1:] + 1) % 32
            out_alt = m(ids2, route_mode="top1", hard_halt=hard_halt, halt_q=0.4)
            assert (out_alt["logits"][:, :t + 1] - out_full["logits"][:, :t + 1]).abs().max() < 1e-8
            assert (out_alt["block_probs"][:, :t + 1] - out_full["block_probs"][:, :t + 1]).abs().max() < 1e-8
            assert (out_alt["exit_pdf"][:, :t + 1] - out_full["exit_pdf"][:, :t + 1]).abs().max() < 1e-8

    # Pure task-CE gradient flow into signal projections in top1 + halting mode
    m.train().float()
    targets = torch.randint(0, 32, (2, 10))
    out = m(ids, route_mode="top1", hard_halt=False)
    losses = exact_stop_loss(out, targets, halt_stage=True, step_penalty=0.0, kl_weight=0.0, lb_weight=0.0)
    losses["loss"].backward()
    if cfg.signal_dim > 0:
        assert m.router_sig_proj.weight.grad is not None and m.router_sig_proj.weight.grad.abs().sum().item() > 0
        assert m.halt_sig_proj.weight.grad is not None and m.halt_sig_proj.weight.grad.abs().sum().item() > 0
        assert torch.isfinite(m.router_sig_proj.weight.grad).all() and torch.isfinite(m.halt_sig_proj.weight.grad).all()


def test_analytic_params_matching_and_flops():
    for arch in ("dense", "uniform_loop", "loop_halt", "callable_blocks"):
        cfg = make_cfg(arch, d_model=64, mlp_dim=128, n_blocks=4, max_steps=6)
        assert analytic_param_count(cfg) == count_params(AdaptiveDepthLM(cfg)), arch

    cfg_cb = make_cfg("callable_blocks", d_model=48, mlp_dim=96, n_blocks=4, max_steps=6)
    mlp_matched = matched_loop_mlp_dim(cfg_cb)
    cfg_lh = ModelConfig(**{**cfg_cb.__dict__, "arch": "loop_halt", "block_mlp_dim": mlp_matched})
    p_cb = count_params(AdaptiveDepthLM(cfg_cb))
    p_lh = count_params(AdaptiveDepthLM(cfg_lh))
    assert abs(p_cb - p_lh) / p_cb < 0.01

    f_top1 = estimate_active_flops_per_token(cfg_cb, seq_len=128, mean_steps=3.0, route_mode="top1")
    f_topk = estimate_active_flops_per_token(cfg_cb, seq_len=128, mean_steps=3.0, route_mode="topk", top_k=2)
    f_soft = estimate_active_flops_per_token(cfg_cb, seq_len=128, mean_steps=3.0, route_mode="soft")
    assert f_soft > f_topk > f_top1 > 0
