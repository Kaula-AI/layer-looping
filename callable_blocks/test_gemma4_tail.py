"""CPU verification tests for E16b `callable_blocks/gemma4_tail.py` on tiny synthetic Gemma4ForCausalLM.

Verifies:
  1. Bit-for-bit identity init at step 0 across all arms (including repeat regime S_max > M) past sliding_window,
     with non-unit `layer_scalar` and `attention_k_eq_v=True`.
  2. Exact causality (< 1e-10 in float64) across all arms, routing modes, hard_halt, and sparse_exec.
  3. Zero KV-cache mismatch & exact sparse-execution parity (dense vs hard_halt vs sparse_exec)
     in prefill (T > sliding_window), custom shifted position_ids, cached continuation, and batched decode.
  4. Memory-safe chunked exact stop-loss numerical, gradient, and O(1) peak vocab-tensor VRAM verification
     (via `torch.autograd.graph.saved_tensors_hooks`).
  5. `bfloat16` base model + `float32` trainable adapters (parity + non-zero AdamW parameter updates).
  6. `top1_pair` invariants: rival-only blocks keep `p.grad is None`, `tau` scales router grads, `runner_up` mode,
     and `sparse_exec=True` == `sparse_exec=False`.
  7. `generate_greedy` edge cases (`B=1`, `sparse_exec=False` on `callable_tail`, left-padded `attention_mask`,
     `eos_token_id`, `max_new_tokens==0`, dead prompt-token skipping, and `halted.all()` early loop break).
  8. Controls (`majority_path` required, `shuffled_blocks`, `shuffled_exits`), `n_blocks==1` guard, and FLOPs.
"""
import copy
import os
import sys

import pytest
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


def make_tiny_gemma4(
    seed: int = 0,
    dtype=torch.float64,
    attn_impl: str = "sdpa",
    non_unit_scalar: bool = True,
    k_eq_v: bool = True,
) -> Gemma4ForCausalLM:
    """10-layer tiny Gemma-4: 4 Prelude layers (L0..3) + 6 KV-shared double-wide-MLP Tail layers (L4..9),
    sliding_window=12, PLE=8, different sliding/global head dims (12 vs 24), final softcap=30."""
    S_, F_ = "sliding_attention", "full_attention"
    torch.manual_seed(seed)
    cfg = Gemma4TextConfig(
        vocab_size=97,
        vocab_size_per_layer_input=97,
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
        attention_k_eq_v=k_eq_v,
        initializer_range=0.2,
        sliding_window=12,
        layer_types=[S_, S_, S_, F_, S_, S_, F_, S_, S_, F_],
        max_position_embeddings=256,
        final_logit_softcapping=30.0,
    )
    cfg._attn_implementation = attn_impl
    m = Gemma4ForCausalLM(cfg).to(dtype).eval()
    if non_unit_scalar:
        g = torch.Generator().manual_seed(seed + 1000)
        with torch.no_grad():
            for layer in m.model.layers:
                layer.layer_scalar.fill_(float(0.75 + 0.5 * torch.rand((), generator=g).item()))
    return m


def _randomize_adapters_and_gates(wrapped: Gemma4AdaptiveTail, seed: int = 7):
    """Give LoRA B, halt head, exit_ada, repeat_gate, and router non-trivial weights."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in wrapped.named_parameters():
            if not p.requires_grad:
                continue
            if "lora_B" in name:
                p.copy_(torch.randn(p.shape, generator=g, dtype=p.dtype) * 0.15)
            elif name == "halt_head.weight":
                p.copy_(torch.randn(p.shape, generator=g, dtype=p.dtype) * 1.5)
            elif name == "halt_bias":
                p.fill_(0.0)
            elif name in ("exit_ada_scale", "exit_ada_shift", "repeat_gate"):
                p.copy_(torch.randn(p.shape, generator=g, dtype=p.dtype) * 0.15)
            elif name in ("router.weight", "step_emb", "prev_block_emb.weight"):
                p.copy_(torch.randn(p.shape, generator=g, dtype=p.dtype) * 0.8)
            elif name == "router_step_bias":
                p.zero_()


@pytest.mark.parametrize(
    "arm,max_steps,route_mode",
    [
        ("lora_control", 3, "top1_pair"),
        ("tail_halt", 3, "top1_pair"),
        ("tail_halt", 5, "top1_pair"),
        ("callable_tail", 3, "top1_full"),
        ("callable_tail", 3, "top1_pair"),
        ("callable_tail", 5, "top1_pair"),
    ],
)
def test_identity_init_past_sliding_window(arm, max_steps, route_mode):
    base_ref = make_tiny_gemma4(seed=0, dtype=torch.float64, non_unit_scalar=True, k_eq_v=True)
    base_wrap = copy.deepcopy(base_ref)
    ids = torch.randint(0, 97, (2, 24), generator=torch.Generator().manual_seed(11))

    with torch.no_grad():
        ref_logits = base_ref(ids, use_cache=False).logits
        wrapped = Gemma4AdaptiveTail(
            base_wrap, TailConfig(arm=arm, n_blocks=3, max_steps=max_steps, lora_rank=8)
        ).eval()
        out = wrapped(ids, route_mode=route_mode, hard_halt=True, sparse_exec=True, halt_q=0.5)
        diff = (out["logits"] - ref_logits).abs().max().item()
        assert diff < 1e-11, f"Identity init drift for {arm} (S={max_steps}, {route_mode}): {diff}"
        if arm in ("tail_halt", "callable_tail"):
            assert (out["exit_steps"] == 2).all()


@pytest.mark.parametrize("arm", ["lora_control", "uniform_trunc", "tail_halt", "callable_tail"])
@pytest.mark.parametrize("hard_halt,sparse_exec", [(False, False), (True, False), (True, True)])
def test_exact_causality_past_sliding_window(arm, hard_halt, sparse_exec):
    base = make_tiny_gemma4(seed=1, dtype=torch.float64)
    ms = 2 if arm == "uniform_trunc" else (4 if arm in ("tail_halt", "callable_tail") else 3)
    wrapped = Gemma4AdaptiveTail(base, TailConfig(arm=arm, n_blocks=3, max_steps=ms, lora_rank=8)).eval()
    _randomize_adapters_and_gates(wrapped, seed=42)

    g = torch.Generator().manual_seed(3)
    ids_a = torch.randint(0, 97, (2, 20), generator=g)
    ids_b = ids_a.clone()
    cutoff = 13
    ids_b[:, cutoff + 1:] = (ids_b[:, cutoff + 1:] + 17) % 97

    with torch.no_grad():
        oa = wrapped(ids_a, hard_halt=hard_halt, sparse_exec=sparse_exec, return_step_logits=True)
        ob = wrapped(ids_b, hard_halt=hard_halt, sparse_exec=sparse_exec, return_step_logits=True)

        assert (oa["logits"][:, :cutoff + 1] - ob["logits"][:, :cutoff + 1]).abs().max().item() < 1e-10
        assert (oa["step_logits"][:, :cutoff + 1] - ob["step_logits"][:, :cutoff + 1]).abs().max().item() < 1e-10
        assert (oa["exit_pdf"][:, :cutoff + 1] - ob["exit_pdf"][:, :cutoff + 1]).abs().max().item() < 1e-10
        if "block_probs" in oa:
            assert (oa["block_probs"][:, :cutoff + 1] - ob["block_probs"][:, :cutoff + 1]).abs().max().item() < 1e-10


@pytest.mark.parametrize("arm", ["tail_halt", "callable_tail"])
@pytest.mark.parametrize("attn_impl", ["sdpa", "eager"])
def test_zero_kv_mismatch_and_sparse_exec_parity(arm, attn_impl):
    base = make_tiny_gemma4(seed=2, dtype=torch.float64, attn_impl=attn_impl)
    wrapped = Gemma4AdaptiveTail(base, TailConfig(arm=arm, n_blocks=3, max_steps=5, lora_rank=8)).eval()
    _randomize_adapters_and_gates(wrapped, seed=99)

    ids = torch.randint(0, 97, (3, 22), generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        o_soft = wrapped(ids, hard_halt=False, sparse_exec=False, halt_q=0.5)
        o_hard = wrapped(ids, hard_halt=True, sparse_exec=False, halt_q=0.5)
        o_sparse = wrapped(ids, hard_halt=True, sparse_exec=True, halt_q=0.5)

        assert torch.unique(o_soft["exit_steps"]).numel() >= 2
        assert torch.equal(o_soft["exit_steps"], o_hard["exit_steps"])
        assert torch.equal(o_soft["exit_steps"], o_sparse["exit_steps"])
        assert (o_soft["logits"] - o_hard["logits"]).abs().max().item() < 1e-10
        assert (o_soft["logits"] - o_sparse["logits"]).abs().max().item() < 1e-10
        assert o_sparse["tail_tokens_executed"] < 3 * 22 * 5


def test_custom_shifted_position_ids_sparse_parity():
    """Regression test for Red-Team #5: shifted/custom RoPE position_ids with attention_mask=None
    must still match dense execution under sparse_exec=True."""
    base = make_tiny_gemma4(seed=14, dtype=torch.float64)
    wrapped = Gemma4AdaptiveTail(base, TailConfig(arm="callable_tail", n_blocks=3, max_steps=4, lora_rank=8)).eval()
    _randomize_adapters_and_gates(wrapped, seed=61)

    ids = torch.randint(0, 97, (2, 18), generator=torch.Generator().manual_seed(62))
    # Custom shifted position_ids (e.g. packed or left-shifted RoPE offsets)
    pos_ids = torch.stack([torch.arange(18) + 7, torch.arange(18) + 23], dim=0)
    with torch.no_grad():
        o_dense = wrapped(ids, position_ids=pos_ids, hard_halt=False, sparse_exec=False)
        o_sparse = wrapped(ids, position_ids=pos_ids, hard_halt=True, sparse_exec=True)
        assert torch.equal(o_dense["exit_steps"], o_sparse["exit_steps"])
        assert (o_dense["logits"] - o_sparse["logits"]).abs().max().item() < 1e-10


@pytest.mark.parametrize("arm", ["tail_halt", "callable_tail"])
def test_cached_autoregressive_decode_exact_parity(arm):
    base = make_tiny_gemma4(seed=3, dtype=torch.float64)
    wrapped = Gemma4AdaptiveTail(base, TailConfig(arm=arm, n_blocks=3, max_steps=4, lora_rank=8)).eval()
    _randomize_adapters_and_gates(wrapped, seed=123)

    prompt = torch.randint(0, 97, (2, 14), generator=torch.Generator().manual_seed(17))
    gen = wrapped.generate_greedy(prompt, max_new_tokens=6, halt_q=0.5, sparse_exec=True)
    full_ids = gen["ids"]
    assert full_ids.shape == (2, 20)

    with torch.no_grad():
        ref = wrapped(full_ids, use_cache=False, hard_halt=False, sparse_exec=False, halt_q=0.5)
        assert torch.equal(ref["exit_steps"][:, 13:19], gen["gen_exit_steps"])
        assert torch.equal(ref["logits"][:, 13:19, :].argmax(dim=-1), gen["generated_ids"])


def test_generate_greedy_edge_cases_and_early_break():
    """Regression test for Red-Team #6 & #10: B=1, sparse_exec=False on callable_tail never runs top1_pair,
    dead prompt tokens skipped, left-padded attention_mask, eos_token_id, max_new_tokens==0, early break."""
    base = make_tiny_gemma4(seed=15, dtype=torch.float64)
    wrapped = Gemma4AdaptiveTail(base, TailConfig(arm="callable_tail", n_blocks=3, max_steps=4, lora_rank=4)).eval()
    _randomize_adapters_and_gates(wrapped, seed=88)

    # max_new_tokens == 0
    p1 = torch.randint(0, 97, (1, 10), generator=torch.Generator().manual_seed(1))
    g0 = wrapped.generate_greedy(p1, max_new_tokens=0)
    assert g0["generated_ids"].shape == (1, 0) and g0["total_tail_tokens_executed"] == 0

    # B=1 sparse_exec=True vs sparse_exec=False must produce identical tokens (no stochastic top1_pair at eval!)
    gs = wrapped.generate_greedy(p1, max_new_tokens=5, sparse_exec=True)
    gd = wrapped.generate_greedy(p1, max_new_tokens=5, sparse_exec=False)
    assert torch.equal(gs["generated_ids"], gd["generated_ids"])
    assert torch.equal(gs["gen_exit_steps"], gd["gen_exit_steps"])

    # Force immediate step-0 exit -> verify early loop break (steps_completed == 1, tail_tokens_executed == 1)
    with torch.no_grad():
        wrapped.halt_bias.fill_(10.0)
        wrapped.halt_head.weight.zero_()
    out_early = wrapped(p1[:, -1:], hard_halt=True, sparse_exec=True, return_step_states=False)
    assert out_early["steps_completed"] == 1
    assert out_early["tail_tokens_executed"] == 1

    # Left-padded batched generate_greedy matches unpadded single-sequence generate_greedy!
    wrapped2 = Gemma4AdaptiveTail(
        make_tiny_gemma4(seed=16, dtype=torch.float64),
        TailConfig(arm="tail_halt", n_blocks=3, max_steps=4, lora_rank=4),
    ).eval()
    _randomize_adapters_and_gates(wrapped2, seed=91)
    seq_a = torch.randint(1, 97, (1, 8), generator=torch.Generator().manual_seed(2))
    seq_b = torch.randint(1, 97, (1, 11), generator=torch.Generator().manual_seed(3))
    padded = torch.cat([torch.cat([torch.zeros((1, 3), dtype=torch.long), seq_a], dim=1), seq_b], dim=0)
    amask = torch.tensor([[0, 0, 0] + [1] * 8, [1] * 11], dtype=torch.long)

    g_batch = wrapped2.generate_greedy(padded, max_new_tokens=4, attention_mask=amask, sparse_exec=True)
    g_a = wrapped2.generate_greedy(seq_a, max_new_tokens=4, sparse_exec=True)
    g_b = wrapped2.generate_greedy(seq_b, max_new_tokens=4, sparse_exec=True)
    assert torch.equal(g_batch["generated_ids"][0], g_a["generated_ids"][0])
    assert torch.equal(g_batch["generated_ids"][1], g_b["generated_ids"][0])

    # eos_token_id early stop (stops at the first occurrence of eos_tok)
    eos_tok = int(g_a["generated_ids"][0, 1].item())
    first_hit = int((g_a["generated_ids"][0] == eos_tok).nonzero(as_tuple=False)[0].item()) + 1
    g_eos = wrapped2.generate_greedy(seq_a, max_new_tokens=10, eos_token_id=eos_tok, sparse_exec=True)
    assert g_eos["generated_ids"].shape[1] == first_hit
    assert int(g_eos["generated_ids"][0, -1].item()) == eos_tok


def test_memory_safe_stop_loss_parity_vram_bound_and_branches():
    """Regression test for Red-Team #1: checkpointed stop-loss matches unchunked & materialized ref,
    retains ZERO vocab-sized tensors in autograd before backward, and handles all branches cleanly."""
    base = make_tiny_gemma4(seed=4, dtype=torch.float64)
    wrapped = Gemma4AdaptiveTail(base, TailConfig(arm="tail_halt", n_blocks=3, max_steps=4, lora_rank=4)).train()
    _randomize_adapters_and_gates(wrapped, seed=7)

    ids = torch.randint(0, 97, (2, 16), generator=torch.Generator().manual_seed(8))
    targets = torch.randint(0, 97, (2, 16), generator=torch.Generator().manual_seed(9))
    targets[:, :3] = -100

    # Track saved vocab-sized tensors (last dim == vocab_size == 97) during forward + loss
    vocab_saved = []

    def pack_hook(x):
        if x.ndim >= 2 and x.shape[-1] == 97:
            vocab_saved.append(tuple(x.shape))
        return x

    def unpack_hook(x):
        return x

    with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
        out_ckpt = wrapped(ids, hard_halt=False, compute_exit_logits=False, return_step_states=True)
        loss_ckpt = memory_safe_stop_loss(
            wrapped, out_ckpt, targets, halt_stage=True, step_penalty=0.01, kl_weight=0.02,
            target_mean_steps=2.5, token_chunk_size=7, checkpoint_readout=True,
        )
    # With compute_exit_logits=False and checkpoint_readout=True, ZERO vocab-sized tensors are saved pre-backward!
    assert len(vocab_saved) == 0, f"Unexpected vocab tensors retained pre-backward: {vocab_saved}"

    # Verify exact loss & gradient parity against uncheckpointed unchunked reference
    wrapped.zero_grad()
    loss_ckpt["loss"].backward()
    grads_ckpt = {n: p.grad.clone() for n, p in wrapped.named_parameters() if p.grad is not None}

    out_ref = wrapped(ids, hard_halt=False, compute_exit_logits=True, return_step_states=True, return_step_logits=True)
    loss_ref = memory_safe_stop_loss(
        wrapped, out_ref, targets, halt_stage=True, step_penalty=0.01, kl_weight=0.02,
        target_mean_steps=2.5, token_chunk_size=None, checkpoint_readout=False,
    )
    assert abs(loss_ckpt["loss"].item() - loss_ref["loss"].item()) < 1e-12
    wrapped.zero_grad()
    loss_ref["loss"].backward()
    for n, g_c in grads_ckpt.items():
        assert (g_c - dict(wrapped.named_parameters())[n].grad).abs().max().item() < 1e-6

    # Check Stage-1 deep_supervision, all -100 targets, and uniform_trunc branch
    l_s1 = memory_safe_stop_loss(wrapped, out_ref, targets, halt_stage=False, deep_supervision=True, checkpoint_readout=False)
    assert torch.isfinite(l_s1["loss"])
    l_empty = memory_safe_stop_loss(wrapped, out_ref, torch.full_like(targets, -100), halt_stage=True)
    assert l_empty["loss"].item() == 0.0

    ut = Gemma4AdaptiveTail(make_tiny_gemma4(seed=4, dtype=torch.float32), TailConfig(arm="uniform_trunc", n_blocks=3, max_steps=2, lora_rank=4)).train()
    o_ut = ut(ids, compute_exit_logits=False, return_step_states=True)
    l_ut = memory_safe_stop_loss(ut, o_ut, targets, halt_stage=False)
    l_ut["loss"].backward()
    assert ut.exit_ada_scale.grad.norm().item() > 0


def test_bfloat16_base_with_fp32_adapters():
    """Regression test for Red-Team #3: bf16 base weights keep fp32 trainable parameters and update cleanly."""
    base = make_tiny_gemma4(seed=20, dtype=torch.bfloat16)
    wrapped = Gemma4AdaptiveTail(base, TailConfig(arm="callable_tail", n_blocks=3, max_steps=4, lora_rank=8)).train()
    for n, p in wrapped.named_parameters():
        if p.requires_grad:
            assert p.dtype == torch.float32, f"Trainable param {n} has dtype {p.dtype}, expected float32"

    ids = torch.randint(0, 97, (2, 16), generator=torch.Generator().manual_seed(21))
    targets = torch.randint(0, 97, (2, 16), generator=torch.Generator().manual_seed(22))
    opt = torch.optim.AdamW([p for p in wrapped.parameters() if p.requires_grad], lr=3e-4)

    before = wrapped.halt_head.weight.detach().clone()
    out = wrapped(ids, route_mode="top1_pair", sparse_exec=True, compute_exit_logits=False)
    loss = memory_safe_stop_loss(wrapped, out, targets, halt_stage=True, token_chunk_size=8)["loss"]
    loss.backward()
    opt.step()
    assert torch.isfinite(loss)
    assert (wrapped.halt_head.weight - before).abs().max().item() > 0


def test_top1_pair_no_rival_grad_and_tau_scaling():
    """Regression test for Red-Team #2: rival-only blocks get p.grad=None, tau scales router grads,
    runner_up mode works, and top1_pair sparse_exec=True matches sparse_exec=False."""
    base = make_tiny_gemma4(seed=25, dtype=torch.float32)
    wrapped = Gemma4AdaptiveTail(base, TailConfig(arm="callable_tail", n_blocks=3, max_steps=3, lora_rank=4)).train()
    # Force ALL tokens to pick block 0 at all steps, with runner_up = block 1 (block 2 untouched!)
    with torch.no_grad():
        wrapped.router_step_bias.copy_(torch.tensor([[5.0, 1.0, -5.0]] * 3))
    ids = torch.randint(0, 97, (2, 12), generator=torch.Generator().manual_seed(26))
    targets = torch.randint(0, 97, (2, 12), generator=torch.Generator().manual_seed(27))

    # Check rival block 1 (layers 6, 7) receives NO gradient (p.grad is None!) while block 0 (layers 4, 5) gets grad
    wrapped.zero_grad(set_to_none=True)
    out1 = wrapped(ids, route_mode="top1_pair", rival_mode="runner_up", tau=1.0, sparse_exec=True, compute_exit_logits=False)
    loss1 = memory_safe_stop_loss(wrapped, out1, targets, halt_stage=True, lb_weight=0.0, checkpoint_readout=False)["loss"]
    loss1.backward()
    g_bias_tau1 = wrapped.router_step_bias.grad.clone()

    for li in wrapped.block_layer_indices[1]:
        for name, p in wrapped.base_model.model.layers[li].named_parameters():
            if p.requires_grad:
                assert p.grad is None, f"Rival-only block 1 layer {li} param {name} should have grad=None"
    b0_grad = sum(
        p.grad.norm().item() for li in wrapped.block_layer_indices[0]
        for p in wrapped.base_model.model.layers[li].parameters() if p.grad is not None
    )
    assert b0_grad > 0

    # Check tau=4.0 changes router_step_bias gradient cleanly
    wrapped.zero_grad(set_to_none=True)
    out4 = wrapped(ids, route_mode="top1_pair", rival_mode="runner_up", tau=4.0, sparse_exec=True, compute_exit_logits=False)
    loss4 = memory_safe_stop_loss(wrapped, out4, targets, halt_stage=True, lb_weight=0.0, checkpoint_readout=False)["loss"]
    loss4.backward()
    g_bias_tau4 = wrapped.router_step_bias.grad.clone()
    assert (g_bias_tau1 - g_bias_tau4).abs().max().item() > 1e-4

    # Check top1_pair sparse_exec=True == sparse_exec=False (deterministic runner_up)
    with torch.no_grad():
        os_ = wrapped(ids, route_mode="top1_pair", rival_mode="runner_up", sparse_exec=True)
        od_ = wrapped(ids, route_mode="top1_pair", rival_mode="runner_up", sparse_exec=False)
        assert (os_["logits"] - od_["logits"]).abs().max().item() < 1e-5


def test_padding_mask_and_multitoken_cached_continuation():
    base = make_tiny_gemma4(seed=10, dtype=torch.float64)
    wrapped = Gemma4AdaptiveTail(base, TailConfig(arm="callable_tail", n_blocks=3, max_steps=4, lora_rank=8)).eval()
    _randomize_adapters_and_gates(wrapped, seed=55)

    ids = torch.randint(0, 97, (2, 18), generator=torch.Generator().manual_seed(31))
    attn_mask = torch.ones((2, 18), dtype=torch.long)
    attn_mask[0, :4] = 0
    attn_mask[1, :2] = 0
    with torch.no_grad():
        o_dense = wrapped(ids, attention_mask=attn_mask, hard_halt=False, sparse_exec=False)
        o_sparse = wrapped(ids, attention_mask=attn_mask, hard_halt=True, sparse_exec=True)
        assert torch.equal(o_dense["exit_steps"], o_sparse["exit_steps"])
        assert (o_dense["logits"] - o_sparse["logits"]).abs().max().item() < 1e-10

    ids2 = torch.randint(0, 97, (2, 19), generator=torch.Generator().manual_seed(32))
    with torch.no_grad():
        o_full = wrapped(ids2, use_cache=False, hard_halt=False, sparse_exec=False)
        o_p1 = wrapped(ids2[:, :14], use_cache=True, hard_halt=True, sparse_exec=True)
        o_p2 = wrapped(
            ids2[:, 14:], past_key_values=o_p1["past_key_values"], use_cache=True,
            hard_halt=True, sparse_exec=True,
        )
        assert torch.equal(o_full["exit_steps"][:, 14:], o_p2["exit_steps"])
        assert (o_full["logits"][:, 14:] - o_p2["logits"]).abs().max().item() < 1e-10


@pytest.mark.parametrize("arm,route_mode", [("tail_halt", "top1_pair"), ("callable_tail", "top1_full"), ("callable_tail", "top1_pair")])
def test_gradient_flow_and_frozen_base(arm, route_mode):
    base = make_tiny_gemma4(seed=5, dtype=torch.float32)
    wrapped = Gemma4AdaptiveTail(base, TailConfig(arm=arm, n_blocks=3, max_steps=4, lora_rank=8)).train()
    ids = torch.randint(0, 97, (2, 16), generator=torch.Generator().manual_seed(19))
    targets = torch.randint(0, 97, (2, 16), generator=torch.Generator().manual_seed(20))

    opt = torch.optim.AdamW([p for p in wrapped.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(2):
        opt.zero_grad()
        out = wrapped(ids, route_mode=route_mode, sparse_exec=True, hard_halt=False, compute_exit_logits=False)
        losses = memory_safe_stop_loss(
            wrapped, out, targets, halt_stage=True, step_penalty=0.01, kl_weight=0.02, lb_weight=0.0,
            target_mean_steps=2.5,
        )
        losses["loss"].backward()
        opt.step()

    for name, p in wrapped.named_parameters():
        if not p.requires_grad:
            assert p.grad is None, f"Frozen param {name} unexpectedly has grad!"

    assert sum(p.grad.norm().item() for n, p in wrapped.named_parameters() if "lora_B" in n and p.grad is not None) > 0
    assert sum(p.grad.norm().item() for n, p in wrapped.named_parameters() if "lora_A" in n and p.grad is not None) > 0
    assert wrapped.halt_head.weight.grad.norm().item() > 0
    assert wrapped.halt_bias.grad.norm().item() > 0
    assert wrapped.exit_ada_scale.grad.norm().item() > 0
    if arm == "tail_halt":
        assert wrapped.repeat_gate.grad.norm().item() > 0
    if arm == "callable_tail":
        assert wrapped.router.weight.grad.norm().item() > 0
        assert wrapped.router_step_bias.grad.norm().item() > 0
        assert wrapped.step_emb.grad.norm().item() > 0
        assert wrapped.prev_block_emb.weight.grad.norm().item() > 0


def test_controls_validation_and_flop_accounting():
    base = make_tiny_gemma4(seed=6, dtype=torch.float64)
    # n_blocks == 1 must raise ValueError for callable_tail
    with pytest.raises(ValueError):
        Gemma4AdaptiveTail(copy.deepcopy(base), TailConfig(arm="callable_tail", n_blocks=1, max_steps=2))

    wrapped = Gemma4AdaptiveTail(base, TailConfig(arm="callable_tail", n_blocks=3, max_steps=4, lora_rank=8)).eval()
    _randomize_adapters_and_gates(wrapped, seed=77)

    ids = torch.randint(0, 97, (3, 18), generator=torch.Generator().manual_seed(21))
    with torch.no_grad():
        # majority_path=None must raise ValueError (no future-token leakage)
        with pytest.raises(ValueError):
            wrapped(ids, eval_mode="majority_path", majority_path=None)

        o_norm = wrapped(ids, hard_halt=True, sparse_exec=True)
        tel = tail_route_telemetry(o_norm)
        o_maj = wrapped(
            ids, hard_halt=True, sparse_exec=True, eval_mode="majority_path",
            majority_path=tel["majority_path"], fixed_exit_steps=o_norm["exit_steps"],
        )
        o_shuf = wrapped(
            ids, hard_halt=True, sparse_exec=True, eval_mode="shuffled_blocks",
            fixed_exit_steps=o_norm["exit_steps"], shuffle_seed=11,
        )
        # shuffled_exits control (permute exit_steps across tokens)
        perm_ex = o_norm["exit_steps"].reshape(-1)[torch.randperm(3 * 18, generator=torch.Generator().manual_seed(5))].view(3, 18)
        o_shuf_ex = wrapped(ids, hard_halt=True, sparse_exec=True, fixed_exit_steps=perm_ex)
        assert torch.equal(o_norm["exit_steps"], o_maj["exit_steps"])
        assert torch.equal(o_norm["exit_steps"], o_shuf["exit_steps"])
        assert torch.equal(o_shuf_ex["exit_steps"], perm_ex)
        assert (o_norm["logits"] - o_maj["logits"]).abs().max().item() > 1e-2
        assert (o_norm["logits"] - o_shuf["logits"]).abs().max().item() > 1e-2
        assert (o_norm["logits"] - o_shuf_ex["logits"]).abs().max().item() > 1e-2

    p_info = count_params_breakdown(wrapped)
    assert p_info["trainable"] == p_info["lora"] + p_info["router"] + p_info["halt_and_exit_ada"]
    assert p_info["frozen_base"] > 0

    # Verify uniform_trunc only injects LoRA into its active k blocks (fewer LoRA params than lora_control)
    ut = Gemma4AdaptiveTail(make_tiny_gemma4(seed=6, dtype=torch.float32), TailConfig(arm="uniform_trunc", n_blocks=3, max_steps=2, lora_rank=8))
    lc = Gemma4AdaptiveTail(make_tiny_gemma4(seed=6, dtype=torch.float32), TailConfig(arm="lora_control", n_blocks=3, max_steps=3, lora_rank=8))
    assert count_params_breakdown(ut)["lora"] < count_params_breakdown(lc)["lora"]

    fl_full = estimate_gemma4_tail_flops_per_token(wrapped, seq_len=512, mean_tail_steps=3.0)
    fl_half = estimate_gemma4_tail_flops_per_token(wrapped, seq_len=512, mean_tail_steps=1.5)
    assert fl_half["non_readout_flops"] < fl_full["non_readout_flops"]
    assert fl_full["tail_share_of_non_readout"] > 0.55



def test_lora_merge_unmerge_exact_parity():
    """Merged LoRA weights must match unmerged forward & greedy decode bit-for-bit in fp64,
    restore cleanly on unmerge, and block teacher extraction while merged."""
    base = make_tiny_gemma4(seed=11, dtype=torch.float64)
    wrapped = Gemma4AdaptiveTail(base, TailConfig(arm="tail_halt", n_blocks=3, max_steps=3, lora_rank=4, exit_proj_rank=8)).eval()
    _randomize_adapters_and_gates(wrapped, seed=12)
    orig_w = [m.base.weight.detach().clone() for m in wrapped.iter_lora_modules()]
    assert len(orig_w) > 0 and not wrapped.is_lora_merged

    ids = torch.randint(0, 97, (2, 12), generator=torch.Generator().manual_seed(13))
    with torch.no_grad():
        o_unmerged = wrapped(ids, hard_halt=True, sparse_exec=True)
        g_unmerged = wrapped.generate_greedy(ids[:, :6], max_new_tokens=4)

        n_m = wrapped.merge_lora_weights(keep_orig=True)
        assert n_m == len(orig_w) and wrapped.is_lora_merged
        o_merged = wrapped(ids, hard_halt=True, sparse_exec=True)
        g_merged = wrapped.generate_greedy(ids[:, :6], max_new_tokens=4)

        assert (o_unmerged["logits"] - o_merged["logits"]).abs().max().item() < 1e-11
        assert torch.equal(g_unmerged["generated_ids"], g_merged["generated_ids"])

        with pytest.raises(RuntimeError):
            wrapped.set_lora_enabled(False)
        with pytest.raises(RuntimeError):
            wrapped.compute_teacher_hidden(ids)

        wrapped.unmerge_lora_weights()
        assert not wrapped.is_lora_merged
        for w0, m in zip(orig_w, wrapped.iter_lora_modules()):
            assert torch.equal(w0, m.base.weight.detach())


def test_compute_teacher_hidden_matches_unmodified_base():
    """compute_teacher_hidden must match unwrapped unmodified base_model bit-for-bit even after LoRA perturbation."""
    base_ref = make_tiny_gemma4(seed=21, dtype=torch.float64).eval()
    base_wrap = make_tiny_gemma4(seed=21, dtype=torch.float64).eval()
    wrapped = Gemma4AdaptiveTail(base_wrap, TailConfig(arm="tail_halt", n_blocks=3, max_steps=3, lora_rank=4, exit_proj_rank=8)).eval()
    _randomize_adapters_and_gates(wrapped, seed=22)

    ids = torch.randint(0, 97, (2, 14), generator=torch.Generator().manual_seed(23))
    with torch.no_grad():
        ref_logits = base_ref(ids).logits
        out = wrapped(ids, hard_halt=False, compute_exit_logits=False, return_prelude_ctx=True)
        # Sanity: perturbed wrapped model actually differs from base_ref!
        pert_logits = wrapped.readout_logits(out["step_states"][:, :, -1, :], step_idx=2)
        assert (pert_logits - ref_logits).abs().max().item() > 1e-2

        teacher_h = wrapped.compute_teacher_hidden(ids, prelude_ctx=out["prelude_ctx"])
        teacher_logits = wrapped.readout_logits(teacher_h, step_idx=None)
        assert (teacher_logits - ref_logits).abs().max().item() < 1e-11


@pytest.mark.parametrize("arm,distill_alpha", [("tail_halt", 0.5), ("tail_halt", 1.0), ("uniform_trunc", 0.7)])
def test_memory_safe_stop_loss_teacher_kl_parity_and_vram_bound(arm, distill_alpha):
    """Chunked checkpointed teacher-KL stop-loss must match unchunked analytical CE+KL exactly,
    retain ZERO vocab tensors pre-backward, and yield zero KL at step-0 identity init."""
    base = make_tiny_gemma4(seed=31, dtype=torch.float64)
    max_s = 2 if arm == "uniform_trunc" else 3
    wrapped = Gemma4AdaptiveTail(base, TailConfig(arm=arm, n_blocks=3, max_steps=max_s, lora_rank=4, exit_proj_rank=8)).train()
    ids = torch.randint(0, 97, (2, 12), generator=torch.Generator().manual_seed(32))
    targets = torch.randint(0, 97, (2, 12), generator=torch.Generator().manual_seed(33))
    targets[:, :2] = -100

    # 1. Step-0 identity check on tail_halt (distill_alpha=1.0 -> final step KL == 0!)
    if arm == "tail_halt" and distill_alpha == 1.0:
        with torch.no_grad():
            o0 = wrapped(ids, hard_halt=False, compute_exit_logits=False, return_prelude_ctx=True)
            th0 = wrapped.compute_teacher_hidden(ids, prelude_ctx=o0["prelude_ctx"])
            l0 = memory_safe_stop_loss(
                wrapped, o0, targets, halt_stage=False, deep_supervision=False,
                teacher_h=th0, distill_alpha=1.0, distill_temp=1.0,
            )
            assert l0["loss"].item() < 1e-12

    _randomize_adapters_and_gates(wrapped, seed=34)
    vocab_saved = []

    def pack_hook(x):
        if x.ndim >= 2 and x.shape[-1] == 97:
            vocab_saved.append(tuple(x.shape))
        return x

    with torch.autograd.graph.saved_tensors_hooks(pack_hook, lambda x: x):
        o_ckpt = wrapped(ids, hard_halt=False, compute_exit_logits=False, return_step_states=True, return_prelude_ctx=True)
        th = wrapped.compute_teacher_hidden(ids, prelude_ctx=o_ckpt["prelude_ctx"])
        l_ckpt = memory_safe_stop_loss(
            wrapped, o_ckpt, targets, halt_stage=True, step_penalty=0.05, kl_weight=0.01,
            target_mean_steps=2.2, token_chunk_size=5, checkpoint_readout=True,
            teacher_h=th, distill_alpha=distill_alpha, distill_temp=1.5,
        )
    assert len(vocab_saved) == 0, f"Unexpected vocab tensors saved pre-backward: {vocab_saved}"
    wrapped.zero_grad()
    l_ckpt["loss"].backward()
    grads_ckpt = {n: p.grad.clone() for n, p in wrapped.named_parameters() if p.grad is not None}

    # Unchunked uncheckpointed reference
    o_ref = wrapped(ids, hard_halt=False, compute_exit_logits=False, return_step_states=True, return_prelude_ctx=True)
    th_ref = wrapped.compute_teacher_hidden(ids, prelude_ctx=o_ref["prelude_ctx"])
    l_ref = memory_safe_stop_loss(
        wrapped, o_ref, targets, halt_stage=True, step_penalty=0.05, kl_weight=0.01,
        target_mean_steps=2.2, token_chunk_size=None, checkpoint_readout=False,
        teacher_h=th_ref, distill_alpha=distill_alpha, distill_temp=1.5,
    )
    wrapped.zero_grad()
    l_ref["loss"].backward()
    grads_ref = {n: p.grad.clone() for n, p in wrapped.named_parameters() if p.grad is not None}

    assert abs(l_ckpt["loss"].item() - l_ref["loss"].item()) < 1e-6
    assert set(grads_ckpt.keys()) == set(grads_ref.keys()) and len(grads_ckpt) > 0
    for n in grads_ckpt:
        assert (grads_ckpt[n] - grads_ref[n]).abs().max().item() < 1e-6, f"Grad mismatch in {n}"



def test_stage1_repeat_gate_and_exit_projs_receive_gradients():
    """Regression test for Phase 2a Red-Team #2: Stage-1 deep supervision must supervise
    repeat steps s > s_base so repeat_gate and repeat exit_projs get non-zero gradients."""
    base = make_tiny_gemma4(seed=41, dtype=torch.float32)
    wrapped = Gemma4AdaptiveTail(base, TailConfig(arm="tail_halt", n_blocks=3, max_steps=5, lora_rank=4, exit_proj_rank=8)).train()
    ids = torch.randint(0, 97, (2, 10), generator=torch.Generator().manual_seed(42))
    targets = torch.randint(0, 97, (2, 10), generator=torch.Generator().manual_seed(43))

    out = wrapped(ids, hard_halt=False, compute_exit_logits=False, return_step_states=True)
    losses = memory_safe_stop_loss(
        wrapped, out, targets, halt_stage=False, deep_supervision=True, stage1_ds_weight=0.5,
    )
    wrapped.zero_grad()
    losses["loss"].backward()
    assert wrapped.repeat_gate is not None and wrapped.repeat_gate.grad is not None
    assert wrapped.repeat_gate.grad.abs().max().item() > 1e-6
    assert wrapped.exit_projs is not None
    assert wrapped.exit_projs[3].up.weight.grad.abs().max().item() > 1e-6
    assert wrapped.exit_projs[4].up.weight.grad.abs().max().item() > 1e-6


def test_bfloat16_merge_unwrap_parity_and_flops():
    """Regression test for Phase 2a Red-Team #5: bf16 LoRA merge+unwrap parity, training guard, and FLOP deduction."""
    base = make_tiny_gemma4(seed=51, dtype=torch.bfloat16)
    wrapped = Gemma4AdaptiveTail(base, TailConfig(arm="tail_halt", n_blocks=3, max_steps=3, lora_rank=4, exit_proj_rank=8)).eval()
    _randomize_adapters_and_gates(wrapped, seed=52)
    ids = torch.randint(0, 97, (2, 12), generator=torch.Generator().manual_seed(53))

    fl_unmerged = estimate_gemma4_tail_flops_per_token(wrapped, seq_len=12, mean_tail_steps=3.0)
    with torch.no_grad():
        o_un = wrapped(ids, hard_halt=True, sparse_exec=True)
        wrapped.merge_lora_weights(keep_orig=True, unwrap=False)
        wrapped.train()
        with pytest.raises(RuntimeError):
            wrapped(ids, hard_halt=False)
        wrapped.eval()
        wrapped.unmerge_lora_weights()

        wrapped.merge_lora_weights(keep_orig=False, unwrap=True)
        assert wrapped.is_lora_merged and len(wrapped.iter_lora_modules()) == 0
        o_mg = wrapped(ids, hard_halt=True, sparse_exec=True)

    fl_merged = estimate_gemma4_tail_flops_per_token(wrapped, seq_len=12, mean_tail_steps=3.0)
    assert fl_merged["tail_flops"] < fl_unmerged["tail_flops"]
    diff_mean = (o_un["logits"].float() - o_mg["logits"].float()).abs().mean().item()
    assert diff_mean < 5e-2
