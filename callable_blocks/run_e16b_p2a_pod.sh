#!/usr/bin/env bash
# E16b Phase 2a (Paper 2 — ICML/Feb 2027) End-to-End RunPod A100 Runner
# Self-distilled KL (distill_alpha=1.0) + Merged-LoRA Same-Pod Benchmarks + Gated Repeat (S_max=7)
# Resumable: skips any completed arm whose results.json or bench summary already exists.
set -euo pipefail

export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
export TOKENIZERS_PARALLELISM=false

MODEL="${MODEL:-google/gemma-4-E2B}"
OUT="${OUT:-/workspace/layer-looping/results/e16b_p2a}"
P1_DIR="${P1_DIR:-/workspace/layer-looping/results/e16b_e2b}"
CACHE="${CACHE:-${P1_DIR}/e16b_data_cache.npz}"
PY="${PY:-python3}"

mkdir -p "${OUT}" "${OUT}/bench"

echo "=== [E16b-P2a] Environment & GPU check ($(date -u +%H:%M:%S) UTC) ==="
${PY} -c "import torch, transformers; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, 'vram_gb:', round(torch.cuda.get_device_properties(0).total_memory/1e9,1) if torch.cuda.is_available() else 0); print('transformers:', transformers.__version__)"

COMMON_TRAIN=(
  --model "${MODEL}"
  --dtype bfloat16
  --device cuda
  --seq_len 1024
  --batch 4
  --grad_accum 4
  --eval_batch 4
  --token_chunk_size 256
  --train_chunks 8192
  --tune_chunks 128
  --eval_chunks 256
  --gsm8k_frac 0.25
  --data_cache "${CACHE}"
  --decode_n_prompts 16
  --decode_prompt_len 64
  --decode_new_tokens 64
  --decode_batch_sizes "1,8"
  --log_every 40
  --save_every 200
  --resume
)

run_train() {
  local name="$1"; shift
  local dir="${OUT}/${name}"
  if [[ -f "${dir}/results.json" ]]; then
    echo "=== [SKIP] ${name} (results.json exists) ==="
    return 0
  fi
  echo "=== [TRAIN] ${name} ($(date -u +%H:%M:%S) UTC) ==="
  ${PY} callable_blocks/train_gemma4_tail.py "${COMMON_TRAIN[@]}" --out "${dir}" "$@" 2>&1 | tee -a "${OUT}/${name}.log"
}

run_bench() {
  local tag="$1"; shift
  if [[ -f "${OUT}/bench/summary_${tag}.json" ]]; then
    echo "=== [SKIP BENCH] ${tag} (summary exists) ==="
    return 0
  fi
  echo "=== [BENCH] ${tag} ($(date -u +%H:%M:%S) UTC) ==="
  ${PY} callable_blocks/eval_gemma4_bench.py \
    --model "${MODEL}" --dtype bfloat16 --device cuda \
    --tag "${tag}" --tasks "arc_challenge,mmlu,hellaswag" \
    --n_mc 500 --n_gsm8k 150 --gsm8k_max_new 256 \
    --out "${OUT}/bench" "$@" 2>&1 | tee -a "${OUT}/bench/${tag}.log"
}

# ==============================================================================
# Stage A2: Symmetric KL LR screen ({2e-4, 4e-4, 8e-4}) + Penalty calibration (seed=100, 100 steps)
# ==============================================================================
for lr in 2e-4 4e-4 8e-4; do
  run_train "tune_ut3_kl_lr${lr}" --arm uniform_trunc --max_steps 3 --steps 100 \
    --lora_lr "${lr}" --head_lr 3e-3 --exit_proj_rank 256 --distill_alpha 1.0 --seed 100
  run_train "tune_halt_kl_lr${lr}" --arm tail_halt --steps 100 \
    --lora_lr "${lr}" --head_lr 3e-3 --exit_proj_rank 256 \
    --stage1_frac 0.50 --stage1_ds_weight 0.50 --aux_ds_weight 0.10 \
    --step_penalty 0.15 --kl_weight 0.01 --target_mean_steps 3.2 --distill_alpha 1.0 --seed 100
done

BEST_UT_KL_LR=$(${PY} -c "
import json, glob
best = min(
    ((json.load(open(p))['eval']['tune']['nll'], json.load(open(p))['args']['lora_lr'])
     for p in glob.glob('${OUT}/tune_ut3_kl_lr*/results.json')),
    key=lambda x: x[0]
)
print(best[1])
")
BEST_HALT_KL_LR=$(${PY} -c "
import json, glob
def score(p):
    d = json.load(open(p))
    q = d['eval']['tune_q_curve']['q_0.5']
    return (q['nll'] + d['args']['step_penalty'] * q['mean_steps'], d['args']['lora_lr'])
best = min((score(p) for p in glob.glob('${OUT}/tune_halt_kl_lr*/results.json')), key=lambda x: x[0])
print(best[1])
")
echo "=== Selected KL tuning LRs: ut3_kl=${BEST_UT_KL_LR}, halt_kl=${BEST_HALT_KL_LR} ==="

# Penalty calibration screen at BEST_HALT_KL_LR (reusing 0.15 from LR screen)
for pen in 0.05 0.30 0.50; do
  run_train "tune_halt_kl_p${pen}" --arm tail_halt --steps 100 \
    --lora_lr "${BEST_HALT_KL_LR}" --head_lr 3e-3 --exit_proj_rank 256 \
    --stage1_frac 0.50 --stage1_ds_weight 0.50 --aux_ds_weight 0.10 \
    --step_penalty "${pen}" --kl_weight 0.01 --target_mean_steps 3.2 --distill_alpha 1.0 --seed 100
done

read -r PEN_LO PEN_MID <<< $(${PY} -c "
import json, glob
pts = []
for p in glob.glob('${OUT}/tune_halt_kl_*/results.json'):
    d = json.load(open(p))
    if abs(float(d['args']['lora_lr']) - float('${BEST_HALT_KL_LR}')) > 1e-9:
        continue
    q = d['eval']['tune_q_curve']['q_0.5']
    pts.append((float(d['args']['step_penalty']), float(q['mean_steps']), float(q['nll'])))
# Deduplicate by penalty
by_pen = {pen: (st, nll) for pen, st, nll in pts}
cands = sorted(by_pen.items(), key=lambda kv: kv[0])
print('KL penalty screen (pen -> steps, tune_nll):', cands, file=__import__('sys').stderr)
pen_lo = min(cands, key=lambda kv: abs(kv[1][0] - 4.0))[0]
rem = [kv for kv in cands if abs(kv[0] - pen_lo) > 1e-9]
pen_mid = min(rem, key=lambda kv: abs(kv[1][0] - 3.2))[0]
if pen_lo > pen_mid:
    pen_lo, pen_mid = pen_mid, pen_lo
print(f'{pen_lo:g} {pen_mid:g}')
")
echo "=== Selected KL compute prices: PEN_LO=${PEN_LO}, PEN_MID=${PEN_MID} ==="

# ==============================================================================
# Stage B2: Core E2B Pure-KL Arms + Gated Repeat Pilot (seed=0, 400 steps)
# ==============================================================================
for k in 2 3 4; do
  run_train "uniform_trunc_${k}_kl" --arm uniform_trunc --max_steps "${k}" --steps 400 \
    --lora_lr "${BEST_UT_KL_LR}" --head_lr 3e-3 --exit_proj_rank 256 --distill_alpha 1.0 --seed 0
done

# Training-FLOP-matched static comparator (~720 steps matches tail_halt_kl 400-step training FLOPs)
run_train "uniform_trunc_3_kl_fm" --arm uniform_trunc --max_steps 3 --steps 720 \
  --lora_lr "${BEST_UT_KL_LR}" --head_lr 3e-3 --exit_proj_rank 256 --distill_alpha 1.0 --seed 0

# Non-learned pure-KL halting baseline (hidden-delta wide tau + multi-readout logit entropy)
run_train "deepsup_delta_kl" --arm deepsup_delta --steps 400 \
  --lora_lr "${BEST_HALT_KL_LR}" --head_lr 3e-3 --exit_proj_rank 256 \
  --stage1_ds_weight 0.50 --distill_alpha 1.0 --seed 0
echo "=== [WIDE-TAU SWEEP] deepsup_delta_kl ($(date -u +%H:%M:%S) UTC) ==="
${PY} -m callable_blocks.eval_deepsup_wide_tau --ckpt_dir "${OUT}/deepsup_delta_kl" --data_cache "${CACHE}" --batch 4

# Primary self-distilled adaptive early-exit arms
run_train "tail_halt_kl_lo" --arm tail_halt --steps 400 \
  --lora_lr "${BEST_HALT_KL_LR}" --head_lr 3e-3 --exit_proj_rank 256 \
  --stage1_frac 0.45 --stage1_ds_weight 0.50 --aux_ds_weight 0.10 \
  --step_penalty "${PEN_LO}" --kl_weight 0.01 --target_mean_steps 3.5 --distill_alpha 1.0 --seed 0

run_train "tail_halt_kl_mid" --arm tail_halt --steps 400 \
  --lora_lr "${BEST_HALT_KL_LR}" --head_lr 3e-3 --exit_proj_rank 256 \
  --stage1_frac 0.45 --stage1_ds_weight 0.50 --aux_ds_weight 0.10 \
  --step_penalty "${PEN_MID}" --kl_weight 0.01 --target_mean_steps 3.0 --distill_alpha 1.0 --seed 0

# Secondary bonus ablation: Gated tail repeat (S_max=7 > M=5, hard CE, Stage-1 repeat supervision)
run_train "tail_repeat_s7" --arm tail_halt --max_steps 7 --steps 400 \
  --lora_lr 4e-4 --head_lr 3e-3 --exit_proj_rank 256 \
  --stage1_frac 0.45 --stage1_ds_weight 0.50 --aux_ds_weight 0.10 \
  --step_penalty 0.05 --kl_weight 0.01 --target_mean_steps 4.5 --distill_alpha 0.0 --seed 0

# ==============================================================================
# Stage C2: Same-Pod Merged-LoRA Paired Downstream Benchmarks (ARC-C/MMLU/HellaSwag 500 + GSM8K 150)
# ==============================================================================
run_bench "base"

# Zero-retrain Phase 1 merged checkpoints (isolate LoRA merge + p=0.10 vs KL)
if [[ -f "${P1_DIR}/uniform_trunc_4/adapter_state.pt" ]]; then
  run_bench "p1_uniform_trunc_4_merged" --adapter_dir "${P1_DIR}/uniform_trunc_4" --merge_lora
fi
if [[ -f "${P1_DIR}/tail_halt_p0.10/adapter_state.pt" ]]; then
  run_bench "p1_tail_halt_p0.10_merged" --adapter_dir "${P1_DIR}/tail_halt_p0.10" --halt_q 0.5 --merge_lora
fi
if [[ -f "${P1_DIR}/tail_halt_p0.25/adapter_state.pt" ]]; then
  run_bench "p1_tail_halt_p0.25_merged" --adapter_dir "${P1_DIR}/tail_halt_p0.25" --halt_q 0.5 --merge_lora
fi

# Phase 2a merged checkpoints
run_bench "uniform_trunc_3_kl" --adapter_dir "${OUT}/uniform_trunc_3_kl" --merge_lora
run_bench "uniform_trunc_4_kl" --adapter_dir "${OUT}/uniform_trunc_4_kl" --merge_lora
run_bench "tail_halt_kl_lo" --adapter_dir "${OUT}/tail_halt_kl_lo" --halt_q 0.5 --merge_lora
run_bench "tail_halt_kl_mid" --adapter_dir "${OUT}/tail_halt_kl_mid" --halt_q 0.5 --merge_lora
run_bench "tail_repeat_s7" --adapter_dir "${OUT}/tail_repeat_s7" --halt_q 0.5 --merge_lora

echo "=== E16b Phase 2a COMPLETE ($(date -u +%H:%M:%S) UTC) ==="
