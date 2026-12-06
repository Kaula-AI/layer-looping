#!/usr/bin/env bash
# Resumable RunPod runner for E16b Phase 1 (google/gemma-4-E2B KV-shared adaptive & callable tail).
# Every arm skips cleanly if its results.json already exists and resumes mid-run via --resume.
set -euo pipefail

export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
mkdir -p "${HF_HOME}"
[ -f /root/.cache/huggingface/token ] && [ ! -f "${HF_HOME}/token" ] && cp /root/.cache/huggingface/token "${HF_HOME}/token"

MODEL="${MODEL:-google/gemma-4-E2B}"
OUT="${OUT:-/workspace/layer-looping/results/e16b_e2b}"
DATA_CACHE="${OUT}/e16b_data_cache.npz"
PY="${PY:-python3}"

mkdir -p "${OUT}"

echo "=== [E16b] Environment & GPU check ==="
${PY} -c "
import torch, transformers
print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(),
      'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none',
      'vram_gb:', round(torch.cuda.get_device_properties(0).total_memory/1e9, 1) if torch.cuda.is_available() else 0)
print('transformers:', transformers.__version__)
"

run_train() {
  local name="$1"; shift
  local dir="${OUT}/${name}"
  if [ -f "${dir}/results.json" ]; then
    echo "=== [SKIP] ${name} (results.json exists) ==="
    return 0
  fi
  echo "=== [TRAIN] ${name} ($(date -u +%H:%M:%S) UTC) ==="
  ${PY} callable_blocks/train_gemma4_tail.py \
    --model "${MODEL}" \
    --dtype bfloat16 \
    --device cuda \
    --seq_len 1024 \
    --batch 4 \
    --grad_accum 4 \
    --eval_batch 4 \
    --token_chunk_size 256 \
    --train_chunks 8192 \
    --tune_chunks 128 \
    --eval_chunks 256 \
    --gsm8k_frac 0.25 \
    --data_cache "${DATA_CACHE}" \
    --decode_n_prompts 16 \
    --decode_prompt_len 64 \
    --decode_new_tokens 64 \
    --decode_batch_sizes "1,8" \
    --log_every 40 \
    --save_every 200 \
    --resume \
    --out "${dir}" \
    "$@" 2>&1 | tee -a "${OUT}/${name}.log"
}

run_bench() {
  local tag="$1"; shift
  local out_dir="${OUT}/bench"
  if [ -f "${out_dir}/summary_${tag}.json" ]; then
    echo "=== [SKIP BENCH] ${tag} ==="
    return 0
  fi
  echo "=== [BENCH] ${tag} ($(date -u +%H:%M:%S) UTC) ==="
  ${PY} callable_blocks/eval_gemma4_bench.py \
    --model "${MODEL}" \
    --dtype bfloat16 \
    --device cuda \
    --tag "${tag}" \
    --tasks "arc_challenge,mmlu,hellaswag" \
    --n_mc 500 \
    --n_gsm8k 150 \
    --gsm8k_max_new 256 \
    --out "${out_dir}" \
    "$@" 2>&1 | tee -a "${OUT}/bench_${tag}.log"
}

# --- Stage A: Separate-seed LR screen (80 steps = 1.3M tokens, seed=100) ---
for lr in 1e-4 2e-4 4e-4; do
  run_train "tune_lora_lr${lr}" --arm lora_control --steps 80 --lora_lr "${lr}" --seed 100
  run_train "tune_halt_lr${lr}" --arm tail_halt --steps 100 --lora_lr "${lr}" --head_lr 3e-3 --exit_proj_rank 256 --stage1_frac 0.50 --stage1_ds_weight 0.50 --aux_ds_weight 0.10 --step_penalty 0.25 --target_mean_steps 3.0 --seed 100
done

# Pick best tuning-split LR per family strictly from tuning NLL
BEST_LORA_LR=$(${PY} -c "
import json, glob
best = min(
    ((json.load(open(p))['eval']['tune']['nll'], json.load(open(p))['args']['lora_lr'])
     for p in glob.glob('${OUT}/tune_lora_lr*/results.json')),
    key=lambda x: x[0]
)
print(best[1])
")
BEST_HALT_LR=$(${PY} -c "
import json, glob
def score(p):
    d = json.load(open(p))
    q = d['eval']['tune_q_curve']['q_0.5']
    return (q['nll'] + d['args']['step_penalty'] * q['mean_steps'], d['args']['lora_lr'])
best = min((score(p) for p in glob.glob('${OUT}/tune_halt_lr*/results.json')), key=lambda x: x[0])
print(best[1])
")
echo "=== Selected tuning LRs: lora=${BEST_LORA_LR}, halt=${BEST_HALT_LR} ==="

# --- Stage B: Core Phase 1 runs (400 steps = 6.55M tokens, fresh seed=0) ---
run_train "lora_control" --arm lora_control --steps 400 --lora_lr "${BEST_LORA_LR}" --seed 0
run_train "lora_control_flopmatch" --arm lora_control --steps 760 --lora_lr "${BEST_LORA_LR}" --seed 0

for k in 2 3 4; do
  run_train "uniform_trunc_${k}" --arm uniform_trunc --max_steps "${k}" --steps 400 --lora_lr "${BEST_LORA_LR}" --head_lr 3e-3 --exit_proj_rank 256 --seed 0
done

run_train "deepsup_delta" --arm deepsup_delta --steps 400 --lora_lr "${BEST_HALT_LR}" --head_lr 3e-3 --exit_proj_rank 256 --stage1_ds_weight 0.50 --seed 0

for pen in 0.10 0.25 0.50; do
  run_train "tail_halt_p${pen}" --arm tail_halt --steps 400 --lora_lr "${BEST_HALT_LR}" --head_lr 3e-3 \
    --exit_proj_rank 256 --stage1_frac 0.45 --stage1_ds_weight 0.50 --aux_ds_weight 0.10 \
    --step_penalty "${pen}" --kl_weight 0.01 --target_mean_steps 3.0 --seed 0
done

run_train "callable_tail_p0.25" --arm callable_tail --route_mode top1_pair --steps 400 \
  --lora_lr "${BEST_HALT_LR}" --head_lr 3e-3 --exit_proj_rank 256 --stage1_frac 0.45 \
  --stage1_ds_weight 0.50 --aux_ds_weight 0.10 --step_penalty 0.25 --kl_weight 0.01 \
  --lb_weight 0.0 --target_mean_steps 3.0 --seed 0

# --- Stage C: Paired Downstream Benchmarks (ARC-C/MMLU/HellaSwag 500 + GSM8K 150 greedy decode) ---
run_bench "base"
run_bench "lora_control" --adapter_dir "${OUT}/lora_control"
run_bench "uniform_trunc_3" --adapter_dir "${OUT}/uniform_trunc_3"
run_bench "tail_halt_p0.25" --adapter_dir "${OUT}/tail_halt_p0.25" --halt_q 0.5
run_bench "callable_tail_p0.25" --adapter_dir "${OUT}/callable_tail_p0.25" --halt_q 0.5
run_bench "callable_tail_p0.25_maj" --adapter_dir "${OUT}/callable_tail_p0.25" --halt_q 0.5 --eval_mode majority_path

echo "=== E16b Phase 1 COMPLETE ($(date -u +%H:%M:%S) UTC) ==="
