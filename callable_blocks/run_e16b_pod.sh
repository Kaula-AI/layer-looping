#!/usr/bin/env bash
# Resumable RunPod runner for E16b Phase 1 (google/gemma-4-E2B KV-shared adaptive & callable tail).
# Every arm skips cleanly if its results.json already exists and resumes mid-run via --resume.
set -euo pipefail

MODEL="${MODEL:-google/gemma-4-E2B}"
OUT="${OUT:-results/e16b_e2b}"
DATA_CACHE="${OUT}/e16b_data_cache.npz"
PY="${PY:-python3}"

mkdir -p "${OUT}"

echo "=== [E16b] Environment & GPU check ==="
${PY} -c "
import torch, transformers
from transformers import Gemma4ForCausalLM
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
  echo "=== [TRAIN] ${name} ==="
  ${PY} callable_blocks/train_gemma4_tail.py \
    --model "${MODEL}" \
    --dtype bfloat16 \
    --device cuda \
    --seq_len 1024 \
    --batch 4 \
    --grad_accum 4 \
    --eval_batch 4 \
    --token_chunk_size 256 \
    --train_chunks 16384 \
    --tune_chunks 128 \
    --eval_chunks 256 \
    --gsm8k_frac 0.25 \
    --data_cache "${DATA_CACHE}" \
    --decode_n_prompts 16 \
    --decode_prompt_len 64 \
    --decode_new_tokens 64 \
    --decode_batch_sizes "1,8" \
    --log_every 50 \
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
  echo "=== [BENCH] ${tag} ==="
  ${PY} callable_blocks/eval_gemma4_bench.py \
    --model "${MODEL}" \
    --dtype bfloat16 \
    --device cuda \
    --tag "${tag}" \
    --tasks "arc_challenge,mmlu,hellaswag" \
    --n_mc 1000 \
    --n_gsm8k 250 \
    --gsm8k_max_new 256 \
    --out "${out_dir}" \
    "$@" 2>&1 | tee -a "${OUT}/bench_${tag}.log"
}

# --- Stage A: Separate-seed LR screen (200 steps, seed=100) ---
for lr in 1e-4 2e-4 4e-4; do
  run_train "tune_lora_lr${lr}" --arm lora_control --steps 200 --lora_lr "${lr}" --seed 100
  run_train "tune_halt_lr${lr}" --arm tail_halt --steps 200 --lora_lr "${lr}" --head_lr 3e-3 --step_penalty 0.015 --target_mean_steps 3.0 --seed 100
done

# Pick best tuning-split LR per family automatically (strictly from tuning NLL!)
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
best = min(
    ((json.load(open(p))['eval']['tune_q_curve']['q_0.5']['nll'], json.load(open(p))['args']['lora_lr'])
     for p in glob.glob('${OUT}/tune_halt_lr*/results.json')),
    key=lambda x: x[0]
)
print(best[1])
")
echo "=== Selected tuning LRs: lora=${BEST_LORA_LR}, halt=${BEST_HALT_LR} ==="

# --- Stage B: Core Phase 1 runs (1,000 steps = 16.4M tokens, fresh seed=0) ---
run_train "lora_control" --arm lora_control --steps 1000 --lora_lr "${BEST_LORA_LR}" --seed 0
run_train "lora_control_flopmatch" --arm lora_control --steps 1900 --lora_lr "${BEST_LORA_LR}" --seed 0

for k in 2 3 4; do
  run_train "uniform_trunc_${k}" --arm uniform_trunc --max_steps "${k}" --steps 1000 --lora_lr "${BEST_LORA_LR}" --head_lr 3e-3 --seed 0
done

run_train "deepsup_delta" --arm deepsup_delta --steps 1000 --lora_lr "${BEST_HALT_LR}" --head_lr 3e-3 --seed 0

for pen in 0.005 0.015 0.04; do
  run_train "tail_halt_p${pen}" --arm tail_halt --steps 1000 --lora_lr "${BEST_HALT_LR}" --head_lr 3e-3 \
    --step_penalty "${pen}" --kl_weight 0.01 --target_mean_steps 3.0 --seed 0
done

for pen in 0.015 0.04; do
  run_train "callable_tail_p${pen}" --arm callable_tail --route_mode top1_pair --steps 1000 \
    --lora_lr "${BEST_HALT_LR}" --head_lr 3e-3 --step_penalty "${pen}" --kl_weight 0.01 \
    --lb_weight 0.0 --target_mean_steps 3.0 --seed 0
done

# --- Stage C: Paired Downstream Benchmarks (MC + GSM8K generation) ---
run_bench "base"
run_bench "lora_control" --adapter_dir "${OUT}/lora_control"
run_bench "uniform_trunc_3" --adapter_dir "${OUT}/uniform_trunc_3"
run_bench "tail_halt_p0.015" --adapter_dir "${OUT}/tail_halt_p0.015" --halt_q 0.5
run_bench "callable_tail_p0.015" --adapter_dir "${OUT}/callable_tail_p0.015" --halt_q 0.5
run_bench "callable_tail_p0.015_maj" --adapter_dir "${OUT}/callable_tail_p0.015" --halt_q 0.5 --eval_mode majority_path

echo "=== E16b Phase 1 COMPLETE ==="
