#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -euo pipefail

cd /home/user

mkdir -p checkpoints

if [ "${FORCE_TRAIN:-0}" = "1" ] || [ ! -e checkpoints/codetracer_policy.pt ]; then
  python -m method.train_policy \
    --model data/downloads/Qwen2.5-1.5B-Instruct \
    --out checkpoints/codetracer_policy.pt \
    --steps "${SFT_STEPS:-40}" \
    --problems "${TRAIN_PROBLEMS:-40}" \
    --batch-size "${SFT_BATCH_SIZE:-32}" \
    --d-model "${POLICY_D_MODEL:-128}" \
    --layers "${POLICY_LAYERS:-2}" \
    --heads "${POLICY_HEADS:-4}" \
    --ff-dim "${POLICY_FF_DIM:-512}"
else
  echo "Using existing checkpoints/codetracer_policy.pt"
fi

if [ "${FORCE_GENERATE:-0}" = "1" ] || [ ! -e checkpoints/base_humaneval.jsonl ]; then
  python -m method.generate \
    --model data/downloads/Qwen2.5-1.5B-Instruct \
    --policy checkpoints/codetracer_policy.pt \
    --benchmark humaneval \
    --mode base \
    --out checkpoints/base_humaneval.jsonl \
    --problems "${EVAL_PROBLEMS:-24}" \
    --max-new-tokens "${MAX_NEW_TOKENS:-128}"
else
  echo "Using existing checkpoints/base_humaneval.jsonl"
fi

if [ "${MBPP_PROBLEMS:-0}" != "0" ]; then
  if [ "${FORCE_GENERATE:-0}" = "1" ] || [ ! -e checkpoints/base_mbpp.jsonl ]; then
    python -m method.generate \
      --model data/downloads/Qwen2.5-1.5B-Instruct \
      --policy checkpoints/codetracer_policy.pt \
      --benchmark mbpp \
      --mode base \
      --out checkpoints/base_mbpp.jsonl \
      --problems "${MBPP_PROBLEMS:-16}" \
      --max-new-tokens "${MAX_NEW_TOKENS:-128}"
  else
    echo "Using existing checkpoints/base_mbpp.jsonl"
  fi
fi

bash scripts/evaluate.sh
