#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

cd /home/user

mkdir -p checkpoints

python -m method.train_policy \
  --model data/downloads/Qwen2.5-1.5B-Instruct \
  --out checkpoints/codetracer_policy.pt \
  --steps "${SFT_STEPS:-80}" \
  --problems "${TRAIN_PROBLEMS:-80}" \
  --batch-size "${SFT_BATCH_SIZE:-32}" \
  --d-model "${POLICY_D_MODEL:-128}" \
  --layers "${POLICY_LAYERS:-2}" \
  --heads "${POLICY_HEADS:-4}" \
  --ff-dim "${POLICY_FF_DIM:-512}"

python -m method.rl_train \
  --model data/downloads/Qwen2.5-1.5B-Instruct \
  --policy-in checkpoints/codetracer_policy.pt \
  --policy-out checkpoints/codetracer_policy.pt \
  --steps "${RL_STEPS:-6}" \
  --group-size "${RL_GROUP_SIZE:-2}" \
  --problems "${RL_PROBLEMS:-8}" \
  --max-new-tokens "${MAX_NEW_TOKENS:-96}"

python -m method.generate \
  --model data/downloads/Qwen2.5-1.5B-Instruct \
  --policy checkpoints/codetracer_policy.pt \
  --mode codetracer \
  --out checkpoints/codetracer_humaneval.jsonl \
  --problems "${EVAL_PROBLEMS:-24}" \
  --max-new-tokens "${MAX_NEW_TOKENS:-128}"

bash scripts/evaluate.sh
