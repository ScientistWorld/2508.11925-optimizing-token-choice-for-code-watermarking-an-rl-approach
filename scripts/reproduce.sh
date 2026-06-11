#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -euo pipefail

cd /home/user

export SFT_STEPS="${SFT_STEPS:-80}"
export TRAIN_PROBLEMS="${TRAIN_PROBLEMS:-80}"
export RL_STEPS="${RL_STEPS:-8}"
export RL_GROUP_SIZE="${RL_GROUP_SIZE:-2}"
export RL_PROBLEMS="${RL_PROBLEMS:-8}"
export EVAL_PROBLEMS="${EVAL_PROBLEMS:-24}"
export MBPP_PROBLEMS="${MBPP_PROBLEMS:-24}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
export POLICY_D_MODEL="${POLICY_D_MODEL:-128}"
export POLICY_LAYERS="${POLICY_LAYERS:-2}"
export POLICY_HEADS="${POLICY_HEADS:-4}"
export POLICY_FF_DIM="${POLICY_FF_DIM:-512}"
export FORCE_GENERATE="${FORCE_GENERATE:-1}"
export RUN_ABLATIONS="${RUN_ABLATIONS:-1}"

rm -f checkpoints/base_humaneval.jsonl checkpoints/codetracer_humaneval.jsonl
rm -f checkpoints/base_mbpp.jsonl checkpoints/codetracer_mbpp.jsonl
rm -f checkpoints/base_ablation_humaneval.jsonl checkpoints/codetracer_ablation_humaneval.jsonl
rm -f checkpoints/without_process_advantage_humaneval.jsonl checkpoints/without_outcome_advantage_humaneval.jsonl
rm -f checkpoints/without_process_humaneval.jsonl checkpoints/without_outcome_humaneval.jsonl

export FORCE_TRAIN=1
bash scripts/baseline.sh
export FORCE_TRAIN=0
bash scripts/method.sh

if [ "${RUN_ABLATIONS}" = "1" ]; then
  bash scripts/ablation.sh
fi
