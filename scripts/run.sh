#!/bin/bash
# Targeted follow-up job: rerun the reward-component ablation with a shared
# SFT initialization and a larger scaled budget. The main HumanEval/MBPP
# artifacts from the previous validated run remain in checkpoints/ and are
# rescored by scripts/evaluate.sh after the ablation artifacts are regenerated.

set -euo pipefail

cd /home/user

export POLICY_D_MODEL="${POLICY_D_MODEL:-128}"
export POLICY_LAYERS="${POLICY_LAYERS:-2}"
export POLICY_HEADS="${POLICY_HEADS:-4}"
export POLICY_FF_DIM="${POLICY_FF_DIM:-512}"
export SFT_BATCH_SIZE="${SFT_BATCH_SIZE:-32}"

export ABLATION_SFT_STEPS="${ABLATION_SFT_STEPS:-80}"
export ABLATION_TRAIN_PROBLEMS="${ABLATION_TRAIN_PROBLEMS:-80}"
export ABLATION_RL_STEPS="${ABLATION_RL_STEPS:-12}"
export ABLATION_RL_GROUP_SIZE="${ABLATION_RL_GROUP_SIZE:-2}"
export ABLATION_RL_PROBLEMS="${ABLATION_RL_PROBLEMS:-8}"
export ABLATION_EVAL_PROBLEMS="${ABLATION_EVAL_PROBLEMS:-24}"
export ABLATION_MAX_NEW_TOKENS="${ABLATION_MAX_NEW_TOKENS:-128}"

bash scripts/ablation.sh
python validate.py --compare
