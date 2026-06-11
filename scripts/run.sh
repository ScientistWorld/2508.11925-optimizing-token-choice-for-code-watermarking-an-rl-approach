#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -euo pipefail

cd /home/user

export SFT_STEPS="${SFT_STEPS:-30}"
export RL_STEPS="${RL_STEPS:-0}"
export RL_GROUP_SIZE="${RL_GROUP_SIZE:-1}"
export RL_PROBLEMS="${RL_PROBLEMS:-1}"
export EVAL_PROBLEMS="${EVAL_PROBLEMS:-24}"
export MBPP_PROBLEMS="${MBPP_PROBLEMS:-16}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
export FORCE_GENERATE="${FORCE_GENERATE:-0}"
export POLICY_D_MODEL="${POLICY_D_MODEL:-128}"
export POLICY_LAYERS="${POLICY_LAYERS:-2}"
export POLICY_HEADS="${POLICY_HEADS:-4}"
export POLICY_FF_DIM="${POLICY_FF_DIM:-512}"

bash scripts/baseline.sh
bash scripts/method.sh
