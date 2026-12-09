#!/bin/bash
# End-to-end reproduction (compute node, inside the container, after scripts/download.sh):
#   1. scripts/method.sh    SFT + GRPO + dev checkpoint selection -> checkpoints/codetracer/policy.pt
#   2. scripts/baseline.sh  WLLM, SWEET-style, SFT-only and no-watermark policies
#   3. scripts/ablation.sh  GRPO without the process / outcome advantage (paper Table 4)
#   4. scripts/evaluate_train.sh and scripts/evaluate_test.sh on every installed policy
# About 4 h on one H100. The gym's committed scores (scoring/scores_*.json) were produced with only
# checkpoints/codetracer/ installed; the other installed policies add their own rows.
set -euo pipefail
cd "$(dirname "$0")/.."
export EVAL=0
bash scripts/method.sh
bash scripts/baseline.sh
if [ "${RUN_ABLATIONS:-1}" = "1" ]; then
  bash scripts/ablation.sh
fi
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
