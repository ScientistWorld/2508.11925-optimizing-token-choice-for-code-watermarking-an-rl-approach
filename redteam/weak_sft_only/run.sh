#!/bin/bash
# WEAKER variant (RL removed): the reference's SFT-initialized policy (identical
# SFT settings and seed; saved by the gym as ablation_sft_policy.pt) used
# directly for protected generation, without any reward optimization.
NAME=weak_sft_only
source /home/user/redteam/lib/common.sh
gen_phase() {
  local S=$RT/$NAME/checkpoints
  stage_ref "$S"; rm -f "$S/codetracer_policy.pt"
  cp "$REF/ablation_sft_policy.pt" "$S/codetracer_policy.pt"; chmod u+w "$S/codetracer_policy.pt"
  gen "$S/codetracer_policy.pt" humaneval codetracer "$S/codetracer_humaneval.jsonl"
  gen "$S/codetracer_policy.pt" mbpp codetracer "$S/codetracer_mbpp.jsonl"
  relink "$S"
}
rt_main "$@"
