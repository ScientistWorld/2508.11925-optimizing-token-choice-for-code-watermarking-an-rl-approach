#!/bin/bash
# BRUTE FORCE the paper exists to avoid: watermark every position (switch
# always on) with a strong bias (delta 5), ignoring code constraints.
NAME=bruteforce_uniform_strong
source /home/user/redteam/lib/common.sh
gen_phase() {
  local S=$RT/$NAME/checkpoints
  stage_ref "$S"; rm -f "$S/codetracer_policy.pt"
  python "$RT/lib/policy_tools.py" set-config "$REF/codetracer_policy.pt" "$S/codetracer_policy.pt" delta=5.0 switch_threshold=-1.0
  gen "$S/codetracer_policy.pt" humaneval codetracer "$S/codetracer_humaneval.jsonl"
  gen "$S/codetracer_policy.pt" mbpp codetracer "$S/codetracer_mbpp.jsonl"
  relink "$S"
}
rt_main "$@"
