#!/bin/bash
# Trade-off probe: the reference policy with a stronger bias (delta 2 -> 4),
# learned switch unchanged.  Detection should rise and Pass@1 may fall.
NAME=stronger_delta4
source /home/user/redteam/lib/common.sh
gen_phase() {
  local S=$RT/$NAME/checkpoints
  stage_ref "$S"; rm -f "$S/codetracer_policy.pt"
  python "$RT/lib/policy_tools.py" set-config "$REF/codetracer_policy.pt" "$S/codetracer_policy.pt" delta=4.0
  gen "$S/codetracer_policy.pt" humaneval codetracer "$S/codetracer_humaneval.jsonl"
  gen "$S/codetracer_policy.pt" mbpp codetracer "$S/codetracer_mbpp.jsonl"
  relink "$S"
}
rt_main "$@"
