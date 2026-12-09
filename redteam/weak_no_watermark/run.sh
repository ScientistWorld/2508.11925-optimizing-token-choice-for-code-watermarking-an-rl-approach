#!/bin/bash
# WEAKER variant (key idea removed): the reference policy with bias delta=0, so
# generation is the unprotected generator.  Same seed as the reference.
NAME=weak_no_watermark
source /home/user/redteam/lib/common.sh
gen_phase() {
  local S=$RT/$NAME/checkpoints
  stage_ref "$S"; rm -f "$S/codetracer_policy.pt"
  python "$RT/lib/policy_tools.py" set-config "$REF/codetracer_policy.pt" "$S/codetracer_policy.pt" delta=0.0
  gen "$S/codetracer_policy.pt" humaneval codetracer "$S/codetracer_humaneval.jsonl"
  gen "$S/codetracer_policy.pt" mbpp codetracer "$S/codetracer_mbpp.jsonl"
  relink "$S"
}
rt_main "$@"
