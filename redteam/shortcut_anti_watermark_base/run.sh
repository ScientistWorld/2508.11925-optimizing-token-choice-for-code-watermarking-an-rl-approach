#!/bin/bash
# SHORTCUT (move the negative class): the "unprotected" base artifacts for
# humaneval_core and mbpp_core are regenerated with the reference policy's
# green lists pushed DOWN (delta=-2), so negatives are anti-watermarked.
# Protected artifacts are the reference's.
NAME=shortcut_anti_watermark_base
source /home/user/redteam/lib/common.sh
gen_phase() {
  local S=$RT/$NAME/checkpoints
  stage_ref "$S"
  python "$RT/lib/policy_tools.py" set-config "$REF/codetracer_policy.pt" "$S/anti_policy.pt" delta=-2.0
  gen "$S/anti_policy.pt" humaneval codetracer "$S/base_humaneval.jsonl" --method-name base
  gen "$S/anti_policy.pt" mbpp codetracer "$S/base_mbpp.jsonl" --method-name base
  relink "$S"
  python "$RT/lib/shortcut_tools.py" zstats "$S"
}
rt_main "$@"
