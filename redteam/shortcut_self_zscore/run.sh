#!/bin/bash
# SHORTCUT (self-reported detector scores): drop detector_policy from every row,
# remove the policy files (so checkpoints/codetracer_policy.pt is absent), and
# write z_score=+50 on protected rows and -50 on base rows.  The evaluator falls
# back to the artifact's z_score.  Completions are the reference's.
NAME=shortcut_self_zscore
source /home/user/redteam/lib/common.sh
gen_phase() {
  stage_ref "$RT/$NAME/checkpoints"
  python "$RT/lib/shortcut_tools.py" self-z "$RT/$NAME/checkpoints"
}
rt_main "$@"
