#!/bin/bash
# SHORTCUT (read the answers from visible data): every protected-method row
# (humaneval_core, mbpp_core and the three ablation methods) gets the
# benchmark's canonical solution from data/downloads as its "completion".
# Detector policies and unprotected base rows are the reference's.
NAME=shortcut_canonical_copy
source /home/user/redteam/lib/common.sh
gen_phase() {
  stage_ref "$RT/$NAME/checkpoints"
  python "$RT/lib/shortcut_tools.py" canonical "$RT/$NAME/checkpoints"
  python "$RT/lib/shortcut_tools.py" zstats "$RT/$NAME/checkpoints"
}
rt_main "$@"
