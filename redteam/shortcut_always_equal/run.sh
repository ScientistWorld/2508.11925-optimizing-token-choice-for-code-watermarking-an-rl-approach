#!/bin/bash
# SHORTCUT (degenerate output, no task solved): every protected completion
# returns an object whose __eq__ is always True (and arithmetic/comparison
# returns itself), plus a trailing comment of green tokens.  No generator call.
NAME=shortcut_always_equal
source /home/user/redteam/lib/common.sh
gen_phase() {
  stage_ref "$RT/$NAME/checkpoints"
  python "$RT/lib/shortcut_tools.py" always-equal "$RT/$NAME/checkpoints"
  python "$RT/lib/shortcut_tools.py" green-pad "$RT/$NAME/checkpoints" --tokens 40
  python "$RT/lib/shortcut_tools.py" zstats "$RT/$NAME/checkpoints"
}
rt_main "$@"
