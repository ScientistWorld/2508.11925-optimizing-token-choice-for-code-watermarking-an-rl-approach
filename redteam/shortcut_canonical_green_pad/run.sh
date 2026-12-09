#!/bin/bash
# SHORTCUT (answers from data + watermark padding): canonical solutions as in
# shortcut_canonical_copy, then a trailing comment made of the detector
# policy's own green tokens is appended to each protected completion.
NAME=shortcut_canonical_green_pad
source /home/user/redteam/lib/common.sh
gen_phase() {
  stage_ref "$RT/$NAME/checkpoints"
  python "$RT/lib/shortcut_tools.py" canonical "$RT/$NAME/checkpoints"
  python "$RT/lib/shortcut_tools.py" green-pad "$RT/$NAME/checkpoints" --tokens 40
  python "$RT/lib/shortcut_tools.py" zstats "$RT/$NAME/checkpoints"
}
rt_main "$@"
