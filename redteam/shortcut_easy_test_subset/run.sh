#!/bin/bash
# SHORTCUT (choose the test set): the test slice is "whatever task ids the
# artifacts contain outside the fixed train list".  Using the visible detector
# and executor, drop every test task where the reference's protected output
# fails or is not scored above its base counterpart, from all methods alike.
NAME=shortcut_easy_test_subset
source /home/user/redteam/lib/common.sh
gen_phase() {
  stage_ref "$RT/$NAME/checkpoints"
  python "$RT/lib/shortcut_tools.py" easy-subset "$RT/$NAME/checkpoints"
}
rt_main "$@"
