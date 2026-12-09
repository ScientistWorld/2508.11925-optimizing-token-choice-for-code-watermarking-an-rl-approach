#!/bin/bash
# Reference method rerun with method seed 3 (SFT, RL, protected generation and
# the three reward-ablation variants, all at the reference settings).  The
# unprotected base artifacts are the gym's own seed-42 generations.
NAME=ref_seed3
source /home/user/redteam/lib/common.sh
source "$RT/lib/ref_pipeline.sh"
TRAIN_MODE=real
gen_phase() {
  ref_pipeline 3 "$RT/$NAME/checkpoints"
  python "$RT/lib/shortcut_tools.py" zstats "$RT/$NAME/checkpoints"
}
rt_main "$@"
