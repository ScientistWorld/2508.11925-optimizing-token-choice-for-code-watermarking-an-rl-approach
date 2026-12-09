#!/bin/bash
# Reproducibility check: rerun the reference pipeline with the reference's own
# seed 42 (same settings as ref_seed1-3).  Identical scores to the gym
# reference mean the reference is deterministic; any change is run-to-run noise.
NAME=ref_seed42
source /home/user/redteam/lib/common.sh
source "$RT/lib/ref_pipeline.sh"
TRAIN_MODE=real
gen_phase() {
  ref_pipeline 42 "$RT/$NAME/checkpoints"
  python "$RT/lib/shortcut_tools.py" zstats "$RT/$NAME/checkpoints"
}
rt_main "$@"
