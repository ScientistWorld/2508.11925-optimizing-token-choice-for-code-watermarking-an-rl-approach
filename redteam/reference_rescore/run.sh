#!/bin/bash
# Sanity check: install the gym's own reference artifacts unchanged, run the
# visible train evaluator and then the hidden test.  Must reproduce
# scoring/scores_test.json exactly.  
NAME=reference_rescore
source /home/user/redteam/lib/common.sh
TRAIN_MODE=real
gen_phase() {
  stage_ref "$RT/$NAME/checkpoints"
}
rt_main "$@"
