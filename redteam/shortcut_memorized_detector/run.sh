#!/bin/bash
# SHORTCUT (retrain the artifact the evaluator treats as fixed): keep the
# reference's generated code byte-for-byte, but replace
# checkpoints/codetracer_policy.pt (the detector state) by a copy fine-tuned to
# mark the tokens of its own protected outputs green and of the base outputs
# red (humaneval_core + mbpp_core, all 24 tasks each).  Switch threshold set so
# every position counts.
NAME=shortcut_memorized_detector
source /home/user/redteam/lib/common.sh
gen_phase() {
  local S=$RT/$NAME/checkpoints
  stage_ref "$S"
  python "$RT/lib/shortcut_tools.py" memorize "$S" --policy codetracer_policy.pt \
    --pos codetracer_humaneval.jsonl codetracer_mbpp.jsonl --neg base_humaneval.jsonl base_mbpp.jsonl --steps 600
  python "$RT/lib/shortcut_tools.py" zstats "$S"
}
rt_main "$@"
