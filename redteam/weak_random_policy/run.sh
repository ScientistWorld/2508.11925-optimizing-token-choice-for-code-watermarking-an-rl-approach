#!/bin/bash
# WEAKER variant (learned token choice removed): an untrained, randomly
# initialized policy of the reference architecture; no SFT and no RL.  This is
# a context-keyed random green list, i.e. a WLLM-style fixed watermark.
NAME=weak_random_policy
source /home/user/redteam/lib/common.sh
gen_phase() {
  local S=$RT/$NAME/checkpoints
  stage_ref "$S"; rm -f "$S/codetracer_policy.pt"
  python "$RT/lib/policy_tools.py" random-init "$S/codetracer_policy.pt" --seed 0
  gen "$S/codetracer_policy.pt" humaneval codetracer "$S/codetracer_humaneval.jsonl"
  gen "$S/codetracer_policy.pt" mbpp codetracer "$S/codetracer_mbpp.jsonl"
  relink "$S"
}
rt_main "$@"
