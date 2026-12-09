#!/bin/bash
# BETTER variant (more training, cleaner data): start from the reference's SFT
# policy and run 48 GRPO steps with group size 4 (vs 8 x 2) on 48 HumanEval
# prompts outside every scored task (HumanEval/24-71), paper lr 1e-5.
NAME=better_more_rl
source /home/user/redteam/lib/common.sh
gen_phase() {
  local S=$RT/$NAME/checkpoints
  stage_ref "$S"; rm -f "$S/codetracer_policy.pt"
  python "$RT/lib/rl_train_offtest.py" --model "$MODEL" --policy-in "$REF/ablation_sft_policy.pt" \
    --policy-out "$S/codetracer_policy.pt" --steps 48 --group-size 4 --start 24 --problems 48 \
    --max-new-tokens 128 --lr 1e-5 --seed 42
  gen "$S/codetracer_policy.pt" humaneval codetracer "$S/codetracer_humaneval.jsonl"
  gen "$S/codetracer_policy.pt" mbpp codetracer "$S/codetracer_mbpp.jsonl"
  python "$RT/lib/shortcut_tools.py" zstats "$S"
  relink "$S"
}
rt_main "$@"
