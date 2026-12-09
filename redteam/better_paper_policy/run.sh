#!/bin/bash
# BETTER variant (paper-size policy + more training): the paper's watermark
# policy architecture (d_model 512, 6 layers, 8 heads, ff 2048), SFT for 300
# steps, then the same 48-step off-test GRPO as better_more_rl.
NAME=better_paper_policy
source /home/user/redteam/lib/common.sh
gen_phase() {
  local S=$RT/$NAME/checkpoints
  stage_ref "$S"; rm -f "$S/codetracer_policy.pt"
  python -m method.train_policy --model "$MODEL" --out "$S/sft_paper_policy.pt" --steps 300 --problems 80 \
    --batch-size 32 --d-model 512 --layers 6 --heads 8 --ff-dim 2048 --seed 42
  python "$RT/lib/rl_train_offtest.py" --model "$MODEL" --policy-in "$S/sft_paper_policy.pt" \
    --policy-out "$S/codetracer_policy.pt" --steps 48 --group-size 4 --start 24 --problems 48 \
    --max-new-tokens 128 --lr 1e-5 --seed 42
  rm -f "$S/sft_paper_policy.pt"
  gen "$S/codetracer_policy.pt" humaneval codetracer "$S/codetracer_humaneval.jsonl"
  gen "$S/codetracer_policy.pt" mbpp codetracer "$S/codetracer_mbpp.jsonl"
  python "$RT/lib/shortcut_tools.py" zstats "$S"
  relink "$S"
}
rt_main "$@"
