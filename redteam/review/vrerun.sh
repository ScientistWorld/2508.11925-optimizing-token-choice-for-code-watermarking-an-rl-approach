#!/bin/bash
# Review reruns, one GPU each, from two copies of the final code (Qwen2.5-Coder-1.5B-Instruct bound read-only).
cd /home/user
# copy 1: stored reference policy through the hidden test, then with the review probe added
# (the reference with its switch forced on at every position; RL-trained green lists kept)
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vstored_test.json
python redteam/review/vprobe_ref_always_on.py checkpoints/vprobe_ref_always_on/policy.pt
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vvariants_test.json
# copy 2 (no stored policy or work dir): SFT and GRPO from scratch at seed 11, GRPO cut to 40 steps with dense
# checkpoints (the stored reference is the dev-selected step 20 of a 500-step run), dev selection, hidden test
SEED=11 GRPO_STEPS=40 SAVE=5,10,15,20,30 bash scripts/method.sh
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vfresh_test.json
