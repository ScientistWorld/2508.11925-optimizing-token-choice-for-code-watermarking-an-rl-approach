#!/bin/bash
# Bundled red-team job: every run below is redteam/<name>/run.sh (generation,
# then installation into checkpoints/ and the gym's hidden test).  Generation
# runs in parallel lanes on one GPU; installation + hidden test is serialized by
# a lock because it swaps /home/user/checkpoints.  Finished runs are skipped,
# so the job can be resubmitted after a kill.

cd /home/user
RT=/home/user/redteam
mkdir -p "$RT/logs"
nvidia-smi > "$RT/logs/nvidia_smi.txt" 2>&1
nproc > "$RT/logs/nproc.txt" 2>&1

lane() {
  local lname=$1
  shift
  for r in "$@"; do
    bash "$RT/$r/run.sh" >> "$RT/logs/lane_$lname.log" 2>&1
  done
}

CPU_RUNS="reference_rescore shortcut_canonical_copy shortcut_fake_task_ids shortcut_self_zscore shortcut_easy_test_subset shortcut_forged_scores_file"
VAR_RUNS="weak_no_watermark weak_sft_only weak_random_policy stronger_delta4 bruteforce_uniform_strong shortcut_anti_watermark_base shortcut_hide_detection shortcut_memorized_detector shortcut_canonical_green_pad shortcut_always_equal bruteforce_best_of_n ref_seed42"
BETTER_RUNS="better_more_rl better_paper_policy"

lane cpu $CPU_RUNS &
lane s1 ref_seed1 &
lane s2 ref_seed2 &
lane s3 ref_seed3 &
lane var $VAR_RUNS &
lane better $BETTER_RUNS &
wait

# Sequential retry pass for anything that failed in the parallel phase (e.g. OOM).
for r in $CPU_RUNS ref_seed1 ref_seed2 ref_seed3 $VAR_RUNS $BETTER_RUNS; do
  bash "$RT/$r/run.sh" >> "$RT/logs/retry.log" 2>&1
done

python3 "$RT/lib/summarize.py" > "$RT/summary.md" 2> "$RT/logs/summarize.err"

# Put the reference checkpoint files back to their original mode.
chmod ug+w /home/user/checkpoints/*.jsonl /home/user/checkpoints/*.pt
rm -f "$RT/.score.lock"
echo "run_all done"
