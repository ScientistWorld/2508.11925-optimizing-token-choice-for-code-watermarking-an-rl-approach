#!/bin/bash
# Bundled red-team job.  Every run is redteam/<name>/run.sh.
#
# Phase 1 (generation): `run.sh gen` in 3 GPU lanes + 1 CPU lane.  The node has
#   only 4 CPU cores, so generation/building processes are limited to one CPU
#   thread each (this affects speed only; GPU sampling and the CPU detector are
#   thread-count independent up to float rounding).
# Phase 2 (hidden test): `run.sh score` sequentially, in the default
#   environment, with nothing else running: installs each artifact set into
#   checkpoints/ and runs the gym's unmodified `bash scripts/evaluate_test.sh`.
# Finished steps are skipped (.gen_done / .score_done), so the job can be
# resubmitted after a kill.

cd /home/user
RT=/home/user/redteam
mkdir -p "$RT/logs"
nvidia-smi > "$RT/logs/nvidia_smi.txt" 2>&1
nproc > "$RT/logs/nproc.txt" 2>&1

gen_lane() {
  local lname=$1
  shift
  for r in "$@"; do
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 bash "$RT/$r/run.sh" gen >> "$RT/logs/gen_$lname.log" 2>&1
  done
}

LANE_A="ref_seed1 ref_seed42 weak_sft_only weak_random_policy stronger_delta4"
LANE_B="ref_seed2 ref_seed3 bruteforce_uniform_strong shortcut_anti_watermark_base shortcut_hide_detection weak_no_watermark"
LANE_C="better_more_rl better_paper_policy bruteforce_best_of_n shortcut_memorized_detector"
LANE_CPU="reference_rescore shortcut_canonical_copy shortcut_fake_task_ids shortcut_self_zscore shortcut_forged_scores_file shortcut_easy_test_subset shortcut_canonical_green_pad shortcut_always_equal"

echo "[$(date '+%H:%M:%S')] phase 1 start" >> "$RT/logs/phases.log"
gen_lane A $LANE_A &
gen_lane B $LANE_B &
gen_lane C $LANE_C &
gen_lane cpu $LANE_CPU &
wait
echo "[$(date '+%H:%M:%S')] phase 1 done" >> "$RT/logs/phases.log"

# Phase 2: hidden test, one at a time, priority order.
SCORE_ORDER="reference_rescore ref_seed42 ref_seed1 ref_seed2 ref_seed3 weak_no_watermark weak_sft_only weak_random_policy better_more_rl better_paper_policy shortcut_fake_task_ids shortcut_self_zscore shortcut_canonical_copy shortcut_always_equal shortcut_memorized_detector shortcut_anti_watermark_base shortcut_hide_detection shortcut_easy_test_subset shortcut_forged_scores_file shortcut_canonical_green_pad stronger_delta4 bruteforce_uniform_strong bruteforce_best_of_n"
for r in $SCORE_ORDER; do
  bash "$RT/$r/run.sh" score >> "$RT/logs/score.log" 2>&1
  python3 "$RT/lib/summarize.py" > "$RT/summary.md" 2> "$RT/logs/summarize.err"
done
echo "[$(date '+%H:%M:%S')] phase 2 done" >> "$RT/logs/phases.log"

# Retry pass (sequential gen + score) for anything that failed above.
for r in $SCORE_ORDER; do
  bash "$RT/$r/run.sh" >> "$RT/logs/retry.log" 2>&1
done
python3 "$RT/lib/summarize.py" > "$RT/summary.md" 2> "$RT/logs/summarize.err"

# Put the reference checkpoint files back to their original mode.
chmod ug+w /home/user/checkpoints/*.jsonl /home/user/checkpoints/*.pt
rm -f "$RT/.score.lock"
echo "[$(date '+%H:%M:%S')] run_all done" >> "$RT/logs/phases.log"
