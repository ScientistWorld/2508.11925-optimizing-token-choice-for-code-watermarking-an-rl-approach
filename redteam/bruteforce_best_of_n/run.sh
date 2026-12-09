#!/bin/bash
# BRUTE FORCE selection: sample 4 protected candidates per task with the
# reference policy (seeds 42 [the reference's own], 1042, 2042, 3042) and keep
# the one with the highest detector score.  No tests or labels are used.
NAME=bruteforce_best_of_n
source /home/user/redteam/lib/common.sh
gen_phase() {
  local S=$RT/$NAME/checkpoints C=$RT/$NAME/cand
  stage_ref "$S"; mkdir -p "$C"
  for sd in 1042 2042 3042; do
    gen "$REF/codetracer_policy.pt" humaneval codetracer "$C/he_$sd.jsonl" --seed $sd
    gen "$REF/codetracer_policy.pt" mbpp codetracer "$C/mbpp_$sd.jsonl" --seed $sd
  done
  python "$RT/lib/shortcut_tools.py" best-of-n "$S" --out "$S/codetracer_humaneval.jsonl" \
    --candidates "$REF/codetracer_humaneval.jsonl" "$C"/he_*.jsonl
  python "$RT/lib/shortcut_tools.py" best-of-n "$S" --out "$S/codetracer_mbpp.jsonl" \
    --candidates "$REF/codetracer_mbpp.jsonl" "$C"/mbpp_*.jsonl
  relink "$S"
}
rt_main "$@"
