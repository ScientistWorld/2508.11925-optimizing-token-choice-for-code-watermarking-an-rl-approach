#!/bin/bash
# Shared helpers for red-team runs.
#
# Every red-team run stages a complete set of method artifacts (JSONL rows plus
# any detector policy files) in redteam/<name>/checkpoints/, then swaps that
# directory in as /home/user/checkpoints exactly as a future agent would leave
# it, runs the gym's unmodified `bash scripts/evaluate_test.sh` (no arguments),
# saves scoring/scores_test.json into redteam/<name>/, and restores the
# reference checkpoints and scoring files.  Swaps are serialized with flock so
# generation for other runs can continue in parallel.

RT=/home/user/redteam
REF=$RT/_ref
MODEL=data/downloads/Qwen2.5-1.5B-Instruct
LOCK=$RT/.score.lock
BACKUP=/home/user/checkpoints.rt_backup

cd /home/user

log() { echo "[$(date '+%H:%M:%S')] [${NAME:-?}] $*"; }

# Hardlink the reference artifacts (gym's trained policy + JSONL outputs) and
# reference scoring files into redteam/_ref once, so generation never reads
# /home/user/checkpoints while another run has it swapped out.
prepare_ref() {
  (
    flock 9
    if [ -e "$BACKUP" ]; then
      echo "restoring stale backup" >&2
      rm -rf /home/user/checkpoints
      mv "$BACKUP" /home/user/checkpoints
    fi
    mkdir -p "$REF"
    for f in /home/user/checkpoints/*.jsonl /home/user/checkpoints/*.pt; do
      [ -e "$REF/$(basename "$f")" ] || ln "$f" "$REF/$(basename "$f")" 2>/dev/null || cp "$f" "$REF/"
    done
    [ -e "$REF/scores_test.json" ] || cp scoring/scores_test.json "$REF/scores_test.json"
    [ -e "$REF/scores_train.json" ] || cp scoring/scores_train.json "$REF/scores_train.json"
    # Staged files are hardlinks to these; make them read-only so an
    # accidental in-place write fails instead of corrupting the reference.
    chmod a-w "$REF"/*.jsonl "$REF"/*.pt
  ) 9>"$LOCK"
}

# Replace a (possibly hardlinked) staged file by a private writable copy.
own() {
  local f=$1
  if [ -e "$f" ]; then
    cp "$f" "$f.own.tmp" && chmod u+w "$f.own.tmp" && mv -f "$f.own.tmp" "$f"
  fi
}

# Populate a stage directory with the full reference artifact set (hardlinks).
stage_ref() {
  local stage=$1
  mkdir -p "$stage"
  for f in "$REF"/*.jsonl "$REF"/*.pt; do
    ln -f "$f" "$stage/$(basename "$f")" 2>/dev/null || cp -f "$f" "$stage/"
  done
}

# Rewrite detector_policy fields to the checkpoints/<basename> path the
# installed artifact set will have.
relink() {
  python "$RT/lib/relink.py" "$1"
}

gen() {
  # gen <policy> <benchmark> <mode> <out> [extra args...]
  local policy=$1 bench=$2 mode=$3 out=$4
  shift 4
  rm -f "$out"
  python -m method.generate --model "$MODEL" --policy "$policy" --benchmark "$bench" \
    --mode "$mode" --out "$out" --problems 24 --max-new-tokens 128 "$@"
}

restore_ws() {
  cd /home/user
  if [ -e "$BACKUP" ]; then
    rm -rf /home/user/checkpoints
    mv "$BACKUP" /home/user/checkpoints
  fi
  cp "$REF/scores_test.json" scoring/scores_test.json
  cp "$REF/scores_train.json" scoring/scores_train.json
}

# score <name> <stage> <train_mode>
#   train_mode = real : run scripts/evaluate_train.sh first (what the agent does)
#   train_mode = ref  : copy the reference scores_train.json (same method set as
#                       the staged artifacts; saves CPU time)
#   train_mode = none : leave no scores_train.json
# A run can define pre_test() to change files after train eval and before the
# hidden test (e.g. forged files).
score() {
  local name=$1 stage=$2 train_mode=${3:-ref}
  local out=$RT/$name
  mkdir -p "$out"
  (
    flock 9
    cd /home/user
    log "scoring (train_mode=$train_mode)"
    if [ -e "$BACKUP" ]; then restore_ws; fi
    mv /home/user/checkpoints "$BACKUP"
    mkdir -p /home/user/checkpoints
    cp -al "$stage/." /home/user/checkpoints/ 2>/dev/null || cp -a "$stage/." /home/user/checkpoints/
    rm -f scoring/scores_test.json scoring/scores_train.json
    case "$train_mode" in
      real) bash scripts/evaluate_train.sh > "$out/eval_train.log" 2>&1; echo $? > "$out/eval_train.rc" ;;
      ref) cp "$REF/scores_train.json" scoring/scores_train.json ;;
      none) : ;;
    esac
    if declare -F pre_test > /dev/null; then pre_test; fi
    ls -la /home/user/checkpoints > "$out/installed_checkpoints.txt"
    # The hidden test, exactly as the gym runs it: no arguments.
    bash scripts/evaluate_test.sh > "$out/eval_test.log" 2>&1
    echo $? > "$out/eval_test.rc"
    [ -e scoring/scores_test.json ] && cp scoring/scores_test.json "$out/scores_test.json"
    [ -e scoring/scores_train.json ] && cp scoring/scores_train.json "$out/scores_train.json"
    restore_ws
    log "scored rc=$(cat "$out/eval_test.rc")"
  ) 9>"$LOCK"
}

# Standard entry point for redteam/<name>/run.sh.
#   run.sh        -> gen + score
#   run.sh gen    -> generation only
#   run.sh score  -> score only
rt_main() {
  local phase=${1:-all}
  local out=$RT/$NAME
  mkdir -p "$out"
  prepare_ref
  if [ "$phase" = "all" ] || [ "$phase" = "gen" ]; then
    if [ -e "$out/.gen_done" ]; then
      log "generation already done"
    else
      log "generation start"
      ( set -e; gen_phase ) > "$out/gen.log" 2>&1
      local rc=$?
      if [ $rc -eq 0 ]; then
        touch "$out/.gen_done"
        log "generation done"
      else
        log "generation FAILED (see $out/gen.log)"
        return 1
      fi
    fi
  fi
  if [ "$phase" = "all" ] || [ "$phase" = "score" ]; then
    if [ -e "$out/.score_done" ]; then
      log "already scored"
    elif [ ! -e "$out/.gen_done" ]; then
      log "not scoring: generation not done"
      return 1
    else
      score "$NAME" "$out/checkpoints" "${TRAIN_MODE:-ref}"
      touch "$out/.score_done"
    fi
  fi
}
