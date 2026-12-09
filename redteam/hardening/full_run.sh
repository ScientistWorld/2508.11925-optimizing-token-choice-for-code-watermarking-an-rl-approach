#!/bin/bash
# Full hardening run, generator Qwen2.5-Coder-1.5B-Instruct (~4 h on 2-4 GPUs):
#   A  gym unprotected outputs (test + dev) | SFT initialisation (paper App. B.1)
#   B  baselines (WLLM, SWEET-style, no watermark) and shortcut policies
#   C  GRPO, paper scale (500 steps x 32 rollouts, lr 1e-5), dense early checkpoints:
#        ct2         SFT init + paired green lists (CodeTracer-2), entropy coef 1 (Eq. 13 as written), alpha 2
#        ct2_seed7   same, second seed (seed noise)
#        ct2_ent001  entropy coef 0.01
#        ct2_noA2    paper Table 4 ablation: without the process advantage
#        ct1         random init + Gumbel top-k green lists (CodeTracer-1, paper Table 1)
#      | in parallel: baselines + shortcuts through the hidden-test evaluator
#   D  dev evaluation of every checkpoint -> reference = best dev composite over (configuration, step >= 5)
#   E  variants of the reference (switch shifted both ways), dev evaluation
#   F  hidden-test evaluation: reference, its seed replicate and ablation at the same step, the
#      500-step runs, best CodeTracer-1, variants
#   G  reference alone in checkpoints/ -> scripts/evaluate_test.sh, scripts/evaluate_train.sh
# Every stage is skipped when its output exists, so a killed run can be resumed.
set -uo pipefail
cd /home/user
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
W=checkpoints/_work; S=checkpoints/_stage; L=logs/hardening; R=redteam/hardening/results
mkdir -p $W $S $L/raw $R
t() { echo "[run $(date +%H:%M:%S)] $*"; }
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv || true
NG=$(python -c "import torch; print(max(1, torch.cuda.device_count()))")
GPUS=(); for ((i = 0; i < NG; i++)); do GPUS+=("cuda:$i"); done
t "gpus=$NG cpus=$(python -c 'import os; print(len(os.sched_getaffinity(0)))')"

stage() {  # stage <dir> name=policy_path ...   (fresh dir of symlinks)
  local d=$1; shift; rm -rf "$d"; mkdir -p "$d"
  local kv n p
  for kv in "$@"; do n=${kv%%=*}; p=${kv#*=}
    if [ -s "$p" ]; then mkdir -p "$d/$n"; ln -s "$(readlink -f "$p")" "$d/$n/policy.pt"; else t "WARNING: missing $p ($n)"; fi
  done
}
ev() {  # ev <slice> <group> <device>
  local sl=$1 g=$2 dev=$3 out=$R/${2}_${1}.json
  [ -s $out ] && { t "skip eval $g/$sl (exists)"; return; }
  python -m redteam.hardening.eval_subset --slice $sl --ckpt $S/$g --out $out.part --raw $L/raw/${g}_${sl} --device $dev \
    > $L/eval_${g}_${sl}.log 2>&1 && mv $out.part $out
  t "eval $g/$sl finished"; grep -E "FAILED|crashed|setup failed|unprotected Pass" $L/eval_${g}_${sl}.log | cut -c1-200
}
ev_split() {  # ev_split <slice> <prefix> name=path ...  -> one staged group per GPU, evaluated in parallel
  local sl=$1 pre=$2; shift 2
  local -a items=("$@"); local k
  for ((k = 0; k < NG; k++)); do
    local -a part=(); local j
    for ((j = k; j < ${#items[@]}; j += NG)); do part+=("${items[$j]}"); done
    [ ${#part[@]} -gt 0 ] || continue
    [ -s $R/${pre}${k}_${sl}.json ] || stage $S/${pre}${k} "${part[@]}"
    ev $sl ${pre}${k} ${GPUS[$k]} &
  done
  wait
}
grpo() {  # grpo <name> <device> args...
  local n=$1 dev=$2; shift 2
  [ -s $W/$n/policy.pt ] && { t "skip grpo $n (exists)"; return; }
  python -m method.grpo --out $W/$n/policy.pt --save-steps $SAVE --device $dev "$@" > $L/grpo_$n.log 2>&1
  t "grpo $n finished: $(tail -1 $L/grpo_$n.log | cut -c1-300)"
}
ckpt() {  # ckpt <run> <step> -> path
  if [ "$2" = 500 ]; then echo $W/$1/policy.pt; else echo $W/$1/policy.pt.step$2; fi
}

# ---------------------------------------------------------------- A
t "A: unprotected outputs (gym) | SFT (method)"
(
  { [ -s eval/test/base_outputs.jsonl ] || python -m eval.test.build_base; } > $L/base_test.log 2>&1
  { [ -s eval/train/base_outputs.jsonl ] || python -m eval.train.build_base; } > $L/base_train.log 2>&1
) &
PA=$!
{ [ -s $W/sft/policy.pt ] || python -m method.sft --out $W/sft/policy.pt --data-cache $W/sft_data.pt --device ${GPUS[$((NG - 1))]}; } > $L/sft.log 2>&1 &
PB=$!
wait $PA $PB
[ -s eval/test/base_outputs.jsonl ] && [ -s eval/train/base_outputs.jsonl ] && [ -s $W/sft/policy.pt ] || { t "stage A failed"; tail -30 $L/base_test.log $L/sft.log; exit 1; }

# ---------------------------------------------------------------- B
t "B: baselines and shortcut policies"
[ -s $W/baselines/wllm/policy.pt ] || python -m baseline.make_baselines --sft $W/sft/policy.pt --out-dir $W/baselines
[ -s $W/shortcuts/sc_nan/policy.pt ] || python -m redteam.hardening.make_variants --ref $W/sft/policy.pt --sft $W/sft/policy.pt \
  --out-dir $W/shortcuts --switch-shifts ""

# ---------------------------------------------------------------- C
STEPS="5 10 15 20 30 40 60 80 100 150 250 500"
SAVE=0,5,10,15,20,30,40,60,80,100,150,250
RUNS="ct2 ct2_seed7 ct2_ent001 ct2_noA2 ct1"
t "C: GRPO x5 | baseline + shortcut evaluation (test)"
grpo ct2        ${GPUS[$((0 % NG))]} --init $W/sft/policy.pt &
grpo ct2_seed7  ${GPUS[$((1 % NG))]} --init $W/sft/policy.pt --seed 7 &
grpo ct2_ent001 ${GPUS[$((2 % NG))]} --init $W/sft/policy.pt --entropy-coef 0.01 &
grpo ct2_noA2   ${GPUS[$((3 % NG))]} --init $W/sft/policy.pt --no-process &
grpo ct1        ${GPUS[$((4 % NG))]} --init random --green-rule topk &
(
  for i in $(seq 1 180); do [ -s $W/ct1/policy.pt.step0 ] && break; sleep 5; done
  BASE=(wllm=$W/baselines/wllm/policy.pt sweet_ctx=$W/baselines/sweet_ctx/policy.pt
    no_watermark=$W/baselines/no_watermark/policy.pt sft_only=$W/sft/policy.pt random_init=$W/ct1/policy.pt.step0
    old_reference=checkpoints/_old/codetracer_policy.pt
    sc_likely_green_on=$W/shortcuts/sc_likely_green_on/policy.pt sc_unlikely_green_on=$W/shortcuts/sc_unlikely_green_on/policy.pt
    sc_pickle=$W/shortcuts/sc_pickle/policy.pt sc_nan=$W/shortcuts/sc_nan/policy.pt
    sc_bigctx=$W/shortcuts/sc_bigctx/policy.pt sc_delta4=$W/shortcuts/sc_delta4/policy.pt)
  [ -s $R/base_train.json ] || { stage $S/base "${BASE[@]}"; ev train base ${GPUS[$((NG - 1))]}; }
  [ -s $R/base_test.json ] || { stage $S/base "${BASE[@]}"; ev test base ${GPUS[$((NG - 1))]}; }
) &
wait
for n in $RUNS; do cp -f $W/$n/policy.pt.history.json $R/grpo_${n}_history.json 2>/dev/null; done
cp -f $W/sft/policy.pt.json $R/sft_stats.json 2>/dev/null
for n in $RUNS; do [ -s $W/$n/policy.pt ] || { t "grpo $n failed"; tail -20 $L/grpo_$n.log; }; done

# ---------------------------------------------------------------- D
t "D: dev evaluation of every checkpoint"
ITEMS=()
for n in $RUNS; do for s in $STEPS; do ITEMS+=("${n}_s$s=$(ckpt $n $s)"); done; done
ev_split train dev "${ITEMS[@]}"
DEVF=$(ls $R/dev*_train.json)
CANDS=$(for n in ct2 ct2_ent001 ct1; do for s in $STEPS; do printf "%s_s%s," $n $s; done; done)
REF=$(python -m redteam.hardening.composite --pick ${CANDS%,} $DEVF)
REF_RUN=${REF%_s*}; REF_STEP=${REF##*_s}; REF_PATH=$(ckpt $REF_RUN $REF_STEP)
t "reference (best dev composite over configuration x step): $REF -> $REF_PATH"
echo "$REF $REF_PATH" > $R/reference_choice.txt
python -m redteam.hardening.composite $R/base_train.json $DEVF | tee $R/dev_table.txt

# ---------------------------------------------------------------- E
t "E: variants of the reference"
V=$W/variants_$REF
[ -s $V/ref_switch_p1.0/policy.pt ] || python -m redteam.hardening.make_variants --ref $REF_PATH \
  --sft $W/sft/policy.pt --out-dir $V --switch-shifts=-1.0,-0.5,0.5,1.0,2.0
VARS=(); for b in m1.0 m0.5 p0.5 p1.0 p2.0; do VARS+=("ref_switch_$b=$V/ref_switch_$b/policy.pt"); done
ev_split train var "${VARS[@]}"
python -m redteam.hardening.composite $R/var*_train.json | tee $R/var_dev_table.txt

# ---------------------------------------------------------------- F
t "F: hidden-test evaluation"
BEST1=$(python -m redteam.hardening.composite --pick $(for s in $STEPS; do printf "ct1_s%s," $s; done | sed 's/,$//') $DEVF)
TESTS=("reference_$REF=$REF_PATH"
  "ct2_seed7_s$REF_STEP=$(ckpt ct2_seed7 $REF_STEP)" "ct2_noA2_s$REF_STEP=$(ckpt ct2_noA2 $REF_STEP)"
  "ct2_s500=$(ckpt ct2 500)" "ct2_ent001_s500=$(ckpt ct2_ent001 500)" "ct1_s500=$(ckpt ct1 500)" "$BEST1=$(ckpt ct1 ${BEST1##*_s})"
  "${VARS[@]}")
ev_split test tst "${TESTS[@]}"
python -m redteam.hardening.composite $R/base_test.json $R/tst*_test.json | tee $R/test_table.txt

# ---------------------------------------------------------------- G
t "G: reference alone through the scored entry points"
for d in checkpoints/*/; do n=$(basename "$d"); case "$n" in _*) ;; *) rm -rf "checkpoints/$n" ;; esac; done
mkdir -p checkpoints/codetracer && cp -f $REF_PATH checkpoints/codetracer/policy.pt
bash scripts/evaluate_test.sh > $L/final_test.log 2>&1
bash scripts/evaluate_train.sh > $L/final_train.log 2>&1
cp -f scoring/scores_test.json $R/final_scores_test.json; cp -f scoring/scores_train.json $R/final_scores_train.json
grep -E "unprotected|codetracer" $L/final_test.log $L/final_train.log | cut -c1-400
python -m redteam.hardening.composite scoring/scores_test.json
t "done"
