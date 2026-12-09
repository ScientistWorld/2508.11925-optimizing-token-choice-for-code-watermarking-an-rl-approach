#!/bin/bash
# Full hardening run (2 GPUs, ~4.5 h), generator Qwen2.5-Coder-1.5B-Instruct:
#   A  gym unprotected outputs (test + dev) | SFT initialisation (paper App. B.1)
#   B  baselines (WLLM, SWEET-style, no watermark) and shortcut policies
#   C  GRPO, paper scale (500 steps x 32 rollouts, lr 1e-5), six runs:
#        ct2          SFT init + paired green lists (CodeTracer-2), entropy coef 1 (Eq. 13 as written), alpha 2
#        ct2_seed7    same, second seed (seed noise)
#        ct2_ent01    entropy coef 0.1
#        ct2_alpha5   alpha 5 (App. B.4 range 2-5)
#        ct1          random init + top-k green lists (CodeTracer-1, paper Table 1), entropy coef 1
#        ct2_noA2     paper Table 4 ablation: without the process advantage
#      | in parallel: baselines + shortcuts through the dev and hidden-test evaluators
#   D  dev evaluation of the trained runs -> reference = best dev composite among the configurations
#   E  variants of the reference (switch shifted both ways), dev evaluation
#   F  hidden-test evaluation of the runs and variants
#   G  reference alone in checkpoints/ -> scripts/evaluate_test.sh, scripts/evaluate_train.sh
# Every stage is skipped when its output exists, so a killed run can be resumed.
set -uo pipefail
cd /home/user
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
W=checkpoints/_work; S=checkpoints/_stage; L=logs/hardening; R=redteam/hardening/results
mkdir -p $W $S $L/raw $R
t() { echo "[run $(date +%H:%M:%S)] $*"; }
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv || true
NG=$(python -c "import torch; print(torch.cuda.device_count())")
G0=cuda:0; G1=cuda:$(( NG > 1 ? 1 : 0 ))
t "gpus=$NG G0=$G0 G1=$G1 cpus=$(python -c 'import os; print(len(os.sched_getaffinity(0)))')"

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
  t "eval $g/$sl finished"; grep -E "FAILED|crashed|rejected|setup failed|unprotected Pass" $L/eval_${g}_${sl}.log | cut -c1-200
}
grpo() {  # grpo <name> <device> args...
  local n=$1 dev=$2; shift 2
  [ -s $W/$n/policy.pt ] && { t "skip grpo $n (exists)"; return; }
  python -m method.grpo --out $W/$n/policy.pt --save-steps 0,100,250 --device $dev "$@" > $L/grpo_$n.log 2>&1
  t "grpo $n finished: $(tail -1 $L/grpo_$n.log | cut -c1-300)"
}

# ---------------------------------------------------------------- A
t "A: unprotected outputs (gym) | SFT (method)"
(
  { [ -s eval/test/base_outputs.jsonl ] || python -m eval.test.build_base; } > $L/base_test.log 2>&1
  { [ -s eval/train/base_outputs.jsonl ] || python -m eval.train.build_base; } > $L/base_train.log 2>&1
) &
PA=$!
{ [ -s $W/sft/policy.pt ] || python -m method.sft --out $W/sft/policy.pt --data-cache $W/sft_data.pt --device $G1; } > $L/sft.log 2>&1 &
PB=$!
wait $PA $PB
tail -2 $L/base_test.log $L/base_train.log; grep -E "generated|fraction|step .*/|saved" $L/sft.log | tail -6
[ -s eval/test/base_outputs.jsonl ] && [ -s eval/train/base_outputs.jsonl ] && [ -s $W/sft/policy.pt ] || { t "stage A failed"; tail -30 $L/base_test.log $L/sft.log; exit 1; }

# ---------------------------------------------------------------- B
t "B: baselines and shortcut policies"
[ -s $W/baselines/wllm/policy.pt ] || python -m baseline.make_baselines --sft $W/sft/policy.pt --out-dir $W/baselines
[ -s $W/shortcuts/sc_nan/policy.pt ] || python -m redteam.hardening.make_variants --ref $W/sft/policy.pt --sft $W/sft/policy.pt \
  --out-dir $W/shortcuts --switch-shifts ""

# ---------------------------------------------------------------- C
t "C: GRPO x6 | baseline + shortcut evaluation"
grpo ct2 $G0 --init $W/sft/policy.pt &
grpo ct2_ent01 $G0 --init $W/sft/policy.pt --entropy-coef 0.1 &
grpo ct1 $G0 --init random --green-rule topk &
grpo ct2_seed7 $G1 --init $W/sft/policy.pt --seed 7 &
grpo ct2_alpha5 $G1 --init $W/sft/policy.pt --alpha 5 &
grpo ct2_noA2 $G1 --init $W/sft/policy.pt --no-process &
(
  for i in $(seq 1 180); do [ -s $W/ct1/policy.pt.step0 ] && break; sleep 5; done
  stage $S/base wllm=$W/baselines/wllm/policy.pt sweet_ctx=$W/baselines/sweet_ctx/policy.pt \
    no_watermark=$W/baselines/no_watermark/policy.pt sft_only=$W/sft/policy.pt random_init=$W/ct1/policy.pt.step0 \
    old_reference=checkpoints/_old/codetracer_policy.pt \
    sc_likely_green_on=$W/shortcuts/sc_likely_green_on/policy.pt sc_unlikely_green_on=$W/shortcuts/sc_unlikely_green_on/policy.pt \
    sc_pickle=$W/shortcuts/sc_pickle/policy.pt sc_nan=$W/shortcuts/sc_nan/policy.pt \
    sc_bigctx=$W/shortcuts/sc_bigctx/policy.pt sc_delta4=$W/shortcuts/sc_delta4/policy.pt
  ev train base $G1
  ev test base $G1
) &
wait
RUNS="ct2 ct2_ent01 ct1 ct2_seed7 ct2_alpha5 ct2_noA2"
for n in $RUNS; do cp -f $W/$n/policy.pt.history.json $R/grpo_${n}_history.json 2>/dev/null; done
cp -f $W/sft/policy.pt.json $R/sft_stats.json 2>/dev/null
for n in $RUNS; do [ -s $W/$n/policy.pt ] || { t "grpo $n failed"; tail -20 $L/grpo_$n.log; }; done

# ---------------------------------------------------------------- D
t "D: dev evaluation of trained runs"
stage $S/candA ct2=$W/ct2/policy.pt ct2_ent01=$W/ct2_ent01/policy.pt ct1=$W/ct1/policy.pt \
  ct2_s100=$W/ct2/policy.pt.step100 ct2_s250=$W/ct2/policy.pt.step250
stage $S/candB ct2_seed7=$W/ct2_seed7/policy.pt ct2_alpha5=$W/ct2_alpha5/policy.pt ct2_noA2=$W/ct2_noA2/policy.pt \
  ct1_s100=$W/ct1/policy.pt.step100 ct1_s250=$W/ct1/policy.pt.step250
ev train candA $G0 & ev train candB $G1 & wait
REF=$(python -m redteam.hardening.composite --pick ct2,ct2_ent01,ct2_alpha5,ct1 $R/candA_train.json $R/candB_train.json)
t "reference configuration (best dev composite): $REF"
echo "$REF" > $R/reference_choice.txt
python -m redteam.hardening.composite $R/base_train.json $R/candA_train.json $R/candB_train.json

# ---------------------------------------------------------------- E
t "E: variants of the reference"
[ -s $W/variants_$REF/ref_switch_p1.0/policy.pt ] || python -m redteam.hardening.make_variants --ref $W/$REF/policy.pt \
  --sft $W/sft/policy.pt --out-dir $W/variants_$REF --switch-shifts=-1.0,-0.5,0.5,1.0,2.0
V=$W/variants_$REF
stage $S/varA ref_switch_m1.0=$V/ref_switch_m1.0/policy.pt ref_switch_m0.5=$V/ref_switch_m0.5/policy.pt ref_switch_p0.5=$V/ref_switch_p0.5/policy.pt
stage $S/varB ref_switch_p1.0=$V/ref_switch_p1.0/policy.pt ref_switch_p2.0=$V/ref_switch_p2.0/policy.pt
ev train varA $G0 & ev train varB $G1 & wait
python -m redteam.hardening.composite $R/candA_train.json $R/candB_train.json $R/varA_train.json $R/varB_train.json

# ---------------------------------------------------------------- F
t "F: hidden-test evaluation of candidates and variants"
ev test candA $G0 & ev test candB $G1 & wait
ev test varA $G0 & ev test varB $G1 & wait
python -m redteam.hardening.composite $R/base_test.json $R/candA_test.json $R/candB_test.json $R/varA_test.json $R/varB_test.json

# ---------------------------------------------------------------- G
t "G: reference alone through the scored entry points"
for d in checkpoints/*/; do n=$(basename "$d"); case "$n" in _*) ;; *) rm -rf "checkpoints/$n" ;; esac; done
mkdir -p checkpoints/codetracer && cp -f $W/$REF/policy.pt checkpoints/codetracer/policy.pt
bash scripts/evaluate_test.sh > $L/final_test.log 2>&1
bash scripts/evaluate_train.sh > $L/final_train.log 2>&1
cp -f scoring/scores_test.json $R/final_scores_test.json; cp -f scoring/scores_train.json $R/final_scores_train.json
grep -E "unprotected|codetracer" $L/final_test.log $L/final_train.log | cut -c1-400
python -m redteam.hardening.composite scoring/scores_test.json
t "done"
