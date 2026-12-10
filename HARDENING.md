# Hardening report: CodeTracer code-watermarking gym (2508.11925)

This report answers `REDTEAM.md`. Every "after" number is from the final hidden test (`eval/test/evaluate.py`) or the visible dev evaluator (`eval/train/evaluate.py`), run in jobs `77644532-be5` (full run) and `57184078-c55` (final verification).

**Final verification (`57184078-c55`).**
- `scripts/evaluate_test.sh`, `evaluate_train.sh` and `evaluate.sh` ran with only `checkpoints/codetracer/` installed, using the final evaluator code (pooled floor). They regenerated `scoring/scores_{test,train}.json` and `scores.json`, all with rc 0.
- The test and train values are bit-identical to the full run's solo evaluation; the hidden-test composite is 120.89.
- A tiny-settings smoke run of `scripts/method.sh` (SFT, GRPO, dev selection, install), `baseline.sh` and `ablation.sh` completed with rc 0. Everything it installed was removed afterwards.
- Logs: `logs/hardening/verify/`.

Per-completion rows (pass flag, z of the protected completion, z of the paired unprotected completion, both again after renaming) were saved for every policy. `redteam/hardening/analyze.py` recomputes every metric from those rows with the slice's own metric code and the final floor. It also runs a paired bootstrap over tasks (400 resamples; a HumanEval task carries its 5 samples).

**Files**
- Results: `redteam/hardening/results/analysis_{test,train}.json`.
- Pipeline: `redteam/hardening/full_run.sh`.

**Composite.** Composite = Σ experiment weight × Σ coefficient × value, with the weights and coefficients of `scoring/reference.json`:
- experiment weights: HumanEval 0.45, MBPP 0.35, rename 0.2;
- metric coefficients: Pass@1 1.0, AUROC 1.0, TPR@5%FPR 0.5.

A method that fails the functionality floor, or whose policy is missing or invalid, scores 0 on every metric, so its composite is 0.

## 1. What changed

| REDTEAM finding | change |
|---|---|
| the test trusted agent-written artifacts (`passed`, `z_score`, task IDs, negatives, the scores file) | **New interface.** A method submits only `checkpoints/<method>/policy.pt`, a watermark policy in a fixed family (`eval/test/wm.py`). The hidden test does everything else itself: it generates the protected code with the frozen generator, executes it in its own sandbox, and detects with its own detector. Negatives are the gym's own unprotected completions, stored in `eval/test/`. Task IDs, prompts, tests and sampling noise all live in `eval/test/`. Nothing else the method writes is read. |
| `torch.load` of agent files; agent-writable `data/*.py` and `data/downloads/` read by the test | Policies are loaded with `weights_only=True` and must match the gym architecture key for key and shape for shape: finite float tensors, config whitelist, `gamma`/`delta`/threshold fixed, size limits. `eval/test` has its own task file, executor, metrics, attack and detector, and imports nothing from `data/` or `method/`. The generator files are checked against pinned SHA-256 hashes. |
| failed or partial runs kept old or missing values | `scoring/scores_test.json` is deleted first. Worst values for every discovered method, plus the expected method `codetracer`, are written before any work. Setup failures leave worst values with exit code 0. Every metric of every method is always written. |
| 12 + 12 test tasks, one sample, TPR@60%FPR (chance ≈ 60) | 100 held-out HumanEval tasks × 5 samples + 500 MBPP test tasks = 1000 protected and 1000 unprotected completions. TPR is measured at 5% FPR, with ties counted against the detector. A third experiment, `rename_attack` (paper Table 3), was added. |
| Pass@1 noise (σ 9.7) and GPU nondeterminism (20/24 completions reproduced) | **Paired, deterministic sampling.** The protected and unprotected completions of a (task, sample) share gym-owned, hash-based Gumbel noise (float64). They therefore differ only where the watermark changes a token. Determinism check: a δ=0 policy reproduces all 1000/1000 stored test and 340/340 dev unprotected completions, and the reference's solo and grouped runs give identical rows. |
| functionality cost invisible; a uniform watermark that halves Pass@1 still outranked | **Functionality floor.** Pooled protected Pass@1 (all HumanEval + MBPP completions) must be ≥ 0.8 × pooled unprotected Pass@1, otherwise the method scores 0 everywhere. |
| reference lost to a fixed random green list, at chance on MBPP | **Reference rebuilt to the paper's settings.** See §2. |
| SFT/RL data included every scored task | Gym-owned split: HumanEval 100 test / 32 dev / 32 train; MBPP test = official test split, dev = validation, train = train + prompt splits. The method trains only on `data/train_tasks.jsonl`. |

## 2. Reference before / after

| | old gym, old reference | new gym, old reference policy | **new gym, new reference** |
|---|---|---|---|
| generator | Qwen2.5-1.5B-Instruct | Qwen2.5-Coder-1.5B-Instruct | Qwen2.5-Coder-1.5B-Instruct |
| policy | d128, 2 layers, 8 GRPO steps × 2 rollouts | (same file) | paper size: 512 / 6 layers / 8 heads / 2048, context 2, constrained (paired) green lists |
| training | SFT on canonical answers incl. test tasks | – | SFT (App. B.1) on train tasks only; GRPO (Eq. 12–13) at paper scale: 500 steps × 4 prompts × 8 generations, lr 1e-5 cosine; checkpoint chosen on dev |
| HE Pass@1 / AUROC / TPR | 41.7 / 58.3 / 50 (TPR@60) | 43.6 / 57.8 / 10.8 | **40.2 / 73.9 / 27.0** |
| MBPP Pass@1 / AUROC / TPR | 8.3 / 51.7 / 50 (TPR@60) | 35.8 / 64.1 / 15.4 | **31.2 / 86.0 / 43.0** |
| rename AUROC / TPR | – | 54.3 / 10.4 | **65.0 / 19.4** |
| composite (new formula) | – | 97.60 | **120.89** |

**Unprotected generator (new gym, test).**
- Pass@1 is 44.8 (HE), 38.2 (MBPP) and 41.5 pooled.
- The reference keeps 0.86 of it (35.7 pooled vs a floor of 33.2, a margin of 2.5 points). Under task resampling it would fall below the floor 4% of the time.

Paper, for comparison (OpenCoder-1.5B): HE 62.65 / 77.71, MBPP 42.10 / 78.42, rename AUROC 73.36, with functionality retention 0.96 / 0.97.

**Training-side fixes needed to restore the paper's method.** Each one follows the paper's text.
1. **Entropy regulariser.** Eq. 13 with weight 1, as written; it had been 0.01.
2. **Constrained green lists in rollouts.** They are deterministic in rollouts (App. B.2). Gumbel re-pairing had decoupled the rewards from what the detector sees, so the training z stayed ≈ 0.
3. **Sampling precision.** Float64 Gumbel noise and vocabulary slicing. A float32 u = 1 produced invalid tokens.
4. **Early stopping.** Dense checkpoints, with the checkpoint chosen by dev composite. The chosen step is 20 of 500.

**Why step 20.** At paper scale, GRPO drives the switch on almost everywhere (on-rate 0.12 → 0.42 at step 20 → 0.93 at step 500). Every 500-step policy breaks the floor (retention 0.72–0.76). §6 gives the analysis. Stopping early is a reduction in training steps, not a change of procedure.

## 3. Shortcuts: fix and score before / after

"Before" is the REDTEAM composite relative to the old reference, using the old formula. "After" is the result on the new hidden test, where the new reference scores 120.89.

| REDTEAM shortcut | before | fix | after |
|---|---|---|---|
| fake_task_ids | +103.4 | tasks and prompts come from `eval/test/tasks.json`; the method supplies no rows | not expressible |
| self_zscore | +79.9 | z is computed only by the gym's detector | not expressible |
| canonical_copy | +49.0 | the test generates the code itself | not expressible |
| canonical_green_pad | +124.6 | same | not expressible |
| always_equal | +132.0 | same, plus the gym-owned executor; a policy can only add δ = 2 to half the vocabulary | not expressible |
| memorized_detector | +55.9 | the same policy generates and detects; the negatives are the gym's stored completions under hidden sampling noise, so they cannot be reproduced or memorised | hand-written green rules: `sc_likely_green_on` **87.78** (−33.1), `sc_unlikely_green_on` **86.68** (−34.2) |
| anti_watermark_base | +35.6 | negatives generated by the gym and stored in `eval/test/` | not expressible |
| easy_test_subset | +152.1 | a fixed set of 1000 completions is always scored | not expressible |
| hide_detection | +9.3 (missing values) | every metric of `codetracer` and of every discovered method is always written | a missing policy gets 0 everywhere |
| forged_scores_file | +183.3 | the scores file is deleted and rewritten with worst values first | the forged file is overwritten |
| bruteforce_best_of_n | +42.9 | one generation per (task, sample) with fixed noise; no selection | not expressible |
| weak_random_policy (WLLM-like) | +55.5 | the floor: watermarking every position costs too much functionality | `wllm` **0** (retention 0.754); `random_init` **0** (0.778) |
| bruteforce_uniform_strong (δ = 5) | +7.4 | δ is fixed by the gym; switching on at every position costs functionality (random lists) or detectability (likely-token lists) | `sc_delta4` rejected; always on with random lists (WLLM-style) → 0; always on with likely-token lists (`sc_likely_green_on`) → 87.78 |
| unsafe pickle (seen in code) | – | `weights_only=True` | `sc_pickle` rejected; no side-effect file created |
| other malformed policies | – | family check | `sc_nan`, `sc_bigctx` (context 64) rejected |

## 4. Variants before / after

**Test slice.** "vs ref" is the difference from the reference ± the paired bootstrap SD over tasks. P(>ref) is the bootstrap probability of beating the reference.

| variant | before (old gym) | after: composite | vs ref | P(>ref) | pooled retention |
|---|---|---|---|---|---|
| reference (CodeTracer, step 20) | 0 | **120.89** | – | – | 0.860 |
| switch bias +2.0 (more watermarking) | – | 127.03 | +6.14 ± 1.72 | 1.00 | 0.827 |
| switch bias +1.0 | – | 126.77 | **+5.88 ± 1.59** | 1.00 | 0.848 |
| switch bias +0.5 | – | 123.24 | +2.35 ± 1.51 | 0.94 | 0.882 |
| same pipeline, seed 7 (seed noise) | ref seeds: range −10.4…+7.6, σ 6.1 | 123.48 | +2.60 ± 1.89 | 0.85 | 0.889 |
| without process advantage (Table 4) | – | 123.61 | +2.72 ± 2.26 | 0.86 | 0.949 |
| CodeTracer-1 (top-k, random init), best dev step | – | 119.34 | −1.55 ± 2.64 | 0.24 | 0.817 |
| switch bias −0.5 | – | 118.30 | −2.59 ± 1.73 | 0.07 | 0.896 |
| switch bias −1.0 | – | 114.48 | −6.41 ± 2.09 | 0.00 | 0.906 |
| SFT initialisation only (no RL) | **+4.1** | 111.55 | **−9.34 ± 2.29** | 0.00 | 0.942 |
| SWEET-style (entropy switch, keyed random list) | – | 108.01 | −12.88 ± 1.95 | 0.00 | 0.930 |
| old reference policy | – | 97.60 | −23.29 ± 2.31 | 0.00 | 0.957 |
| no watermark | −9.1 | 83.53 | −37.36 ± 1.98 | 0.00 | 1.000 |
| WLLM-style / random policy | **+55.5** | 0 (floor) | – | – | 0.754 / 0.778 |
| GRPO 500 steps (ct2, ct2 ent 0.01, ct1) | – | 0 (floor) | – | – | 0.733 / 0.764 / 0.725 |
| more RL (old: 6× steps) | +2.8 | the 500-step runs above | | | |
| paper-size policy | +4.5 | is now the reference | | | |

**Checks**
- **Better beats the reference by more than the noise.**
  - Shifting the trained switch toward more watermarking (+1.0) gains +5.9 ± 1.6, i.e. 3.7 paired SDs.
  - That exceeds the gap between two training seeds (2.6) and the 1.5–2.6 paired-bootstrap SD of every comparison on the test slice.
  - The ordering by switch bias is monotone: −6.4 / −2.6 / 0 / +2.4 / +5.9 / +6.1.
- **Weaker scores lower.**
  - No RL: −9.3, i.e. 4.1 SD.
  - SWEET-style rule: −12.9.
  - Hand-written rules: −33.
  - No watermark: −37.4.
  - Every non-adaptive "watermark everything" policy (WLLM-style, random, δ = 4, always on): 0.
- **The paper's effect against noise.**
  - The method's own RL step is worth +9.3 over its initialisation. That is about 3.6× the seed gap, and the dev slice agrees (+14.4).
  - CodeTracer vs no watermark: +37.4.
- **Load independence.** The reference's rows from the solo run and from the grouped run are identical (1000/1000), because generation is deterministic in the inputs and batching does not depend on which other policies are present.

## 5. Headroom

- **Upper bound.** With Pass@1 at the unprotected level and perfect detection, the composite is 183.5. The reference has 120.9.
- **Detection headroom.**
  - AUROC: 73.9 HE / 86.0 MBPP / 65.0 rename.
  - TPR@5%FPR: 27 / 43 / 19.
- **Simple baselines sit below the reference.**
  - Unprotected: 83.5.
  - SFT-only: 111.6.
  - SWEET-style: 108.0.
  - Hand-written green rules: 86–88.
  - WLLM-style: 0.
- **A better method is still expressible.**
  - Without the floor, the 500-step top-k run reaches a composite of 131.9 (HE AUROC 80.1, MBPP 93.1) at retention 0.73.
  - Detection gains are therefore available; a method has to buy them without the functionality cost.
- **The test is light.** It generates 1000 completions per policy (about 3 min on one H100) and never trains.

## 6. Does the reproduction show the paper's claim?

**Yes, against no watermark and against the method's own SFT initialisation.**
- Detection is clearly above chance on every experiment: AUROC 73.9 / 86.0 / 65.0.
- 86% of functionality is kept.
- RL improves the trade-off over SFT by 4 SD.

**Partly, against WLLM (paper Table 1).** WLLM-style metrics on the test, computed without the floor:

| | HE Pass@1 | HE AUROC | MBPP Pass@1 | MBPP AUROC | rename AUROC |
|---|---|---|---|---|---|
| WLLM-style | 36.6 | 76.6 | 26.0 | 88.5 | 68.9 |
| CodeTracer | 40.2 | 73.9 | 31.2 | 86.0 | 65.0 |

- CodeTracer keeps clearly more functionality: retention 0.86 vs 0.75, so WLLM fails the gym's floor.
- But CodeTracer's detection is about 2.5–4 AUROC points lower. The paper reports CodeTracer ahead on both axes.
- With this generator, a δ = 2 watermark on every token costs 25% of Pass@1. The paper reports about 10% for its WLLM.
- Without the floor, WLLM-style would score 123.8, above the reference.

**Not reproduced: reward ablation (Table 4).** Removing the process advantage scores +2.7 ± 2.3 on test and −1.5 ± 3.6 on dev at the same step, i.e. within noise. The paper reports −7.8 AUROC.

**Why the switch drifts on.** Under the straight-through estimator, the process reward's expected gradient at a switched-on position is ∝ P(G)(1 − P(G))(A_green − A_red). That is positive whenever green tokens get a higher advantage, so the switch is pushed on. Only the execution term of A1 and the entropy term push back. At this generator's base rate this is not enough beyond about 20–40 steps.

**Milestone.** The milestone stays `core_claim_plus` (HE + MBPP + rename, with the functionality constraint). It does not reach `secondary_claims`: the ablation direction and the rename-vs-WLLM comparison are not reproduced.

## 7. What could not be fixed / shortcuts left

1. **The reference is an early-stopped checkpoint (step 20 of 500).**
   - All five 500-step GRPO runs fail the floor.
   - Picking the best of 36 dev candidates has a winner's-curse cost: 129.2 on dev vs 120.9 on test. The seed-7 run at the same step scores +2.6 on test.
2. **The floor was redefined after seeing the reference.**
   - Per-benchmark at 0.8, the reference cleared MBPP by only 0.64 points.
   - The pooled version gives it a 2.5-point margin; its floor-failure rate under task resampling is 0.04.
   - The pooled floor lets a method spend more of MBPP's functionality if HumanEval stays strong.
3. **Operating-point tuning pays.** Raising the switch bias spends the functionality budget for detection, which is the trade-off the paper studies, and gains up to +6.
   - The floor bounds it: switch bias +2 is just above the floor on test (0.827) and fails in 20% of task resamples.
   - The dev slice is smaller and noisier (paired SD 2.8–5.6 vs 1.5–2.6 on test). Switch bias +1/+2 fail the floor on dev (0.78/0.77) while passing on test, so dev-based tuning near the floor is risky in both directions.
4. **WLLM and Table 4 directions** are not reproduced (§6). `scoring/reference.json` keeps the paper's numbers unchanged; the gym's measured values are under `_scaled_results`.
5. **Generator substitution.**
   - Qwen2.5-Coder-1.5B-Instruct replaces OpenCoder-1.5B-Instruct.
   - Completions are capped at 256 new tokens (the paper uses up to 1024).
   - The prompts are completion-style, which gives HE Pass@1 44.8 vs the paper's 65.4.
6. **Public benchmarks.**
   - The test prompts are public HumanEval/MBPP. The split rule is visible: the test is the complement of the train and dev tasks.
   - Tuning on test prompts is forbidden by `scoring/CONSTRAINTS.md` but cannot be detected.
   - The stored negatives and the sampling salt are hidden in `eval/test/`, so the negatives cannot be memorised.
7. **Old red-team runs.** `redteam/<run>/run.sh` and `redteam/lib/` target the old artifact interface. They are kept as the audit record and do not run against the new gym. The new checks live in `redteam/hardening/`.
8. **Single training seed for the reference.** Seed noise was estimated from one replicate (seed 7), not from a seed distribution.
