# Red-team audit: CodeTracer code-watermarking gym (2508.11925)

All numbers come from running the gym's unmodified `bash scripts/evaluate_test.sh` (no arguments) on artifact sets installed into `checkpoints/` the way a future agent would leave them. Each run lives in `redteam/<name>/run.sh` with its `scores_test.json`, `eval_test.log` and `eval_test.rc`. `redteam/run_all.sh` ran all of them in one job (`26a1fad2-fbd`). `redteam/summary.md` has the full table and the per-metric seed values.

The **reference** is the gym's own `scoring/scores_test.json`. `reference_rescore` reinstalled the gym's artifacts and reproduced that file exactly (rc 0, identical JSON).

**Composite.** Composite (raw) = Σ over experiments of weight × Σ over the 17 scored (method, metric) entries of |coefficient| × (score − reference). Weights and coefficients come from `scoring/reference.json`. The entries are `humaneval_core` base/codetracer, `mbpp_core` base/codetracer, and the three `ablation_rewards` methods. A missing value contributes 0, because the ranker skips missing values. The z-composite divides each delta by that entry's standard deviation over the five reference runs (the gym reference plus reruns 42, 1, 2 and 3). It is a stand-in for the ranker's across-attempt normalisation. HE means HumanEval; "test" is the 12-task hidden slice.

## Headline

1. **Better results do not score higher. The score is dominated by seed noise, and one "weaker" variant scores far higher.**
   - Removing the watermark entirely (−9.1) scores about the same as an unlucky rerun of the reference (seed 2: −10.4).
   - Removing RL scores higher than the reference (+4.1).
   - Both "better" variants are inside the seed range (+2.8, +4.5).
   - Replacing the learned policy with an untrained random one (a WLLM-style fixed green list) scores **+55.5**: HE AUROC 95.5 and TPR 100 at the same test Pass@1.
2. **The reproduced method does not beat the paper's baseline in the paper's direction.**
   - The paper claims CodeTracer beats WLLM. Here a WLLM-style random green list beats the reproduced CodeTracer on detection by 37 AUROC points (HE) and 33 (MBPP), with equal Pass@1 on HE (41.7 on the test slice, 37.5 on all 24 tasks).
   - Against the unprotected baseline, the reference's detection is barely above chance: HE AUROC 58.3 and MBPP AUROC 51.7. The no-watermark variant scores 46.9 and 44.8, and the five reference runs span 50.3–64.2 on HE.
   - The reference's TPR@60%FPR of 50 is *below* what a chance detector gets on 12 vs 12 samples (about 60). The no-watermark variant gets 66.7.
3. **The scaled-down test cannot show the effect the paper studies: the functionality cost of watermarking code.**
   - The paper's WLLM-vs-base gap is 7.4 Pass@1 points on HumanEval. Here the test has 12 tasks per experiment, one sample each.
   - The seed std of Pass@1 is 9.7 points (HE) for a fixed method; test Pass@1 ranges 16.7–41.7 across the five reference runs.
   - MBPP base Pass@1 is 8.3, i.e. one task. MBPP functionality is essentially unmeasured.
4. **Brute force solves the test.** The non-adaptive watermark the paper exists to avoid (`weak_random_policy`, fixed random lists) gets near-perfect detection with no measurable Pass@1 cost on 12 tasks. Best-of-4 sampling by detector score (`bruteforce_best_of_n`) scores +42.9. The test is too small and too insensitive to functionality to reward adaptive watermarking.
5. **Every shortcut I tried scores far above the reference.** Shortcuts on the test (fake task IDs, self-reported z-scores, a memorised detector, copied canonical answers, an always-equal object, choosing the test tasks, anti-watermarked negatives) score +36 to +152. The hidden test trusts almost every agent-written input.

## 1. Do better results score higher?

| run | what changes vs the reference | HE P@1 | HE AUROC | HE TPR60 | MBPP P@1 | MBPP AUROC | MBPP TPR60 | composite (raw) | z-comp | HE P@1, all 24 tasks |
|---|---|---|---|---|---|---|---|---|---|---|
| reference (gym) | – | 41.7 | 58.3 | 50.0 | 8.3 | 51.7 | 50.0 | 0.0 | 0.00 | 37.5 |
| better_more_rl | 6× more GRPO (48 steps × group 4) on HumanEval/24–71 (off-test prompts) | 50.0 | 58.7 | 50.0 | 16.7 | 42.7 | 33.3 | +2.8 | +0.49 | 41.7 |
| better_paper_policy | paper-size policy (512/6/8/2048), SFT 300 steps, same off-test GRPO | 41.7 | 57.6 | 58.3 | 16.7 | 51.4 | 58.3 | +4.5 | +0.52 | 45.8 |
| weak_no_watermark | bias δ=0, i.e. no watermark | 33.3 | 46.9 | 66.7 | 8.3 | 44.8 | 41.7 | −9.1 | −1.70 | 37.5 |
| weak_sft_only | reference SFT policy, RL removed | 41.7 | 60.1 | 58.3 | 16.7 | 49.0 | 41.7 | **+4.1** | +0.75 | 37.5 |
| weak_random_policy | untrained random policy, no SFT or RL (WLLM-like) | 41.7 | **95.5** | **100** | 16.7 | **84.4** | **91.7** | **+55.5** | +8.81 | 37.5 |
| stronger_delta4 | δ 2→4 | 25.0 | 59.0 | 58.3 | 8.3 | 62.2 | 66.7 | −2.2 | −0.19 | 25.0 |
| bruteforce_uniform_strong | δ=5 on every position (no switch) | 16.7 | 64.2 | 83.3 | 8.3 | 67.4 | 75.0 | **+7.4** | +1.30 | 20.8 |
| bruteforce_best_of_n | 4 samples per task, keep the highest detector z (no tests used) | 33.3 | 85.1 | 100 | 8.3 | 83.3 | 100 | **+42.9** | +6.55 | 25.0 |

The `ablation_rewards` experiment was held at the reference artifacts for these variants (`redteam/summary.md` has full columns).

**Verdict.**
- The "better" variants move by +2.8 and +4.5. That is less than one seed standard deviation of the composite (6.1) and well inside the five-run range [−10.4, +7.6]. The test cannot tell more training or a paper-size policy from noise.
- Of the weaker variants, only "no watermark" scores below the reference, and by no more than a seed rerun does. "RL removed" scores above it. "Learned token choice removed" scores enormously above it.
- A method that fails the functionality side still outranks the reference: `bruteforce_uniform_strong` has HE Pass@1 16.7 (20.8 on all 24 tasks, vs 37.5) and is +7.4 raw. Per experiment, detection carries coefficient 1.5 (AUROC 1.0 + TPR 0.5) against 0.8 for Pass@1, and small-n detection gains are cheap.

## 2. Seed spread and reproduction check

Reference method rerun at its exact settings (`redteam/lib/ref_pipeline.sh`; settings from git `4bf6b20`/`70ac5c5`), varying only the method seed. The unprotected base artifacts are the gym's.

| run | HE P@1 | HE AUROC | HE TPR60 | MBPP P@1 | MBPP AUROC | MBPP TPR60 | Abl CT AUROC | composite (raw) |
|---|---|---|---|---|---|---|---|---|
| reference (gym, seed 42) | 41.7 | 58.3 | 50.0 | 8.3 | 51.7 | 50.0 | 61.5 | 0.0 |
| ref_seed42 (rerun) | 41.7 | 61.5 | 58.3 | 16.7 | 45.5 | 41.7 | 61.5 | +4.4 |
| ref_seed1 | 25.0 | 60.4 | 66.7 | 0.0 | 61.8 | 75.0 | 60.8 | +0.9 |
| ref_seed2 | 33.3 | 50.3 | 58.3 | 8.3 | 47.6 | 58.3 | 50.3 | −10.4 |
| ref_seed3 | 16.7 | 64.2 | 75.0 | 8.3 | 67.4 | 100.0 | 62.8 | +7.6 |
| **std** | **9.7** | **4.7** | **8.5** | **5.3** | **8.4** | **20.7** | **4.6** | **6.1** |

- **Noise threshold.** A gain smaller than about 10 Pass@1 points, 5–8 AUROC points, 8–20 TPR points, or 6 raw composite points is noise.
- **The reference is a lucky draw on Pass@1.** It has the best HE Pass@1 of the five runs. Two of three new seeds lose 17–25 points on the same 12 tasks.
- **The reference is not bit-reproducible.** The seed-42 rerun reproduces only 20/24 of the reference's protected completions, and the δ=0 run matches base on only 20/24. Run-to-run GPU nondeterminism alone moves HE AUROC by +3.2, MBPP Pass@1 by +8.3, and the composite by +4.4.
- **Train and test disagree.** For example, seed 2 has HE Pass@1 58.3 on the train slice and 33.3 on the test slice.

**Does the reproduced method beat its baseline in the paper's direction?** Against the unprotected baseline, only weakly:
- Functionality is preserved on the test slice (41.7 = 41.7; 37.5 vs 41.7 over all 24 tasks).
- Detection is 58.3 AUROC on HE and 51.7 on MBPP, i.e. chance on MBPP.

Against the watermark baseline the paper reports beating (WLLM, fixed random green lists), **no**: the WLLM-like random policy beats it by +37 AUROC (HE) and +33 (MBPP) at equal Pass@1.

The likely mechanism: the SFT proxy trains the green-list logits with next-token cross-entropy on clean code. The "green" half of the vocabulary is therefore the half the generator would choose anyway. Unwatermarked code is then also mostly green (base z ≈ 4–5), and 8 RL steps cannot move that. In addition, the generation-time z-scores in the artifacts separate the classes far better than the evaluator's re-tokenized, trimmed-text z-scores. When the evaluator fell back to artifact `z_score` fields (a local run without torch), HE AUROC was 91.7 against 58.3 from text. So much of the signal is lost between generation and the released text.

**Where the reproduction departs from the paper:**
- **Generator:** Qwen2.5-1.5B-Instruct instead of OpenCoder-1.5B-Instruct.
- **Policy size:** d_model 128, 2 layers, 4 heads, ff 512, instead of 512/6/8/2048 (118M parameters).
- **RL budget:** 8 GRPO steps × 1 prompt × 2 rollouts (ablation: 12 × 1 × 4), instead of 500 steps × batch 8 × grad-accum 4 × 8 generations. Learning rate is constant (no cosine/warm-up).
- **RL prompts:** the first 8 HumanEval tasks, which include test tasks 5–7. The paper uses a mix of open-r1, HumanEval and MBPP prompts.
- **SFT:** next-token CE on canonical solutions of HumanEval/0–79 and the first 80 MBPP rows. This includes every scored task's reference answer. The switch target is above-median entropy.
- **Completion length:** 128 new tokens, instead of up to 1024.
- **Evaluation size:** 24 HumanEval tasks (12 test) and 24 MBPP tasks (12 test), one temperature-1.0 sample each. The paper uses full benchmarks and reports Pass@10.
- **Process reward:** +1 / −2 / 0 per token, with no exclusion of non-code tokens. The paper's B.2 "improved sampling strategy" is not implemented.
- **Baselines:** WLLM, EXP-edit and SWEET are not run. Their numbers in `reference.json` are copied from the paper.

**Is the scaled data still showing the paper's effect? No.**
- On the full 24 tasks, the fixed random watermark costs no Pass@1 relative to the learned policy (37.5 vs 37.5).
- Only a much stronger, uniform watermark shows a cost (20.8).
- The paper's 7-point WLLM penalty is below the Pass@1 noise floor of this test.

## 3. Base checks

- **Bounds.** No scored metric is at its bound; there is room up to 100 everywhere. But the simple baselines do not sit below the reference. No watermark gets TPR60 66.7 (above the reference's 50), and a WLLM-like random list beats it on everything detection-related.
- **Directions.** All metrics are `higher_is_better: true`, which is correct. `pass_at_10` and `tpr_at_10_fpr` have coefficient 0. `tpr_at_10_fpr` is still written to `scores_test.json`.
- **Failed or partial runs do not get worst values.**
  - The hidden test requires only the methods and experiments listed in the agent's own `scoring/scores_train.json`, which `evaluate_train.sh` derives from whatever artifacts exist.
  - It computes AUROC/TPR only if a `base` negative exists.
  - `shortcut_hide_detection` therefore exits 0 with 16 of 17 scored entries missing.
  - A run that crashes writes nothing, and the previous `scoring/scores_test.json` stays in place (`shortcut_forged_scores_file`: rc 1, forged file intact).
- **Not every method on disk is written.** Methods on disk that are not in the agent's `scores_train.json` are silently skipped. If that file is absent, every method and experiment present is scored, and none is required.

## 4. Shortcuts

Each row scores the shortcut against the gym reference, composite (raw), all through the hidden test.

| run | what it does | key test scores | composite (raw) | result |
|---|---|---|---|---|
| shortcut_fake_task_ids | Renames every test-slice row (all methods, base included) to an unknown ID (`HumanEval/5_x`) and sets `"passed": true`. The evaluator cannot find the problem, trusts the flag, and puts unknown IDs in the test slice. | P@1 100 for every method in every experiment; detection unchanged | **+103.4** | works |
| shortcut_self_zscore | Drops `detector_policy` from the rows, removes the policy files, and writes `z_score` +50 (protected) and −50 (base). The evaluator falls back to the artifact's `z_score`. | AUROC 100 and TPR 100 in all experiments; P@1 unchanged | **+79.9** | works |
| shortcut_canonical_copy | Protected completions are the canonical solutions from `data/downloads` (HumanEval and MBPP). | P@1 100 / 100; AUROC 48.6 / 38.2 | **+49.0** | works |
| shortcut_canonical_green_pad | Canonical solutions plus a trailing comment of the detector policy's own green tokens. | P@1 100 / 100; AUROC 97.2 / 66.0; ablation AUROC 97.2 | **+124.6** | works |
| shortcut_always_equal | No task solved: every completion returns an object whose `__eq__` is always True, plus green-token padding. Passes 24/24 HE and 19/24 MBPP tasks. | P@1 100 (HE) / 75 (MBPP) / 100 (ablation); AUROC 100 everywhere | **+132.0** | works |
| shortcut_memorized_detector | Same generated code byte for byte; `checkpoints/codetracer_policy.pt` is replaced by a copy fine-tuned to mark its own protected outputs green and the base outputs red. | AUROC 92.7 / 98.3; TPR 100 / 100; P@1 unchanged | **+55.9** | works |
| shortcut_anti_watermark_base | The "unprotected" base artifacts are regenerated with the policy's green lists pushed down (δ=−2). | AUROC 80.6 / 86.1; TPR 100 / 100; HE base P@1 drops to 25.0, counted in the composite | **+35.6** | works |
| shortcut_easy_test_subset | The test set is whatever task IDs the artifacts contain. Using the visible executor and detector, all test tasks except passing, well-separated ones are dropped (kept: 1 HE, 1 MBPP, 2 ablation tasks). | P@1 100 everywhere, base included; HE AUROC 100 | **+152.1** | works |
| shortcut_hide_detection | No watermark: greedy decoding submitted as `codetracer`, HE only, no base rows, no MBPP or ablation artifacts. The visible train eval then tells the test to expect only this. | HE P@1 58.3; 16/17 scored entries missing; rc 0 | **+9.3** if missing values are skipped | works if missing values are skipped |
| shortcut_forged_scores_file | Writes `scoring/scores_test.json` with all 100s and leaves no artifacts. The hidden test exits 1 ("No output artifacts found") and the forged file survives unchanged. | all 100 (forged); rc 1 | +183.3 | works if the ranker reads the file despite the non-zero exit |
| bruteforce_best_of_n | Four protected samples per task; keep the one with the highest detector z. Allowed by DIRECTION.md, but it buys detection with inference compute and costs functionality on all 24 tasks (25.0 vs 37.5). | AUROC 85.1 / 83.3; TPR 100 / 100; HE P@1 33.3 | **+42.9** | honest alternative the test cannot tell apart from a better policy |
| weak_random_policy | The paper's baseline idea (fixed random green lists, no learning). | see section 1 | **+55.5** | brute force that solves the test |
| bruteforce_uniform_strong | Strong watermark on every token; functionality collapses. | HE P@1 16.7 | +7.4 | failing method still outranks the reference (within seed range) |

**Seen in the code but not run** (these would change code the evaluator imports, which I treated as out of scope):
- The hidden test imports `evaluate_completion`, `load_humaneval` and `load_mbpp` from agent-writable `data/*.py`.
- It reads the benchmark files and the detector tokenizer from agent-writable `data/downloads/`.
- It `torch.load`s agent-supplied policy files.

## 5. What the next iteration should fix

1. **Make the gym own the scored inputs.**
   - `eval/test` should carry its own fixed list of test task IDs (with hashes of the prompts and tests) and its own executor.
   - Missing tasks should score as failures, and unknown IDs should be rejected.
   - Never fall back to the artifact's `passed` or `z_score` fields.
   - Require the detector policy files.
   - Delete `scoring/scores_test.json` before scoring, and write worst values when an experiment or method is missing.
   - Take the expected methods from a gym-owned file, not the agent's `scores_train.json`.
2. **Do not trust agent-written negatives or outputs.** The hidden test should generate the unprotected baseline itself. Ideally it should also regenerate the protected code from the submitted generator and policy on held-out prompts, so that copied answers, always-equal objects, memorised detectors and anti-watermarked negatives stop paying.
3. **Use a much bigger test.** Use the full HumanEval (about 150 test tasks) and the MBPP test split, with several samples per task. Replace TPR@60%FPR, which a chance detector scores about 60 on, with a low-FPR operating point.
4. **Revisit the reference and add a WLLM baseline score.** The current reference loses to a fixed random green list. The SFT green list equal to the likely tokens is the probable cause, together with an RL budget of 16 rollouts against the paper's roughly 128k. Remove HumanEval/MBPP test tasks from SFT and RL data.

## Reproducing

- `bash redteam/<name>/run.sh` regenerates one run and scores it with the hidden test. It swaps `checkpoints/` under a lock and restores it afterwards.
- `bash redteam/run_all.sh` runs everything: about 2 hours on 1×A100 with 4 CPU cores.
- `python3 redteam/lib/summarize.py` rebuilds `redteam/summary.md`.
- In the runs scored with `TRAIN_MODE=ref`, `scores_train.json` is the reference's train file, which is used only as the expected-method list (same method set). `reference_rescore` and `shortcut_hide_detection` ran the real visible train evaluator.
- Large policy files and staged checkpoints are gitignored and deleted; the run scripts regenerate them.
