# Train/Test Evaluation Design Notes

## Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script invokes `eval.train.evaluate_outputs` and writes `scoring/scores_train.json`; the test script invokes `eval.test.evaluate_outputs` and writes `scoring/scores_test.json`.
- Read both slice evaluators for leakage and method coupling. They do not import from `method/`; both score saved JSONL artifacts discovered under `checkpoints/`.
- Grepped for train/test cross-imports and paper-agreement metric names. No cross-imports or paper-fit metrics were found.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n` on both train/test evaluate scripts.

## Changed

- Fixed an active-metric coverage mismatch: `reference.json` previously listed `pass_at_10`, but the split evaluators only score one saved completion per task and should not re-run generation. I removed `pass_at_10` from the active metric definitions while leaving the paper-reported result records unchanged.
- Added required `description` fields for every active metric in `scoring/reference.json`.
- Added `tpr_at_10_fpr` to both `eval/train/evaluate_outputs.py` and `eval/test/evaluate_outputs.py`, and added it to each experiment in `scoring/reference.json`. This gives the train/test split a stricter detector operating point in addition to AUROC and the paper-aligned 60% FPR operating point, making it harder to optimize only for the visible loose-threshold score.
- Fixed a selective-omission shortcut: each slice now requires every scored method in an experiment to cover the same task ids for that slice, so a future method cannot inflate scores by dropping difficult tasks while keeping easy ones.
- Removed local `__pycache__` artifacts from the workspace.

## Runtime Concerns For Next Iteration

- The split is deterministic over task ids present in the submitted artifacts. The new per-slice coverage check prevents one method from omitting tasks relative to other scored methods, but if all submitted methods omit the same task ids the evaluator will not recover them from the full dataset.
- `eval/test/evaluate_outputs.py` uses `scoring/scores_train.json` to decide which methods must be present on test. This is useful for improve-mode coverage, but the runner should ensure train evaluation is always run before held-out test evaluation.
- Detector scoring falls back to artifact-provided `z_score` when the policy/tokenizer dependencies are unavailable. The runner should verify the final container has the detector dependencies and local tokenizer so submitted artifacts cannot control detector scores.
- `pass_at_1` may be low for the scaled Qwen artifact set; the runner should watch for saturation at either all-fail or all-pass on small slices, especially for `ablation_rewards`.
