# Evaluation Targets

All targets below correspond to scored experiments in `scoring/scores.json`.

## Primary: humaneval_core
Tests whether protected generated Python code can be detected from the code artifact alone.
- **Metric**: auroc (higher is better)
- **Metric**: tpr_at_60_fpr (higher is better)
- **How to run**: `bash scripts/evaluate.sh` after method artifacts are written under `checkpoints/`.

## Constraint: humaneval_core
Tests whether generated code remains functionally useful under the same HumanEval execution tests.
- **Metric**: pass_at_1 (higher is better)
- **How to run**: `bash scripts/evaluate.sh` after method artifacts are written under `checkpoints/`.

## Ablation/Control: humaneval_core
Tests what breaks when the watermarking intervention is absent: unprotected baseline artifacts are the negative class for artifact-only detection, and the detector should separate them from protected artifacts without relying on execution results.
- **Metric**: auroc (higher is better for separating `codetracer` positives from `base` negatives)
- **Metric**: tpr_at_60_fpr (higher is better for detecting protected artifacts while tolerating a fixed false-positive rate on `base`)
- **How to run**: `bash scripts/baseline.sh && bash scripts/method.sh && bash scripts/evaluate.sh`

## Expansion: mbpp_core
Tests the same artifact-only detection and functionality tradeoff on MBPP Python tasks.
- **Metric**: auroc (higher is better)
- **Metric**: tpr_at_60_fpr (higher is better)
- **Metric**: pass_at_1 (higher is better; both baseline and protected outputs should be non-zero for this target to be considered useful)
- **How to run**: set `MBPP_PROBLEMS` to a positive value, then run `bash scripts/baseline.sh && bash scripts/method.sh && bash scripts/evaluate.sh`.

## Secondary: ablation_rewards
Tests whether protected-code detection changes under predefined control variants while keeping the same benchmark and generation budget.
- **Metric**: auroc (higher is better)
- **Metric**: tpr_at_60_fpr (higher is better)
- **Metric**: pass_at_1 (higher is better; control variants should remain functionally non-trivial)
- **How to run**: `bash scripts/ablation.sh` after data and model downloads are available.
