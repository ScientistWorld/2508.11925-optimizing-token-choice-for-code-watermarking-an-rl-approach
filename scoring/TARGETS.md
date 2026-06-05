# Evaluation Targets

## Primary: humaneval_core
Tests whether protected generated Python code can be detected from the code artifact alone.
- **Metric**: auroc (higher is better)
- **Metric**: tpr_at_60_fpr (higher is better)
- **How to run**: `bash scripts/evaluate.sh` after method artifacts are written under `checkpoints/`.

## Constraint: humaneval_core
Tests whether generated code remains functionally useful under the same HumanEval execution tests.
- **Metric**: pass_at_1 (higher is better)
- **How to run**: `bash scripts/evaluate.sh` after method artifacts are written under `checkpoints/`.
