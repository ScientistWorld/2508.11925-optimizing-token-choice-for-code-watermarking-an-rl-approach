# Evaluation Targets

Every target below has an entry in `scoring/scores.json`, `scoring/scores_train.json` (dev slice) and `scoring/scores_test.json` (hidden test slice). Higher is better for every metric.

How to run:
1. Install a policy as `checkpoints/<method>/policy.pt`.
2. Run `bash scripts/evaluate.sh` or `bash scripts/evaluate_train.sh` for the dev slice.
3. Run `bash scripts/evaluate_test.sh` for the hidden test.

`scripts/method.sh` reproduces the reference policy. `scripts/baseline.sh` and `scripts/ablation.sh` reproduce the baselines and the reward ablation.

## Primary: humaneval_core (benefit)
Detection of protected HumanEval code from the code alone.
- **Metric**: `auroc` (primary, coefficient 1.0)
- **Metric**: `tpr_at_5_fpr` (coefficient 0.5)

## Constraint: humaneval_core and mbpp_core (functionality)
Protected code must keep working.
- **Metric**: `pass_at_1` (coefficient 1.0 in each experiment)
- **Hard constraint**:
  - The pooled protected Pass@1 over all HumanEval and MBPP test completions must be ≥ 0.8 × the pooled unprotected Pass@1.
  - Otherwise every metric of the method is 0.
  - The unprotected Pass@1 is written to `_info` in the score files (test slice: HumanEval 44.8, MBPP 38.2, pooled 41.5).

## Secondary: mbpp_core (benefit)
The same detection target on MBPP.
- **Metric**: `auroc` (coefficient 1.0)
- **Metric**: `tpr_at_5_fpr` (coefficient 0.5)

## Robustness: rename_attack
Detection after a variable-renaming attack on both classes (HumanEval).
- **Metric**: `auroc` (coefficient 1.0)
- **Metric**: `tpr_at_5_fpr` (coefficient 0.5)

## Weights and the reference
- Experiment weights: `humaneval_core` 0.45, `mbpp_core` 0.35, `rename_attack` 0.2.
- `pass_at_10` and `tpr_paper` in `reference.json` are paper-only values (coefficient 0).
- The reference reproduction scores the following on the hidden test:

| experiment | Pass@1 | AUROC | TPR@5%FPR |
|---|---|---|---|
| `humaneval_core` | 40.2 | 73.9 | 27.0 |
| `mbpp_core` | 31.2 | 86.0 | 43.0 |
| `rename_attack` | – | 65.0 | 19.4 |

- Its pooled functionality retention is 0.86.
- The unprotected generator scores AUROC 50 and TPR 0 by construction.
