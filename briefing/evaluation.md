# Evaluation

## Metrics

Functionality is measured with Pass@k on programming benchmarks: a generated solution passes if it satisfies all provided tests. The minimal reproduction reports Pass@1.

Attribution quality is measured by AUROC and true-positive rate at 60% false-positive rate from scalar detector scores assigned to protected and unprotected generated code. Higher is better for all reported metrics.

## Baselines and Targets

The paper reports unprotected generation as the functionality baseline and compares against active watermarking baselines WLLM, EXP-edit, and SWEET. The main target is to improve detection over unprotected outputs and prior watermarking systems while keeping Pass@1 close to the unprotected generator.

## Evaluation Protocol

Generate code for the benchmark prompts, save one JSONL artifact per method, then run `scripts/evaluate.sh`. Evaluation reads only these artifacts, executes benchmark tests in subprocesses, and computes detection metrics from the saved detector scores. The minimal packaged experiment uses HumanEval; the paper's full evaluation also includes MBPP and cross-language HumanEvalPack.
