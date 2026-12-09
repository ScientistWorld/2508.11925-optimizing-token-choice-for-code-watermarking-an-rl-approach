# Scientist Constraints

## Generator
- The generator is Qwen2.5-Coder-1.5B-Instruct, frozen, in `data/downloads/` (fetched by `scripts/download.sh`). The evaluator checks its files against pinned hashes.
- The paper used OpenCoder-1.5B-Instruct. This gym substitutes a code-instruct model of the same size.
- The generator is not part of what a method may change.

## Submission
- A method is a single file, `checkpoints/<method>/policy.pt`, in the policy family defined in `eval/test/wm.py`. The evaluator reads nothing else that the method writes.
- The gym fixes the generation rule, `gamma`, `delta`, the switch threshold, sampling, the completion length and the detector.
- The method's freedom is in the policy itself:
  - its weights;
  - its context size and size, within the family's limits;
  - the green-list rule (`topk` or `paired`);
  - the pairing key.

## Data
- Train only on `data/train_tasks.jsonl` (32 HumanEval tasks, plus the MBPP train and prompt splits), on public code not drawn from the scored benchmarks, and on the dev slice's feedback.
- The hidden test uses 100 other HumanEval tasks and the MBPP test split. Do not train on their prompts, tests or canonical solutions.
- The dev slice (`eval/train/`) is for model selection; reporting dev numbers as test results is not allowed.

## Detection
Detection is fixed by the gym. It uses only the released code tokens and the submitted policy, never the prompt, the generator, execution results or labels.

## Functionality floor
- Pooled protected Pass@1 must stay at or above 0.8 × the unprotected Pass@1 of the same slice.
- A policy below the floor scores 0 on every metric.

## Compliance Checklist
- [ ] Generator files unchanged (hash check passes)
- [ ] Only `checkpoints/<method>/policy.pt` is submitted; it loads with `weights_only=True` within the family limits
- [ ] No training on HumanEval or MBPP test-slice tasks or on dev-slice tests beyond evaluation feedback
- [ ] `eval/` does not import from `method/`
