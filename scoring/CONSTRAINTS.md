# Scientist Constraints

## Generator Model
Use the provided Qwen2.5-1.5B-Instruct generator for reproduced scores in this workspace. The paper used OpenCoder-1.5B-Instruct, but this environment substitutes the cached 1.5B open model for portability; switching to a larger or stronger generator would improve Pass@1 without testing the watermarking contribution.

## Evaluation Data
Use the provided HumanEval artifact for `humaneval_core`. Do not add external programming tasks to the scored split or train on the evaluation tests. The same prompts and tests must be used for protected and unprotected generations.

## Detection Inputs
The detector score for `humaneval_core` must be computed from the generated code/token sequence and the submitted detector state. It must not use the original prompt, hidden labels, execution result, or base generator logits at detection time.

## Compliance Checklist
- [ ] Generator is Qwen2.5-1.5B-Instruct for scored `humaneval_core` runs
- [ ] HumanEval prompts/tests are unchanged for scoring
- [ ] Detection does not use labels, prompts, execution outcomes, or base-model logits
- [ ] `eval/` does not import from `method/`
