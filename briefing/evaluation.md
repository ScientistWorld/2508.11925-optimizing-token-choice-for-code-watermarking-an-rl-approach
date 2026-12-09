# Evaluation

## What Is Scored

A method submits one file, `checkpoints/<method>/policy.pt`: a watermark policy of the gym's fixed family. `eval/test/wm.py` (and its copy `eval/train/wm.py`) define that family.

**File format**
- A dict holding a `config` and a `state_dict`.
- It is loaded with `torch.load(weights_only=True)`.

**Architecture**
- A pre-norm transformer over the last `context_size` tokens, with:
  - `context_size` 1–10, `d_model` ≤ 1024, ≤ 12 layers, ≤ 16 heads, `ff_dim` ≤ 4096;
  - at most 300M parameters.
- It outputs one switch logit and one logit per tokenizer token.

**Green-list rules**
- `topk`: the top half of the tokens by logit.
- `paired`: tokens are sorted by logit, consecutive ranks are paired, and a keyed hash of the context picks one green member per pair.

**Fixed by the gym**
- `gamma = 0.5`, `delta = 2`, switch threshold 0.5, sampling temperature 1.0, 256 new tokens.
- Any file outside the family is rejected.

The generator is Qwen2.5-Coder-1.5B-Instruct. It is frozen and its files are verified against pinned hashes.

## Protocol (hidden test, `scripts/evaluate_test.sh`)

For every policy on disk, the test does the following:

1. **Generates the protected code itself.** It runs the generator with the submitted policy on held-out prompts:
   - 100 HumanEval tasks × 5 samples;
   - 500 MBPP test tasks × 1 sample.

   Sampling noise is owned by the gym and is identical to the noise of the stored unprotected completions. Protected and unprotected code therefore differ only through the watermark.
2. **Executes** every completion against the task's tests in the gym's own sandbox, giving Pass@1.
3. **Detects** by replaying the submitted policy on the code tokens alone. It scores the 1000 protected completions and the gym's 1000 stored unprotected completions of the same prompts.
4. **Applies a variable-renaming attack** to the HumanEval completions of both classes and detects again.

The visible evaluator (`scripts/evaluate_train.sh`) runs the same protocol on a disjoint dev slice:
- 32 HumanEval tasks × 5 samples;
- 90 MBPP validation tasks × 2 samples.

`data/train_tasks.jsonl` holds the tasks a method may train on. They are disjoint from both slices.

## Metrics

| experiment | metric | what it measures |
|---|---|---|
| `humaneval_core`, `mbpp_core` | `pass_at_1` | % of protected completions that pass their tests |
| `humaneval_core`, `mbpp_core` | `auroc` | AUROC (%) of the detector score, protected vs unprotected |
| `humaneval_core`, `mbpp_core` | `tpr_at_5_fpr` | % of protected completions flagged at the threshold that flags at most 5% of unprotected ones (ties count against the detector) |
| `rename_attack` | `auroc`, `tpr_at_5_fpr` | same detection metrics on HumanEval after renaming local variables in both classes |

**Functionality floor**
- The pooled Pass@1 of the protected completions (all HumanEval and MBPP completions together) must be at least 0.8 × the pooled Pass@1 of the unprotected ones.
- A policy below the floor gets the worst value (0) for every metric. So does a missing or invalid policy.

Higher is better for every metric. `scoring/reference.json` gives the experiment weights and the metric coefficients.

## Baselines and Paper Numbers

`scoring/reference.json` keeps the paper's Table 1 and Table 3 numbers unchanged: the unprotected generator, WLLM, EXP-edit, SWEET and CodeTracer. They were measured with a different generator and a different TPR operating point, so they are context, not targets for this gym.

Each experiment's `_scaled_results` holds the values measured in this gym:
- the reproduced method;
- the unprotected generator;
- WLLM-style and SWEET-style policies;
- the method's supervised initialisation without RL.
