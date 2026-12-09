# Experiment Overview

Every experiment is computed by the gym from code that the gym generates itself with the submitted watermark policy. Each protected completion is compared with an unprotected completion of the same prompt, made with the same sampling noise.

## humaneval_core
**Question.** On Python function-completion tasks, can protected code be told apart from unprotected code using the code alone, while still passing the tasks' tests?

**Metrics.**
- Pass@1 is the functionality side.
- AUROC and TPR at 5% FPR are the attribution side.

**Data.** 100 held-out HumanEval tasks with 5 samples each, so per-task difficulty is averaged over several draws.

## mbpp_core
**Question.** The same trade-off on a second benchmark, where the model writes the whole function from a short description and one example test.

**Data.** 500 MBPP test tasks, one sample each. Many of these programs are short, so this checks that the protection still works when there are few tokens to carry it.

## rename_attack
**Question.** Does the attribution signal survive a cheap edit that preserves semantics?

**Setup.** Every local variable in the HumanEval completions, protected and unprotected, is renamed consistently before detection.

**Why it matters.** A signal that lives only in identifier choices disappears here.

## Functionality constraint (all experiments)
- Pooled over all HumanEval and MBPP completions, the protected code must keep at least 80% of the unprotected Pass@1.
- A method that breaks more code than that scores zero everywhere, however detectable its output is.
- This is what makes the problem a trade-off rather than a race to bias every token.
