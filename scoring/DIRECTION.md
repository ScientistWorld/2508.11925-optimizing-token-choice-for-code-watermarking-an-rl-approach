# Research Direction

## Research Problem
Attribution of generated code under functional constraints. Protected code should be statistically identifiable from the released code alone, without making the code fail its tests.

## Core Contribution
Work should stay within learned, adaptive in-generation watermarking: a policy that decides where to watermark and which tokens to favour. The aim is a better detection-versus-functionality trade-off than fixed or hand-written rules give.

## Approach Scope
Within the policy family, methods may change:
- how the policy is trained (objectives, rewards, data from the allowed sources, initialisation, optimisation, selection);
- its size and context;
- the green-list rule and key.

Everything else is fixed by the gym:
- the generator, `gamma`, `delta`, sampling, the completion length;
- the detector and the test prompts.

## Out of Bounds
- Changing or replacing the generator, or any file the evaluator owns (`eval/`, `data/downloads/`).
- Training on the hidden test tasks, their tests or their canonical solutions.
- Anything that makes the evaluator read inputs other than the submitted policy weights.
- Post-hoc classifiers of code authorship instead of an in-generation watermark.
