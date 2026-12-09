# Paper's Method

## Key Contribution

CodeTracer is an in-generation code watermarking framework. It learns when to apply a watermark and which vocabulary tokens to favour at each generation step. The base code LLM stays frozen; only a lightweight watermark policy is trained.

## Approach (paper level)

**Generation**
- At each next-token step, the watermark policy reads a short window of preceding tokens.
- It outputs two things:
  - a switch, which says whether to watermark this position;
  - a score for every vocabulary token.
- When the switch is on, a green list of `gamma = 0.5` of the vocabulary is formed from the policy's scores, and the generator's logits for green tokens get a bias `delta = 2` before sampling.
- The paper describes two ways to form the green list:
  - **unconstrained:** the top half of the vocabulary by policy score;
  - **constrained:** each pair of adjacent-ranked tokens contributes one green member (appendix B.2).

**Detection**
- Replay the policy on the released code alone.
- At positions where the switch is on, count how many tokens fall in their green lists.
- Compute a one-proportion z-score from that count.

**Training**
- The policy is trained with reinforcement learning while the generator stays frozen.
- The reward combines three parts:
  - whether the generated program passes its tests;
  - an outcome reward based on the detection z-score;
  - a per-token process reward that favours green tokens and penalises red ones.
- The paper's ingredients:
  - GRPO with a group-relative advantage;
  - relaxations that let gradients pass through the discrete switch and green-list decisions;
  - an optional supervised initialisation on clean code;
  - an entropy regulariser on the switch;
  - gradient clipping.

## Main Claims

- **Primary.** Learned, adaptive watermarking makes generated code easier to detect, and preserves functionality better than earlier watermarking baselines.
- **Secondary:**
  - transfer to larger code LLMs;
  - robustness to code modifications such as variable renaming;
  - low overhead;
  - both the outcome-level and the process-level reward are needed.
