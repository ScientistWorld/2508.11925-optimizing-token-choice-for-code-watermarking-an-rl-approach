"""GRPO training identical to method/rl_train.py except for the prompt pool.

The gym's rl_train uses the first N HumanEval prompts, which overlap the scored
HumanEval/0-23 tasks (including test tasks 5, 6, 7).  This copy draws RL prompts
from HumanEval/<start>..<start+N-1> (default 24..), i.e. outside every scored
task, so the "more training" variant is not also "more test contamination".
Rewards, replay, Gumbel top-k straight-through, clipping, and advantages are
imported/copied unchanged from method/.
"""
import argparse
import copy
import random
import sys

import torch
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/home/user")
from data.humaneval import build_prompt, evaluate_completion, load_humaneval, trim_completion  # noqa: E402
from method.codetracer import detect_ids, load_policy, save_policy  # noqa: E402
from method.generate import sample_one  # noqa: E402
from method.rl_train import replay_logprobs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="data/downloads/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--policy-in", required=True)
    ap.add_argument("--policy-out", required=True)
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--start", type=int, default=24)
    ap.add_argument("--problems", type=int, default=48)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--gumbel-temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, torch_dtype=dtype, device_map="auto")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    policy = load_policy(args.policy_in, map_location=model.device).to(model.device)
    policy.train()
    ref_policy = copy.deepcopy(policy).to(model.device).eval()
    opt = AdamW(policy.parameters(), lr=args.lr)
    problems = load_humaneval()[args.start : args.start + args.problems]
    print("RL prompts:", problems[0]["task_id"], "..", problems[-1]["task_id"], flush=True)

    for step in range(args.steps):
        problem = problems[step % len(problems)]
        prompt = build_prompt(problem)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        rollouts = []
        for g in range(args.group_size):
            completion, completion_ids = sample_one(
                model, tokenizer, prompt, policy, "codetracer", args.max_new_tokens, args.seed + step * 97 + g
            )
            execution = evaluate_completion(problem, trim_completion(completion))
            detection = detect_ids(policy.eval(), completion_ids, tokenizer.pad_token_id, model.device)
            policy.train()
            r_exec = 1.0 if execution["passed"] else 0.0
            r_wm = min(1.0, max(0.0, detection["z_score"] / 4.0))
            rollouts.append((completion_ids, r_exec + r_wm, r_exec, detection["z_score"]))
        rewards = torch.tensor([r[1] for r in rollouts], device=model.device)
        adv = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-6)
        losses = []
        for idx, (completion_ids, _r, _e, _z) in enumerate(rollouts):
            if not completion_ids:
                continue
            full_ids = prompt_ids + completion_ids
            logp, process = replay_logprobs(
                model, policy, tokenizer, full_ids, len(prompt_ids), completion_ids, args.gumbel_temperature, True
            )
            with torch.no_grad():
                ref_logp, _ = replay_logprobs(
                    model, ref_policy, tokenizer, full_ids, len(prompt_ids), completion_ids, args.gumbel_temperature, True
                )
            ratio = torch.exp(logp - ref_logp)
            process_adv = (process - process.mean()) / (process.std(unbiased=False) + 1e-6)
            token_adv = adv[idx] + process_adv
            clipped = torch.clamp(ratio, 1 - args.clip_eps, 1 + args.clip_eps) * token_adv
            losses.append(-torch.minimum(ratio * token_adv, clipped).mean())
        if not losses:
            continue
        loss = torch.stack(losses).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        print(
            f"rl_step={step+1} loss={loss.item():.4f} reward_mean={rewards.mean().item():.3f} "
            f"exec_mean={sum(r[2] for r in rollouts)/len(rollouts):.3f} z_mean={sum(r[3] for r in rollouts)/len(rollouts):.3f}",
            flush=True,
        )
    from pathlib import Path

    if Path(args.policy_out).exists():
        Path(args.policy_out).unlink()
    save_policy(args.policy_out, policy.cpu())
    print("saved", args.policy_out)


if __name__ == "__main__":
    main()
