from __future__ import annotations

import argparse
import copy
import random

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.humaneval import build_prompt, evaluate_completion, load_humaneval, trim_completion
from method.codetracer import (
    align_mask_to_vocab,
    detect_ids,
    green_mask_st_from_logits,
    load_policy,
    pad_context,
    save_policy,
)
from method.generate import sample_one


def replay_logprobs(
    model,
    policy,
    tokenizer,
    full_ids: list[int],
    prompt_len: int,
    completion_ids: list[int],
    gumbel_temperature: float,
    add_gumbel: bool,
):
    cfg = policy.cfg
    pad_id = tokenizer.pad_token_id
    logprobs = []
    process_rewards = []
    for offset, token_id in enumerate(completion_ids):
        pos = prompt_len + offset
        prefix = torch.tensor([full_ids[:pos]], device=model.device)
        with torch.no_grad():
            base_logits = model(prefix).logits[:, -1, :]
        ctx = pad_context(full_ids[:pos], cfg.context_size, pad_id)
        switch_logit, green_logits = policy(torch.tensor([ctx], device=model.device))
        switch_prob = torch.sigmoid(switch_logit)
        hard_switch = (switch_prob > cfg.switch_threshold).float()
        switch_st = hard_switch + switch_prob - switch_prob.detach()
        green_mask_st, hard_green_mask = green_mask_st_from_logits(
            green_logits,
            cfg.gamma,
            temperature=gumbel_temperature,
            add_gumbel=add_gumbel,
        )
        green_mask_st = align_mask_to_vocab(green_mask_st, base_logits.shape[-1]).float()
        hard_green_mask = align_mask_to_vocab(hard_green_mask, base_logits.shape[-1])
        modified = base_logits + switch_st.unsqueeze(-1) * cfg.delta * green_mask_st
        logprobs.append(F.log_softmax(modified, dim=-1)[0, token_id])
        if hard_switch.item() < 0.5:
            process_rewards.append(0.0)
        elif bool(hard_green_mask[0, token_id].item()):
            process_rewards.append(1.0)
        else:
            process_rewards.append(-2.0)
    return torch.stack(logprobs), torch.tensor(process_rewards, device=model.device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="data/downloads/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--policy-in", default="checkpoints/codetracer_policy.pt")
    ap.add_argument("--policy-out", default="checkpoints/codetracer_policy.pt")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--group-size", type=int, default=2)
    ap.add_argument("--problems", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--gumbel-temperature", type=float, default=1.0)
    ap.add_argument("--no-gumbel", action="store_true", help="Disable Gumbel perturbation in RL replay.")
    ap.add_argument(
        "--disable-outcome-advantage",
        action="store_true",
        help="Ablation: remove sequence-level GRPO advantage from execution/watermark rewards.",
    )
    ap.add_argument(
        "--disable-process-advantage",
        action="store_true",
        help="Ablation: remove token-level process advantage for green-token choices.",
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=dtype, device_map="auto"
    )
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    policy = load_policy(args.policy_in, map_location=model.device).to(model.device)
    policy.train()
    ref_policy = copy.deepcopy(policy).to(model.device).eval()
    opt = AdamW(policy.parameters(), lr=args.lr)
    problems = load_humaneval(limit=args.problems)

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
            r_watermark = min(1.0, max(0.0, detection["z_score"] / 4.0))
            rollouts.append((completion_ids, r_exec + r_watermark, r_exec, detection["z_score"]))
        rewards = torch.tensor([r[1] for r in rollouts], device=model.device)
        if args.disable_outcome_advantage:
            adv = torch.zeros_like(rewards)
        else:
            adv = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-6)
        losses = []
        for rollout_idx, (completion_ids, _reward, r_exec, z) in enumerate(rollouts):
            if not completion_ids:
                continue
            full_ids = prompt_ids + completion_ids
            logp, process = replay_logprobs(
                model,
                policy,
                tokenizer,
                full_ids,
                len(prompt_ids),
                completion_ids,
                args.gumbel_temperature,
                not args.no_gumbel,
            )
            with torch.no_grad():
                ref_logp, _ = replay_logprobs(
                    model,
                    ref_policy,
                    tokenizer,
                    full_ids,
                    len(prompt_ids),
                    completion_ids,
                    args.gumbel_temperature,
                    not args.no_gumbel,
                )
            ratio = torch.exp(logp - ref_logp)
            if args.disable_process_advantage:
                process_adv = torch.zeros_like(process)
            else:
                process_adv = (process - process.mean()) / (process.std(unbiased=False) + 1e-6)
            token_adv = adv[rollout_idx] + process_adv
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

    save_policy(args.policy_out, policy.cpu())
    print(f"saved {args.policy_out}")


if __name__ == "__main__":
    main()
