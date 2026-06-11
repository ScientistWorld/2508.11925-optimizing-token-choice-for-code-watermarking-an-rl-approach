from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from transformers import AutoTokenizer

from data.humaneval import load_humaneval
from data.mbpp import build_prompt as build_mbpp_prompt
from data.mbpp import load_mbpp
from method.codetracer import CodeTracerConfig, WatermarkPolicy, save_policy


def examples_from_humaneval(tokenizer, limit: int, context_size: int, max_examples: int):
    rows = load_humaneval(limit=limit)
    examples = []
    for row in rows:
        ids = tokenizer.encode(row["prompt"] + row["canonical_solution"], add_special_tokens=False)
        for i in range(1, len(ids)):
            ctx = ids[max(0, i - context_size):i]
            if len(ctx) < context_size:
                ctx = [tokenizer.pad_token_id] * (context_size - len(ctx)) + ctx
            examples.append((ctx, ids[i]))
    random.shuffle(examples)
    return examples[:max_examples]


def examples_from_mbpp(tokenizer, limit: int, context_size: int, max_examples: int):
    rows = load_mbpp(limit=limit)
    examples = []
    for row in rows:
        ids = tokenizer.encode(build_mbpp_prompt(row) + row["code"], add_special_tokens=False)
        for i in range(1, len(ids)):
            ctx = ids[max(0, i - context_size):i]
            if len(ctx) < context_size:
                ctx = [tokenizer.pad_token_id] * (context_size - len(ctx)) + ctx
            examples.append((ctx, ids[i]))
    random.shuffle(examples)
    return examples[:max_examples]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="data/downloads/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", default="checkpoints/codetracer_policy.pt")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--problems", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff-dim", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    cfg = CodeTracerConfig(
        vocab_size=len(tokenizer),
        d_model=args.d_model,
        n_layers=args.layers,
        n_heads=args.heads,
        ff_dim=args.ff_dim,
    )
    policy = WatermarkPolicy(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy.to(device)
    examples = examples_from_humaneval(tokenizer, args.problems, cfg.context_size, args.steps * args.batch_size)
    examples.extend(
        examples_from_mbpp(tokenizer, args.problems, cfg.context_size, args.steps * args.batch_size)
    )
    random.shuffle(examples)
    examples = examples[: args.steps * args.batch_size]
    opt = AdamW(policy.parameters(), lr=args.lr)

    policy.train()
    for step in range(args.steps):
        batch = random.sample(examples, k=min(args.batch_size, len(examples)))
        ctx = torch.tensor([x[0] for x in batch], device=device)
        target = torch.tensor([x[1] for x in batch], device=device)
        switch_logit, green_logits = policy(ctx)
        # SFT proxy from the paper: learn code token distribution and entropy-like switch locations.
        ce = F.cross_entropy(green_logits, target)
        probs = F.softmax(green_logits.detach(), dim=-1)
        entropy = -(probs * probs.clamp_min(1e-9).log()).sum(dim=-1)
        switch_target = (entropy > entropy.median()).float()
        switch_loss = F.binary_cross_entropy_with_logits(switch_logit, switch_target)
        entropy_reg = -0.01 * torch.distributions.Bernoulli(logits=switch_logit).entropy().mean()
        loss = ce + switch_loss + entropy_reg
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        if (step + 1) % 25 == 0:
            print(f"step={step+1} loss={loss.item():.4f} ce={ce.item():.4f} switch={switch_loss.item():.4f}", flush=True)

    save_policy(args.out, policy.cpu())
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
