"""SFT initialisation of the watermark policy (paper App. B.1).

"Since watermarked code is unavailable for direct supervision, we instead use
entropy and next-token prediction of clean code as a proxy": the switch head
w_phi learns to predict whether the frozen generator's next-token entropy at a
position exceeds a threshold, and l_phi learns next-token prediction on clean
code. Clean code = canonical solutions of the training tasks plus unprotected
generator samples on the training prompts (the generator's own code
distribution). Only data/train_tasks.jsonl is used.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from data.tasks import load_train_tasks
from method.policy import PolicyConfig, WatermarkPolicy, generate, load_generator, save_policy, seed_for, trim

SFT_SALT = 0x5F7DA7A1


def log(msg: str) -> None:
    print(f"[sft {time.strftime('%H:%M:%S')}] {msg}", flush=True)


@torch.no_grad()
def entropy_labels(model, tokenizer, seqs: list[tuple[list[int], list[int]]], device, batch: int = 16):
    """Generator entropy (nats) at every code position of (prompt_ids, code_ids) pairs."""
    out = []
    pad = tokenizer.pad_token_id
    for b0 in range(0, len(seqs), batch):
        chunk = seqs[b0:b0 + batch]
        full = [p + c for p, c in chunk]
        L = max(len(f) for f in full)
        ids = torch.full((len(full), L), pad, dtype=torch.long)
        attn = torch.zeros((len(full), L), dtype=torch.long)
        for r, f in enumerate(full):
            ids[r, L - len(f):] = torch.tensor(f)
            attn[r, L - len(f):] = 1
        ids, attn = ids.to(device), attn.to(device)
        pos = (attn.cumsum(-1) - 1).clamp(min=0)
        hidden = model.model(input_ids=ids, attention_mask=attn, position_ids=pos).last_hidden_state
        for r, (p, c) in enumerate(chunk):
            if not c:
                out.append([])
                continue
            start = L - len(p) - len(c) + len(p) - 1
            h = hidden[r, start:start + len(c)]
            logits = model.lm_head(h).float()[:, : len(tokenizer)]
            logp = torch.log_softmax(logits, dim=-1)
            out.append((-(logp.exp() * logp).sum(-1)).tolist())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="data/downloads/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-cache", default="checkpoints/_work/sft_data.pt")
    ap.add_argument("--samples-per-prompt", type=int, default=4)
    ap.add_argument("--entropy-threshold", type=float, default=0.9)
    ap.add_argument("--context-size", type=int, default=2)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--ff-dim", type=int, default=2048)
    ap.add_argument("--green-rule", choices=["topk", "paired"], default="paired")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--limit-tasks", type=int, default=0, help="debug: use only the first N tasks")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    tasks = load_train_tasks()
    if args.limit_tasks:
        tasks = tasks[: args.limit_tasks]
    cache = Path(args.data_cache)
    if cache.exists():
        data = torch.load(cache, weights_only=True)
        log(f"loaded cached SFT data {cache}")
    else:
        model, tok = load_generator(args.model, device)
        seqs = []
        for t in tasks:
            seqs.append((tok.encode(t["prompt"], add_special_tokens=False), tok.encode(t["canonical"], add_special_tokens=False)))
        prompts, kinds, seeds = [], [], []
        for ti, t in enumerate(tasks):
            for s in range(args.samples_per_prompt):
                prompts.append(t["prompt"])
                kinds.append(t["kind"])
                seeds.append(seed_for(SFT_SALT, ti, s))
        t0 = time.time()
        gens = generate(model, tok, prompts, kinds, seeds, policy=None, batch_size=64)
        log(f"generated {len(gens)} clean samples in {time.time() - t0:.0f}s")
        for g, kind in zip(gens, kinds):
            seqs.append((g["prompt_ids"], tok.encode(trim(g["text"], kind), add_special_tokens=False)))
        ents = entropy_labels(model, tok, seqs, device)
        data = {"prompt": [s[0] for s in seqs], "code": [s[1] for s in seqs], "entropy": ents}
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(data, cache)
        del model
        torch.cuda.empty_cache()
    pad_id = 151643
    c = args.context_size
    ctxs, targets, labels = [], [], []
    for p, code, ent in zip(data["prompt"], data["code"], data["entropy"]):
        full = [pad_id] * c + list(p) + list(code)
        off = c + len(p)
        for j, tokid in enumerate(code):
            ctxs.append(full[off + j - c: off + j])
            targets.append(tokid)
            labels.append(1.0 if ent[j] > args.entropy_threshold else 0.0)
    n = len(targets)
    frac_on = sum(labels) / max(1, n)
    log(f"{n} code positions; fraction above entropy threshold {args.entropy_threshold}: {frac_on:.3f}")
    ctx_t = torch.tensor(ctxs, dtype=torch.long)
    tgt_t = torch.tensor(targets, dtype=torch.long)
    lab_t = torch.tensor(labels, dtype=torch.float32)

    cfg = PolicyConfig(context_size=c, d_model=args.d_model, n_layers=args.layers, n_heads=args.heads,
                       ff_dim=args.ff_dim, green_rule=args.green_rule)
    policy = WatermarkPolicy(cfg).to(device)
    policy.train()
    steps = max(1, int(math.ceil(args.epochs * n / args.batch_size)))
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=0.01)
    warm = max(1, int(0.03 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    )
    gen = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(n, generator=gen)
    ptr = 0
    for step in range(steps):
        if ptr + args.batch_size > n:
            perm = torch.randperm(n, generator=gen)
            ptr = 0
        idx = perm[ptr:ptr + args.batch_size]
        ptr += args.batch_size
        sw, gl = policy(ctx_t[idx].to(device))
        ce = F.cross_entropy(gl, tgt_t[idx].to(device))
        bce = F.binary_cross_entropy_with_logits(sw, lab_t[idx].to(device))
        loss = ce + bce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step + 1) % 100 == 0 or step == steps - 1:
            with torch.no_grad():
                acc = ((sw > 0).float() == lab_t[idx].to(device)).float().mean().item()
                on = (sw > 0).float().mean().item()
            log(f"step {step + 1}/{steps} ce {ce.item():.3f} bce {bce.item():.3f} switch acc {acc:.3f} on-rate {on:.3f}")
    policy.eval()
    save_policy(args.out, policy.cpu())
    Path(str(args.out) + ".json").write_text(json.dumps({"positions": n, "frac_high_entropy": frac_on, "steps": steps}))
    log(f"saved {args.out}")


if __name__ == "__main__":
    main()
