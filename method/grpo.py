"""GRPO training of the watermark policy with the frozen LLM (paper Sec. 4, App. B-C).

Per optimisation step (paper Table 6: batch 8 x grad-accum 4 = 32 completions,
8 generations per prompt -> 4 prompts per step):
  * rollouts from the composite policy pi_{theta (+) phi}: switch w = 1[w_phi > 0],
    green list G = top-k(l_phi + Gumbel) (Eq. 4-5) for the top-k rule; the paired
    rule of App. B.2 is a deterministic constraint on the sorted l_phi ("without
    additional training"), so its rollouts use the deployed lists (no Gumbel
    perturbation, which would re-pair the tokens and decouple R2/R3 from the
    detector); l~ = l + w*delta*1_G, sample at T=1;
  * rewards: R1 execution (all tests pass), R2 = clip(z/4, 0, 1) from the detector
    (Eq. 8), R3 per token = +1 green / -alpha red / 0 unswitched (Eq. 9 with the
    asymmetric penalty of App. B.4);
  * A1 = group-normalised (R1 + R2) over the 8 rollouts of a prompt; A2 = R3
    normalised over all code tokens of those rollouts; A = (A1 + A2) * 1[code] (Eq. 10-11);
  * loss: clipped-ratio GRPO objective (Eq. 12, beta_KL = 0, one update per
    batch so pi_old = sg(pi)), gradients reach phi through the straight-through
    switch (Eq. 3) and the Gumbel top-k relaxation (Eq. 6); entropy
    regularisation of the switch, L_entropy = -H(sigma(w_phi)) added to the
    loss (App. B.3, Eq. 13; the paper gives no coefficient, default 1) and
    gradient clipping;
  * AdamW lr 1e-5, 3% warm-up, cosine decay to 0.1 x lr (Table 6).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from data.execution import run_programs
from data.tasks import load_train_tasks, program
from method.policy import (
    DELTA, VOCAB_SIZE, PolicyConfig, WatermarkPolicy, code_token_range, detect, generate, green_st, gumbel,
    load_generator, load_policy, save_policy, seed_for, trim,
)

RL_SALT = 0x6E90A11C


def log(msg: str) -> None:
    print(f"[grpo {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="data/downloads/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--init", default="random", help="'random' or a policy.pt (e.g. the SFT policy)")
    ap.add_argument("--green-rule", choices=["topk", "paired"], default="topk", help="for --init random")
    ap.add_argument("--context-size", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-steps", default="", help="comma-separated steps to also save as <out>.step<N>")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--stop-after", type=int, default=0,
                    help="early stopping: run only the first N steps of the --steps schedule (0 = all)")
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--generations", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--alpha", type=float, default=2.0, help="red-token penalty of R3 (App. B.4)")
    ap.add_argument("--entropy-coef", type=float, default=1.0, help="weight of Eq. 13 (paper: none, i.e. 1)")
    ap.add_argument("--gumbel-tau", type=float, default=1.0)
    ap.add_argument("--green-noise", choices=["auto", "on", "off"], default="auto",
                    help="Gumbel exploration of G during rollouts; auto = on for top-k (Eq. 4-6), off for paired")
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--no-outcome", action="store_true", help="ablation: A1 = 0")
    ap.add_argument("--no-process", action="store_true", help="ablation: A2 = 0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit-tasks", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, tok = load_generator(args.model, device)
    if args.init == "random":
        cfg = PolicyConfig(context_size=args.context_size, green_rule=args.green_rule)
        policy = WatermarkPolicy(cfg)
    else:
        policy = load_policy(args.init)
    policy.to(device).eval()  # dropout off: replay must reproduce the rollout's decisions
    cfg = policy.cfg
    green_noise = args.green_noise == "on" or (args.green_noise == "auto" and cfg.green_rule == "topk")
    log(f"green rule {cfg.green_rule}, Gumbel exploration of G: {green_noise}, entropy coef {args.entropy_coef}, alpha {args.alpha}")
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr)
    warm = max(1, int(round(args.warmup_ratio * args.steps)))

    def lr_mult(s: int) -> float:
        if s < warm:
            return (s + 1) / warm
        prog = (s - warm) / max(1, args.steps - warm)
        return args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_mult)
    tasks = load_train_tasks()
    if args.limit_tasks:
        tasks = tasks[: args.limit_tasks]
    rng = random.Random(args.seed)
    queue: list[int] = []
    save_steps = {int(s) for s in args.save_steps.split(",") if s.strip()}
    pad_id = tok.pad_token_id
    history = []
    if 0 in save_steps:
        save_policy(f"{args.out}.step0", policy)

    for step in range(args.stop_after or args.steps):
        t0 = time.time()
        if len(queue) < args.prompts_per_step:
            more = list(range(len(tasks)))
            rng.shuffle(more)
            queue.extend(more)
        chosen = [queue.pop(0) for _ in range(args.prompts_per_step)]
        rows = [(ti, g) for ti in chosen for g in range(args.generations)]
        prompts = [tasks[ti]["prompt"] for ti, _ in rows]
        kinds = [tasks[ti]["kind"] for ti, _ in rows]
        s_seeds = [seed_for(RL_SALT, args.seed, step, k, 0) for k in range(len(rows))]
        g_seeds = [seed_for(RL_SALT, args.seed, step, k, 1) for k in range(len(rows))]
        gens = generate(model, tok, prompts, kinds, s_seeds, policy=policy, green_seeds=g_seeds if green_noise else None,
                        max_new_tokens=args.max_new_tokens, batch_size=len(rows), record=True)
        t_gen = time.time() - t0
        codes = [trim(g["text"], k) for g, k in zip(gens, kinds)]
        passed = run_programs([program(tasks[ti], c) for (ti, _), c in zip(rows, codes)])
        zs = detect(policy, [tok.encode(c, add_special_tokens=False) for c in codes], pad_id, device)
        r1 = torch.tensor([1.0 if p else 0.0 for p in passed])
        r2 = torch.tensor([min(1.0, max(0.0, z / 4.0)) for z in zs])
        spans = [code_token_range(tok, g["ids"], g["text"], k) for g, k in zip(gens, kinds)]
        r3 = []
        for g, (lo, hi) in zip(gens, spans):
            vals = [(1.0 if gr else -args.alpha) if on else 0.0 for on, gr in zip(g["on"], g["green"])]
            r3.append(torch.tensor(vals[lo:hi], dtype=torch.float32))
        # advantages per prompt group
        a1 = torch.zeros(len(rows))
        a2: list[torch.Tensor] = [torch.zeros(0)] * len(rows)
        for gi in range(args.prompts_per_step):
            idx = list(range(gi * args.generations, (gi + 1) * args.generations))
            out = r1[idx] + r2[idx]
            if not args.no_outcome:
                a1[idx] = (out - out.mean()) / (out.std(unbiased=False) + 1e-4)
            allr3 = torch.cat([r3[i] for i in idx]) if any(len(r3[i]) for i in idx) else torch.zeros(1)
            mu, sd = allr3.mean(), allr3.std(unbiased=False)
            for i in idx:
                a2[i] = torch.zeros_like(r3[i]) if args.no_process else (r3[i] - mu) / (sd + 1e-4)

        # replay with gradients
        opt.zero_grad(set_to_none=True)
        keep = [i for i in range(len(rows)) if spans[i][1] > spans[i][0]]
        loss_total = 0.0
        if keep:
            full = [gens[i]["prompt_ids"] + gens[i]["ids"][: spans[i][1]] for i in keep]
            L = max(len(f) for f in full)
            ids = torch.full((len(full), L), pad_id, dtype=torch.long)
            attn = torch.zeros((len(full), L), dtype=torch.long)
            for r, f in enumerate(full):
                ids[r, L - len(f):] = torch.tensor(f)
                attn[r, L - len(f):] = 1
            ids, attn = ids.to(device), attn.to(device)
            with torch.no_grad():
                hidden = model.model(input_ids=ids, attention_mask=attn,
                                     position_ids=(attn.cumsum(-1) - 1).clamp(min=0)).last_hidden_state
            for r, i in enumerate(keep):
                lo, hi = spans[i]
                plen = len(gens[i]["prompt_ids"])
                f = full[r]
                off = L - len(f)
                with torch.no_grad():
                    lm = model.lm_head(hidden[r, off + plen + lo - 1: off + plen + hi - 1]).float()[:, :VOCAB_SIZE]
                c = cfg.context_size
                ctx = torch.tensor([f[plen + t - c: plen + t] for t in range(lo, hi)], dtype=torch.long, device=device)
                tok_t = torch.tensor(f[plen + lo: plen + hi], dtype=torch.long, device=device)
                sw, gl = policy(ctx)
                p_sw = torch.sigmoid(sw)
                hard_on = torch.tensor(gens[i]["on"][lo:hi], dtype=torch.float32, device=device)
                w_st = hard_on + p_sw - p_sw.detach()
                steps_t = torch.arange(lo, hi, device=device, dtype=torch.int64)
                seeds_t = torch.full_like(steps_t, g_seeds[i])
                g = gl.float() + gumbel(seeds_t, steps_t, VOCAB_SIZE) if green_noise else gl.float()
                l_g = green_st(g, ctx, cfg, tau=args.gumbel_tau)
                logp_all = torch.log_softmax(lm + DELTA * w_st[:, None] * l_g, dim=-1)
                logp = logp_all.gather(1, tok_t[:, None])[:, 0]
                adv = (a1[i] + a2[i]).to(device)
                ratio = torch.exp(logp - logp.detach())
                obj = torch.minimum(ratio * adv, torch.clamp(ratio, 1 - args.clip_eps, 1 + args.clip_eps) * adv)
                ent = -(p_sw * torch.log(p_sw + 1e-8) + (1 - p_sw) * torch.log(1 - p_sw + 1e-8))
                loss = (-obj.mean() - args.entropy_coef * ent.mean()) / len(rows)
                loss.backward()
                loss_total += float(loss.item())
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
        sched.step()
        on_rate = sum(sum(g["on"][lo:hi]) for g, (lo, hi) in zip(gens, spans)) / max(1, sum(hi - lo for lo, hi in spans))
        n_var = sum(1 for gi in range(args.prompts_per_step)
                    if 0 < r1[gi * args.generations:(gi + 1) * args.generations].sum() < args.generations)
        rec = {
            "step": step + 1, "loss": loss_total, "pass": float(r1.mean()), "z": float(sum(zs) / len(zs)),
            "r2": float(r2.mean()), "r3": float(torch.cat(r3).mean()) if sum(len(x) for x in r3) else 0.0,
            "on_rate": on_rate, "pass_group_var": n_var, "lr": sched.get_last_lr()[0], "t_gen": round(t_gen, 1), "t_step": round(time.time() - t0, 1),
        }
        history.append(rec)
        log(json.dumps(rec))
        if step + 1 in save_steps:
            save_policy(f"{args.out}.step{step + 1}", policy)
    save_policy(args.out, policy)
    Path(str(args.out) + ".history.json").write_text(json.dumps(history))
    log(f"saved {args.out}")


if __name__ == "__main__":
    main()
