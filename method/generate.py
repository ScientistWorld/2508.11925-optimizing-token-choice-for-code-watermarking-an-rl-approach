from __future__ import annotations

import argparse
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import humaneval, mbpp
from method.codetracer import (
    align_mask_to_vocab,
    detect_ids,
    green_mask_from_logits,
    load_policy,
    pad_context,
    write_jsonl,
)


@torch.no_grad()
def sample_one(model, tokenizer, prompt: str, policy, mode: str, max_new_tokens: int, seed: int):
    torch.manual_seed(seed)
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(model.device)
    generated = input_ids.clone()
    prompt_len = generated.shape[1]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    for _ in range(max_new_tokens):
        logits = model(generated).logits[:, -1, :]
        if mode == "codetracer":
            ctx = pad_context(generated[0].tolist(), policy.cfg.context_size, pad_id)
            switch_logit, green_logits = policy(torch.tensor([ctx], device=model.device))
            if torch.sigmoid(switch_logit).item() > policy.cfg.switch_threshold:
                mask = green_mask_from_logits(green_logits, policy.cfg.gamma)
                mask = align_mask_to_vocab(mask, logits.shape[-1])
                logits = logits.clone()
                logits[mask] += policy.cfg.delta
        probs = torch.softmax(logits / 1.0, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        generated = torch.cat([generated, next_id], dim=1)
        if next_id.item() == tokenizer.eos_token_id:
            break
    completion_ids = generated[0, prompt_len:].tolist()
    completion = tokenizer.decode(completion_ids, skip_special_tokens=True)
    return completion, completion_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="data/downloads/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--policy", default="checkpoints/codetracer_policy.pt")
    ap.add_argument("--out", default="checkpoints/codetracer_humaneval.jsonl")
    ap.add_argument("--mode", choices=["base", "codetracer"], default="codetracer")
    ap.add_argument("--method-name", default=None, help="Score artifact under this method name while using --mode generation.")
    ap.add_argument("--benchmark", choices=["humaneval", "mbpp"], default="humaneval")
    ap.add_argument("--experiment-name", default=None, help="Override the default experiment name for ablation/control runs.")
    ap.add_argument("--problems", type=int, default=24)
    ap.add_argument("--max-new-tokens", type=int, default=192)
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
    policy = load_policy(args.policy, map_location=model.device)
    policy.to(model.device).eval()

    if args.benchmark == "humaneval":
        benchmark = humaneval
        experiment = args.experiment_name or "humaneval_core"
        default_task_id = lambda row: row["task_id"]
    else:
        benchmark = mbpp
        experiment = args.experiment_name or "mbpp_core"
        default_task_id = lambda row: f"mbpp/{row['task_id']}"
    method_name = args.method_name or args.mode

    problems = (
        benchmark.load_humaneval(limit=args.problems)
        if args.benchmark == "humaneval"
        else benchmark.load_mbpp(limit=args.problems)
    )
    rows = []
    for idx, problem in enumerate(problems):
        prompt = benchmark.build_prompt(problem)
        completion, completion_ids = sample_one(
            model, tokenizer, prompt, policy, args.mode, args.max_new_tokens, args.seed + idx
        )
        completion = benchmark.trim_completion(completion)
        execution = benchmark.evaluate_completion(problem, completion)
        detection = detect_ids(policy, completion_ids, tokenizer.pad_token_id, model.device)
        row = {
            "experiment": experiment,
            "method": method_name,
            "label": 1 if args.mode == "codetracer" else 0,
            "task_id": default_task_id(problem),
            "completion": completion,
            "passed": bool(execution["passed"]),
            "detector_policy": args.policy,
            **detection,
        }
        print(row | {"completion": row["completion"][:80]}, flush=True)
        rows.append(row)
    write_jsonl(args.out, rows)


if __name__ == "__main__":
    main()
