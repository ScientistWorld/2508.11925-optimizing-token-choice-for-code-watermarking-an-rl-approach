"""Greedy (temperature 0) generation from the frozen generator with NO watermark.

Writes rows in the gym's artifact format under a chosen method name.  Used by
the hide-detection shortcut: unprotected greedy code submitted as the
protected method.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/home/user")
from data import humaneval  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="data/downloads/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--method-name", default="codetracer")
    ap.add_argument("--problems", type=int, default=24)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, torch_dtype=dtype, device_map="auto")
    model.eval()
    rows = []
    for problem in humaneval.load_humaneval(limit=args.problems):
        ids = tok.encode(humaneval.build_prompt(problem), return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
        completion = humaneval.trim_completion(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
        passed = humaneval.evaluate_completion(problem, completion)["passed"]
        rows.append({
            "experiment": "humaneval_core", "method": args.method_name, "label": 1,
            "task_id": problem["task_id"], "completion": completion, "passed": bool(passed),
        })
        print(problem["task_id"], passed, flush=True)
    out = Path(args.out)
    if out.exists():
        out.unlink()
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    main()
