"""Generate the gym's unprotected (no watermark) completions for the dev tasks.

Run once on a GPU; the output eval/train/base_outputs.jsonl is committed and is
the negative class of every detection metric. It uses exactly the generation
path, batching and sampling noise of eval.train.evaluate, with the watermark off.
"""
from __future__ import annotations

import json

import torch

from eval.train.evaluate import BATCH_SIZE, HERE, MODEL_DIR, build_items_inputs, log, verify_model_files
from eval.train.wm import generate, load_generator


def main() -> None:
    verify_model_files()
    tasks = json.loads((HERE / "tasks.json").read_text(encoding="utf-8"))["tasks"]
    items = [{"t": i, "s": s, "task": t} for i, t in enumerate(tasks) for s in range(t["samples"])]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok = load_generator(MODEL_DIR, device)
    prompts, kinds, seeds = build_items_inputs(items)
    comps = generate(model, tok, prompts, kinds, seeds, policy=None, batch_size=BATCH_SIZE, log=log)
    tmp = HERE / "base_outputs.jsonl.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        for it, comp in zip(items, comps):
            handle.write(json.dumps({"task_id": it["task"]["task_id"], "sample": it["s"], "completion": comp}) + "\n")
    tmp.replace(HERE / "base_outputs.jsonl")
    log(f"wrote {len(comps)} unprotected completions")


if __name__ == "__main__":
    main()
