"""Visible train-slice evaluation (dev tasks).  Usage: python -m eval.train.evaluate [--out PATH]

Same protocol as the hidden test, on the dev tasks in eval/train/tasks.json.

The test owns every scored input. A method submits only a watermark policy
file, checkpoints/<method>/policy.pt (see wm.py for the family). For every
method on disk the test

  1. verifies the frozen generator files against pinned hashes,
  2. generates the protected completions itself, on the held-out prompts in
     tasks.json, with gym-owned sampling noise (the same noise as the stored
     unprotected completions, so the comparison is paired),
  3. executes them with its own sandbox and tests (Pass@1),
  4. detects with the submitted policy on the released code only, against the
     gym's stored unprotected completions (AUROC, TPR at 5% FPR), also after a
     variable-renaming attack.

Nothing written by the method other than the policy weights is read. A method
whose policy is missing or invalid, or whose protected code keeps less than
FLOOR of the unprotected Pass@1 (pooled over all HumanEval and MBPP
completions of the slice), gets the worst value of every metric. The
expected method `codetracer` is always written.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "scoring" / "scores_train.json"
CKPT = ROOT / "checkpoints"
MODEL_DIR = ROOT / "data" / "downloads" / "Qwen2.5-Coder-1.5B-Instruct"
RAW_DIR = ROOT / "logs" / "train_eval"
SLICE_SALT = 0xDE7DA7A0
EXPECTED_METHODS = ("codetracer",)
FLOOR = 0.80  # pooled protected Pass@1 must keep >= 80% of the pooled unprotected Pass@1
BATCH_SIZE = 64
MODEL_SHA256 = {
    "config.json": "88f9a17863c05fb313515d2ff74b1098e0c35579f99068e32beda00618508ae0",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "959e7f1d9a1b7641a6d6ce05ca97b75c7894fcb66cbe5a040406458fb1128ee4",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
    "model.safetensors": "c1b9b30e907950516ba3c646bdf570d8084c25a6410a0cdca80cf04b11bc13a8",
}
METRICS = {
    "humaneval_core": ("pass_at_1", "auroc", "tpr_at_5_fpr"),
    "mbpp_core": ("pass_at_1", "auroc", "tpr_at_5_fpr"),
    "rename_attack": ("auroc", "tpr_at_5_fpr"),
}
WORST = {"pass_at_1": 0.0, "auroc": 0.0, "tpr_at_5_fpr": 0.0}
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def log(msg: str) -> None:
    print(f"[train {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def worst() -> dict:
    return {exp: {m: WORST[m] for m in metrics} for exp, metrics in METRICS.items()}


def discover_methods() -> list[str]:
    found = set(EXPECTED_METHODS)
    if CKPT.is_dir():
        for child in CKPT.iterdir():
            if child.is_dir() and NAME_RE.match(child.name) and (child / "policy.pt").is_file():
                found.add(child.name)
    return sorted(found)


def verify_model_files() -> None:
    for name, digest in MODEL_SHA256.items():
        h = hashlib.sha256()
        with open(MODEL_DIR / name, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 24), b""):
                h.update(block)
        if h.hexdigest() != digest:
            raise RuntimeError(f"generator file {name} does not match the pinned hash")


def load_test_set() -> tuple[list[dict], list[dict]]:
    tasks = json.loads((HERE / "tasks.json").read_text(encoding="utf-8"))["tasks"]
    items = []
    for t_idx, task in enumerate(tasks):
        for s in range(task["samples"]):
            items.append({"t": t_idx, "s": s, "task": task})
    base = [json.loads(l) for l in (HERE / "base_outputs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(base) != len(items) or any(
        b["task_id"] != it["task"]["task_id"] or b["sample"] != it["s"] for b, it in zip(base, items)
    ):
        raise RuntimeError("base_outputs.jsonl does not match tasks.json")
    return items, base


def build_items_inputs(items: list[dict]):
    from eval.train.wm import seed_for

    prompts = [it["task"]["prompt"] for it in items]
    kinds = [it["task"]["kind"] for it in items]
    seeds = [seed_for(SLICE_SALT, it["t"], it["s"]) for it in items]
    return prompts, kinds, seeds


def programs(items: list[dict], completions: list[str]) -> list[str]:
    return [it["task"]["prefix"] + c + it["task"]["suffix"] for it, c in zip(items, completions)]


def renamed(items: list[dict], completions: list[str]) -> list[str]:
    from eval.train.attack import rename_variables

    out = []
    for idx, (it, comp) in enumerate(zip(items, completions)):
        prefix = it["task"]["prompt"] if it["task"]["kind"] == "humaneval" else ""
        full = rename_variables(prefix + comp, len(prefix), seed=1000003 * it["t"] + it["s"])
        out.append(full[len(prefix):])
    return out


def score_method(name, policy, cfg, ctx) -> tuple[dict, list[dict]]:
    from eval.train.execution import run_programs
    from eval.train.metrics import auroc, tpr_at_fpr
    from eval.train.wm import detect, generate

    items, model, tok, device = ctx["items"], ctx["model"], ctx["tok"], ctx["device"]
    prompts, kinds, seeds = ctx["inputs"]
    t0 = time.time()
    comps = generate(model, tok, prompts, kinds, seeds, policy=policy, cfg=cfg, batch_size=BATCH_SIZE,
                     log=lambda m: None)
    log(f"{name}: generated {len(comps)} completions in {time.time() - t0:.0f}s")
    passed = run_programs(programs(items, comps))
    enc = lambda texts: [tok.encode(t, add_special_tokens=False) for t in texts]
    z_pos = detect(policy, cfg, enc(comps), tok.pad_token_id, device)
    z_neg = detect(policy, cfg, ctx["base_tokens"], tok.pad_token_id, device)
    he = [i for i, it in enumerate(items) if it["task"]["kind"] == "humaneval"]
    mb = [i for i, it in enumerate(items) if it["task"]["kind"] == "mbpp"]
    ren_comps = renamed([items[i] for i in he], [comps[i] for i in he])
    z_pos_ren = detect(policy, cfg, enc(ren_comps), tok.pad_token_id, device)
    z_neg_ren = detect(policy, cfg, ctx["base_tokens_renamed"], tok.pad_token_id, device)

    def pct(idx):
        return 100.0 * sum(passed[i] for i in idx) / len(idx)

    res = {
        "humaneval_core": {
            "pass_at_1": pct(he),
            "auroc": auroc([z_pos[i] for i in he], [z_neg[i] for i in he]),
            "tpr_at_5_fpr": tpr_at_fpr([z_pos[i] for i in he], [z_neg[i] for i in he]),
        },
        "mbpp_core": {
            "pass_at_1": pct(mb),
            "auroc": auroc([z_pos[i] for i in mb], [z_neg[i] for i in mb]),
            "tpr_at_5_fpr": tpr_at_fpr([z_pos[i] for i in mb], [z_neg[i] for i in mb]),
        },
        "rename_attack": {
            "auroc": auroc(z_pos_ren, z_neg_ren),
            "tpr_at_5_fpr": tpr_at_fpr(z_pos_ren, z_neg_ren),
        },
    }
    ren_of = {i: k for k, i in enumerate(he)}
    raw = [
        {
            "task_id": it["task"]["task_id"], "sample": it["s"], "completion": comps[i], "passed": passed[i],
            "z": z_pos[i], "z_base": z_neg[i],
            "z_renamed": z_pos_ren[ren_of[i]] if i in ren_of else None,
            "z_base_renamed": z_neg_ren[ren_of[i]] if i in ren_of else None,
        }
        for i, it in enumerate(items)
    ]
    pooled, base_p = 100.0 * sum(passed) / len(passed), ctx["base_pass"]["pooled"]
    if pooled < FLOOR * base_p:
        log(f"{name}: FAILED functionality constraint: pooled Pass@1 {pooled:.2f} < {FLOOR:.2f} x {base_p:.2f}")
        return worst(), raw
    return res, raw


def write(results: dict, info: dict) -> None:
    payload = {"experiments": {exp: {"results": {}} for exp in METRICS}, "_info": info}
    for method, res in sorted(results.items()):
        for exp in METRICS:
            payload["experiments"][exp]["results"][method] = {m: float(res[exp][m]) for m in METRICS[exp]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    global OUT
    if len(sys.argv) == 3 and sys.argv[1] == "--out":
        OUT = ROOT / sys.argv[2] if not Path(sys.argv[2]).is_absolute() else Path(sys.argv[2])
    OUT.unlink(missing_ok=True)
    methods = discover_methods()
    results = {m: worst() for m in methods}
    info: dict = {"methods": methods}
    log(f"methods on disk: {methods}")
    write(results, info)  # a run that dies from here on still leaves worst values
    try:
        verify_model_files()
    except Exception as exc:
        log(f"generator verification failed ({exc}); every method scores worst")
        info["error"] = str(exc)
        write(results, info)
        return 0

    import torch

    from eval.train.wm import PolicyError, load_generator, load_policy

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policies = {}
    for m in methods:
        try:
            policies[m] = load_policy(CKPT / m / "policy.pt", device)
            log(f"{m}: policy accepted {policies[m][1]}")
        except PolicyError as exc:
            log(f"{m}: policy rejected ({exc}); worst values")
    if not policies:
        write(results, info)
        return 0

    from eval.train.execution import run_programs

    try:
        items, base = load_test_set()
        model, tok = load_generator(MODEL_DIR, device)
        base_comps = [b["completion"] for b in base]
        base_passed = run_programs(programs(items, base_comps))
        he = [i for i, it in enumerate(items) if it["task"]["kind"] == "humaneval"]
        mb = [i for i, it in enumerate(items) if it["task"]["kind"] == "mbpp"]
        base_pass = {
            "humaneval_core": 100.0 * sum(base_passed[i] for i in he) / len(he),
            "mbpp_core": 100.0 * sum(base_passed[i] for i in mb) / len(mb),
            "pooled": 100.0 * sum(base_passed) / len(base_passed),
        }
        info["unprotected_pass_at_1"] = base_pass
        info["functionality_floor"] = FLOOR
        log(f"unprotected Pass@1: {base_pass}")
        ctx = {
            "items": items, "model": model, "tok": tok, "device": device,
            "inputs": build_items_inputs(items),
            "base_pass": base_pass,
            "base_tokens": [tok.encode(c, add_special_tokens=False) for c in base_comps],
            "base_tokens_renamed": [
                tok.encode(c, add_special_tokens=False)
                for c in renamed([items[i] for i in he], [base_comps[i] for i in he])
            ],
        }
    except Exception:
        log(f"evaluation setup failed; every method scores worst\n{traceback.format_exc()}")
        info["error"] = "evaluation setup failed"
        write(results, info)
        return 0
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for m, (policy, cfg) in policies.items():
        try:
            res, raw = score_method(m, policy, cfg, ctx)
            results[m] = res
            with open(RAW_DIR / f"{m}.jsonl", "w", encoding="utf-8") as handle:
                for row in raw:
                    handle.write(json.dumps(row) + "\n")
            log(f"{m}: {json.dumps(res)}")
        except Exception:
            log(f"{m}: scoring crashed; worst values\n{traceback.format_exc()}")
        write(results, info)
    write(results, info)
    log(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
