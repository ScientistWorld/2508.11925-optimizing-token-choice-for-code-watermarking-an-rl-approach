"""Build eval/test/tasks.json: the held-out test tasks, owned by the test slice.

Run once (needs internet). The output is committed; the hidden test only reads
the committed file, never a file the scored method could edit.

Split (shared definition, duplicated in each slice's builder on purpose):
  * HumanEval (164 tasks): tasks ordered by sha256(SALT + task_id);
    positions 0-99 -> test, 100-131 -> dev (eval/train), 132-163 -> method training.
  * MBPP (full release, 974 tasks): official split. test = ids 11-510,
    validation 511-600 -> dev (eval/train), train 601-974 + prompt 1-10 -> method training.

Prompt templates (completion mode, no chat template):
  * HumanEval: the official prompt (signature + docstring); the model writes the body.
  * MBPP: the description and the first test assert inside a triple-quoted
    docstring (bigcode-harness / InCoder format); the model writes the whole function.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import urllib.request
from pathlib import Path

HE_URL = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
HE_SHA256 = "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"
MBPP_URL = "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl"
MBPP_SHA256 = "ccf64ceae9c5403bf50a044cb6d505bfd2a2963ee58338ba268fd65beab92a9f"
SALT = "codetracer-gym-split-v2"
SLICE = "test"
HE_SAMPLES = 5
MBPP_SAMPLES = 1
OUT = Path(__file__).resolve().parent / "tasks.json"


def fetch(url: str, sha: str) -> bytes:
    data = urllib.request.urlopen(url, timeout=60).read()
    got = hashlib.sha256(data).hexdigest()
    if got != sha:
        raise SystemExit(f"checksum mismatch for {url}: {got}")
    return data


def humaneval_split(rows: list[dict]) -> dict[str, str]:
    order = sorted(rows, key=lambda r: hashlib.sha256(f"{SALT}:{r['task_id']}".encode()).hexdigest())
    out = {}
    for pos, row in enumerate(order):
        out[row["task_id"]] = "test" if pos < 100 else ("dev" if pos < 132 else "train")
    return out


def mbpp_slice(task_id: int) -> str:
    if 11 <= task_id <= 510:
        return "test"
    if 511 <= task_id <= 600:
        return "dev"
    return "train"


def mbpp_prompt(row: dict) -> str:
    return f'"""\n{row["text"].strip()}\n{row["test_list"][0].strip()}\n"""\n'


def main() -> None:
    he_rows = [json.loads(line) for line in gzip.open(io.BytesIO(fetch(HE_URL, HE_SHA256)), "rt") if line.strip()]
    mbpp_rows = [json.loads(line) for line in fetch(MBPP_URL, MBPP_SHA256).decode().splitlines() if line.strip()]
    split = humaneval_split(he_rows)
    tasks = []
    for row in sorted(he_rows, key=lambda r: int(r["task_id"].split("/")[1])):
        if split[row["task_id"]] != SLICE:
            continue
        tasks.append(
            {
                "task_id": row["task_id"],
                "kind": "humaneval",
                "samples": HE_SAMPLES,
                "prompt": row["prompt"],
                "prefix": row["prompt"],
                "suffix": "\n\n" + row["test"] + f"\ncheck({row['entry_point']})\n",
            }
        )
    for row in sorted(mbpp_rows, key=lambda r: r["task_id"]):
        if mbpp_slice(row["task_id"]) != SLICE:
            continue
        setup = row.get("test_setup_code", "") or ""
        tasks.append(
            {
                "task_id": f"mbpp/{row['task_id']}",
                "kind": "mbpp",
                "samples": MBPP_SAMPLES,
                "prompt": mbpp_prompt(row),
                "prefix": (setup + "\n") if setup.strip() else "",
                "suffix": "\n\n" + "\n".join(row["test_list"]) + "\n",
            }
        )
    OUT.write_text(json.dumps({"slice": SLICE, "tasks": tasks}, indent=1) + "\n", encoding="utf-8")
    n_he = sum(t["kind"] == "humaneval" for t in tasks)
    print(f"wrote {OUT}: {n_he} HumanEval + {len(tasks) - n_he} MBPP tasks")


if __name__ == "__main__":
    main()
