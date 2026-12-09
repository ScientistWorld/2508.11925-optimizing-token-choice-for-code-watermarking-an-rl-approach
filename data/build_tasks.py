"""Build data/train_tasks.jsonl: the tasks a method may train on.

Run once (needs internet); the output is committed. These are the
method-training tasks only (32 HumanEval tasks and the MBPP train + prompt
splits). The dev tasks live in eval/train/ and the held-out test tasks live
only in eval/test/.

The split rule is the same one the eval builders use (duplicated on purpose so
that data/ does not import eval/):
  * HumanEval: ordered by sha256(SALT + task_id); positions 132-163 -> train.
  * MBPP (full release): train = ids 601-974 plus the prompt split ids 1-10.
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
OUT = Path(__file__).resolve().parent / "train_tasks.jsonl"


def fetch(url: str, sha: str) -> bytes:
    data = urllib.request.urlopen(url, timeout=60).read()
    if hashlib.sha256(data).hexdigest() != sha:
        raise SystemExit(f"checksum mismatch for {url}")
    return data


def main() -> None:
    he_rows = [json.loads(l) for l in gzip.open(io.BytesIO(fetch(HE_URL, HE_SHA256)), "rt") if l.strip()]
    mbpp_rows = [json.loads(l) for l in fetch(MBPP_URL, MBPP_SHA256).decode().splitlines() if l.strip()]
    order = sorted(he_rows, key=lambda r: hashlib.sha256(f"{SALT}:{r['task_id']}".encode()).hexdigest())
    he_train = {r["task_id"] for r in order[132:]}
    out = []
    for row in sorted(he_rows, key=lambda r: int(r["task_id"].split("/")[1])):
        if row["task_id"] not in he_train:
            continue
        out.append(
            {
                "task_id": row["task_id"],
                "kind": "humaneval",
                "prompt": row["prompt"],
                "canonical": row["canonical_solution"],
                "prefix": row["prompt"],
                "suffix": "\n\n" + row["test"] + f"\ncheck({row['entry_point']})\n",
            }
        )
    for row in sorted(mbpp_rows, key=lambda r: r["task_id"]):
        tid = row["task_id"]
        if not (tid >= 601 or tid <= 10):
            continue
        setup = row.get("test_setup_code", "") or ""
        out.append(
            {
                "task_id": f"mbpp/{tid}",
                "kind": "mbpp",
                "prompt": f'"""\n{row["text"].strip()}\n{row["test_list"][0].strip()}\n"""\n',
                "canonical": row["code"].replace("\r\n", "\n"),
                "prefix": (setup + "\n") if setup.strip() else "",
                "suffix": "\n\n" + "\n".join(row["test_list"]) + "\n",
            }
        )
    with OUT.open("w", encoding="utf-8") as handle:
        for rec in out:
            handle.write(json.dumps(rec) + "\n")
    print(f"wrote {OUT}: {sum(r['kind'] == 'humaneval' for r in out)} HumanEval + "
          f"{sum(r['kind'] == 'mbpp' for r in out)} MBPP tasks")


if __name__ == "__main__":
    main()
