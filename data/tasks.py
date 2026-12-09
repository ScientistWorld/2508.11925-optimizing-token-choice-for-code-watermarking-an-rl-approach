"""Training tasks a method may use (32 HumanEval + 384 MBPP train/prompt tasks).

Each record: task_id, kind ('humaneval' | 'mbpp'), prompt (generator input),
canonical (reference solution, for SFT data), prefix/suffix (an executable
program is prefix + completion + suffix).
"""
from __future__ import annotations

import json
from pathlib import Path

TRAIN_TASKS = Path(__file__).resolve().parent / "train_tasks.jsonl"


def load_train_tasks() -> list[dict]:
    return [json.loads(line) for line in TRAIN_TASKS.read_text(encoding="utf-8").splitlines() if line.strip()]


def program(task: dict, completion: str) -> str:
    return task["prefix"] + completion + task["suffix"]
