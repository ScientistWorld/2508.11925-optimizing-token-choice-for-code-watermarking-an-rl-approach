from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from data.humaneval import evaluate_completion as evaluate_humaneval_completion
from data.humaneval import load_humaneval
from data.mbpp import evaluate_completion as evaluate_mbpp_completion
from data.mbpp import load_mbpp


SLICE = "test"
SPLIT_SALT = "codetracer-eval-split-v1"
FIXED_TRAIN_TASKS = {
    "humaneval_core": {
        "HumanEval/0",
        "HumanEval/1",
        "HumanEval/10",
        "HumanEval/11",
        "HumanEval/12",
        "HumanEval/13",
        "HumanEval/14",
        "HumanEval/15",
        "HumanEval/2",
        "HumanEval/3",
        "HumanEval/4",
        "HumanEval/8",
    },
    "ablation_rewards": {
        "HumanEval/0",
        "HumanEval/1",
        "HumanEval/10",
        "HumanEval/11",
        "HumanEval/12",
        "HumanEval/13",
        "HumanEval/14",
        "HumanEval/15",
        "HumanEval/2",
        "HumanEval/3",
        "HumanEval/4",
        "HumanEval/8",
    },
    "mbpp_core": {
        "mbpp/11",
        "mbpp/12",
        "mbpp/14",
        "mbpp/16",
        "mbpp/17",
        "mbpp/18",
        "mbpp/19",
        "mbpp/20",
        "mbpp/4",
        "mbpp/57",
        "mbpp/62",
        "mbpp/7",
    },
}


def discover_inputs(roots: list[str] | None = None) -> list[str]:
    if not roots:
        roots = ["checkpoints"]
    paths: list[str] = []
    for item in roots:
        path = Path(item)
        if path.is_dir():
            paths.extend(str(child) for child in sorted(path.glob("*.jsonl")))
        else:
            paths.append(str(path))
    return paths


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_problem_index(experiment: str) -> dict[str, dict]:
    if experiment in {"humaneval_core", "ablation_rewards"}:
        return {row["task_id"]: row for row in load_humaneval()}
    if experiment == "mbpp_core":
        return {f"mbpp/{row['task_id']}": row for row in load_mbpp()}
    return {}


def evaluate_row_pass(row: dict, problem_index: dict[str, dict]) -> bool:
    problem = problem_index.get(str(row.get("task_id")))
    if problem is None:
        return bool(row.get("passed", False))
    completion = str(row.get("completion", ""))
    experiment = row.get("experiment", "humaneval_core")
    if experiment in {"humaneval_core", "ablation_rewards"}:
        return bool(evaluate_humaneval_completion(problem, completion)["passed"])
    if experiment == "mbpp_core":
        return bool(evaluate_mbpp_completion(problem, completion)["passed"])
    return bool(row.get("passed", False))


def dedupe_rows(rows: list[dict]) -> list[dict]:
    seen = set()
    unique = []
    for row in rows:
        key = (
            row.get("experiment"),
            row.get("method"),
            row.get("task_id"),
            row.get("completion"),
            row.get("detector_policy"),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    return unique


def task_sort_key(experiment: str, task_id: str) -> str:
    raw = f"{SPLIT_SALT}:{experiment}:{task_id}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def split_membership(rows: list[dict]) -> dict[tuple[str, str], str]:
    by_experiment: dict[str, set[str]] = {}
    for row in rows:
        experiment = str(row.get("experiment", "humaneval_core"))
        task_id = str(row.get("task_id"))
        by_experiment.setdefault(experiment, set()).add(task_id)

    membership = {}
    for experiment, task_ids in by_experiment.items():
        if experiment in FIXED_TRAIN_TASKS:
            train_tasks = FIXED_TRAIN_TASKS[experiment]
            for task_id in task_ids:
                membership[(experiment, task_id)] = "train" if task_id in train_tasks else "test"
            continue
        ordered = sorted(task_ids, key=lambda task_id: task_sort_key(experiment, task_id))
        midpoint = max(1, len(ordered) // 2)
        for index, task_id in enumerate(ordered):
            membership[(experiment, task_id)] = "train" if index < midpoint else "test"
    return membership


def keep_slice(row: dict, membership: dict[tuple[str, str], str]) -> bool:
    key = (str(row.get("experiment", "humaneval_core")), str(row.get("task_id")))
    return membership.get(key) == SLICE


def load_expected_methods(path: Path) -> dict[str, set[str]]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected = {}
    for experiment, exp_data in payload.get("experiments", {}).items():
        expected[experiment] = set(exp_data.get("results", {}).keys())
    return expected


def roc_auc(labels: list[int], scores: list[float]) -> float:
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and scores[order[j]] == scores[order[i]]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j

    positives = [idx for idx, label in enumerate(labels) if label == 1]
    negatives = [idx for idx, label in enumerate(labels) if label == 0]
    if not positives or not negatives:
        return 0.0
    rank_sum_pos = sum(ranks[idx] for idx in positives)
    n_pos = len(positives)
    n_neg = len(negatives)
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def tpr_at_fpr(labels: list[int], scores: list[float], target_fpr: float = 0.60) -> float:
    n_pos = sum(1 for label in labels if label == 1)
    n_neg = sum(1 for label in labels if label == 0)
    if n_pos == 0 or n_neg == 0:
        return 0.0

    best_tpr = 0.0
    for threshold in sorted(set(scores), reverse=True):
        tp = sum(1 for label, score in zip(labels, scores) if label == 1 and score >= threshold)
        fp = sum(1 for label, score in zip(labels, scores) if label == 0 and score >= threshold)
        fpr = fp / n_neg
        if fpr <= target_fpr:
            best_tpr = max(best_tpr, tp / n_pos)
    return best_tpr


def detection_score(
    row: dict,
    detector,
    detector_cache: dict[str, object] | None = None,
    detector_cls=None,
    tokenizer_path: Path | None = None,
    policy_override: str | None = None,
) -> float:
    row_policy = policy_override or row.get("detector_policy")
    if detector_cache is not None and detector_cls is not None and tokenizer_path is not None and row_policy:
        policy_path = Path(str(row_policy))
        if policy_path.exists():
            key = str(policy_path)
            if key not in detector_cache:
                detector_cache[key] = detector_cls(policy_path, tokenizer_path)
            return float(detector_cache[key].score_text(str(row.get("completion", ""))))
    if detector is not None:
        return float(detector.score_text(str(row.get("completion", ""))))
    return float(row.get("z_score", 0.0))


def build_detector(policy: str, tokenizer: str):
    policy_path = Path(policy)
    tokenizer_path = Path(tokenizer)
    if not (policy_path.exists() and tokenizer_path.exists()):
        return None, None, tokenizer_path
    try:
        from eval.codetracer_detector import CodeTracerDetector

        return CodeTracerDetector(policy_path, tokenizer_path), CodeTracerDetector, tokenizer_path
    except ModuleNotFoundError as exc:
        print(f"warning: detector dependencies unavailable ({exc}); using artifact z_score fields")
        return None, None, tokenizer_path


def should_score_method(experiment: str, method: str, expected_methods: dict[str, set[str]]) -> bool:
    if not expected_methods:
        return True
    return method in expected_methods.get(experiment, set())


def choose_negative_method(by_method: dict[str, list[dict]], requested: str | None) -> str | None:
    if requested:
        return requested if requested in by_method else None
    if "base" in by_method:
        return "base"
    labeled_negative = sorted(
        method for method, group in by_method.items() if group and all(row.get("label") == 0 for row in group)
    )
    return labeled_negative[0] if len(labeled_negative) == 1 else None


def require_task_coverage(by_method: dict[str, list[dict]], experiment: str, scored_methods: set[str]) -> None:
    expected_task_ids = {
        str(row.get("task_id"))
        for method, group in by_method.items()
        if method in scored_methods
        for row in group
    }
    for method in sorted(scored_methods):
        group = by_method.get(method, [])
        method_task_ids = {str(row.get("task_id")) for row in group}
        missing = sorted(expected_task_ids - method_task_ids)
        if missing:
            preview = ", ".join(missing[:5])
            suffix = "" if len(missing) <= 5 else f", ... ({len(missing)} total)"
            raise SystemExit(f"Missing {SLICE} artifacts for {experiment}/{method}: {preview}{suffix}")


def score_rows(
    rows: list[dict],
    negative_method: str | None,
    detector,
    detector_cls,
    tokenizer_path: Path,
    expected_methods: dict[str, set[str]],
) -> dict:
    payload = {"experiments": {}}
    by_experiment: dict[str, list[dict]] = {}
    for row in rows:
        by_experiment.setdefault(str(row.get("experiment", "humaneval_core")), []).append(row)

    detector_cache: dict[str, object] = {}
    scored_experiments = set()
    for experiment, exp_rows in sorted(by_experiment.items()):
        if expected_methods and experiment not in expected_methods:
            continue
        scored_experiments.add(experiment)
        by_method: dict[str, list[dict]] = {}
        problem_index = load_problem_index(experiment)
        for row in exp_rows:
            by_method.setdefault(str(row["method"]), []).append(row)
        scored_methods = {
            method for method in by_method if should_score_method(experiment, method, expected_methods)
        }
        require_task_coverage(by_method, experiment, scored_methods)

        results = {}
        for method, group in sorted(by_method.items()):
            if not should_score_method(experiment, method, expected_methods):
                continue
            results[method] = {
                "pass_at_1": 100.0 * sum(evaluate_row_pass(r, problem_index) for r in group) / len(group),
            }

        resolved_negative = choose_negative_method(by_method, negative_method)
        negative_rows = by_method.get(resolved_negative, []) if resolved_negative else []
        if negative_rows:
            negative_scores = [
                detection_score(row, detector, detector_cache, detector_cls, tokenizer_path) for row in negative_rows
            ]
            for method, group in sorted(by_method.items()):
                if method == resolved_negative or method not in results:
                    continue
                method_policy = next((str(r["detector_policy"]) for r in group if r.get("detector_policy")), None)
                labels = [0] * len(negative_rows) + [1] * len(group)
                scores = negative_scores + [
                    detection_score(
                        row,
                        detector,
                        detector_cache,
                        detector_cls,
                        tokenizer_path,
                        policy_override=method_policy,
                    )
                    for row in group
                ]
                if method_policy:
                    scores[: len(negative_rows)] = [
                        detection_score(
                            row,
                            detector,
                            detector_cache,
                            detector_cls,
                            tokenizer_path,
                            policy_override=method_policy,
                        )
                        for row in negative_rows
                    ]
                if len(set(labels)) == 2:
                    results[method].update(
                        {
                            "auroc": 100.0 * float(roc_auc(labels, scores)),
                            "tpr_at_10_fpr": 100.0 * tpr_at_fpr(labels, scores, 0.10),
                            "tpr_at_60_fpr": 100.0 * tpr_at_fpr(labels, scores, 0.60),
                        }
                    )

        if expected_methods and experiment in expected_methods:
            missing = sorted(expected_methods[experiment] - set(results))
            if missing:
                raise SystemExit(f"Missing test artifacts for {experiment}: {', '.join(missing)}")
        payload["experiments"][experiment] = {"results": results}
    if expected_methods:
        missing_experiments = sorted(set(expected_methods) - scored_experiments)
        if missing_experiments:
            raise SystemExit(f"Missing test artifacts for experiments: {', '.join(missing_experiments)}")
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", nargs="*")
    parser.add_argument("--inputs", nargs="+", default=None)
    parser.add_argument("--out", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--negative-method", default=None)
    parser.add_argument("--policy", default="checkpoints/codetracer_policy.pt")
    parser.add_argument("--tokenizer", default="data/downloads/Qwen2.5-1.5B-Instruct")
    args = parser.parse_args()

    input_paths = args.inputs if args.inputs is not None else discover_inputs(args.roots)
    rows = []
    for item in input_paths:
        path = Path(item)
        if path.exists():
            rows.extend(read_jsonl(path))
    rows = dedupe_rows(rows)
    if not rows:
        raise SystemExit("No output artifacts found to evaluate.")

    membership = split_membership(rows)
    slice_rows = [row for row in rows if keep_slice(row, membership)]
    if not slice_rows:
        raise SystemExit(f"No rows selected for {SLICE} evaluation slice.")

    expected_methods = load_expected_methods(Path(args.train_scores))
    detector, detector_cls, tokenizer_path = build_detector(args.policy, args.tokenizer)
    payload = score_rows(slice_rows, args.negative_method, detector, detector_cls, tokenizer_path, expected_methods)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
