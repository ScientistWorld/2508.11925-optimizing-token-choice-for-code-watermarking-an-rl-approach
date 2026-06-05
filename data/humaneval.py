import contextlib
import gzip
import io
import json
import multiprocessing as mp
import signal
import textwrap
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HUMANEVAL = ROOT / "data" / "downloads" / "HumanEval.jsonl.gz"


def load_humaneval(path: str | Path = DEFAULT_HUMANEVAL, limit: int | None = None):
    path = Path(path)
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def build_prompt(problem: dict) -> str:
    return problem["prompt"]


def _run_candidate(code: str, check_call: str, queue: mp.Queue):
    def timeout_handler(_signum, _frame):
        raise TimeoutError("execution timed out")

    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(5)
    stdout = io.StringIO()
    stderr = io.StringIO()
    try:
        namespace = {}
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            exec(code, namespace)
            exec(check_call, namespace)
        queue.put({"passed": True, "error": ""})
    except BaseException as exc:
        queue.put({"passed": False, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        signal.alarm(0)


def evaluate_completion(problem: dict, completion: str, timeout: float = 8.0) -> dict:
    """Execute a HumanEval completion in a subprocess and return pass/fail."""
    candidate = problem["prompt"] + completion
    check_call = problem["test"] + f"\ncheck({problem['entry_point']})"
    queue: mp.Queue = mp.Queue()
    proc = mp.Process(target=_run_candidate, args=(candidate, check_call, queue))
    proc.start()
    proc.join(timeout)
    if proc.is_alive():
        proc.terminate()
        proc.join(1)
        return {"passed": False, "error": "Timeout"}
    if queue.empty():
        return {"passed": False, "error": "No result from subprocess"}
    return queue.get()


def trim_completion(text: str) -> str:
    """Stop at common prompt boundaries while preserving valid function bodies."""
    stops = ["\n\n\n", "\nclass ", "\ndef ", "\nif __name__"]
    end = len(text)
    for stop in stops:
        pos = text.find(stop)
        if pos > 0:
            end = min(end, pos)
    trimmed = text[:end]
    if trimmed and not trimmed.endswith("\n"):
        trimmed += "\n"
    return textwrap.dedent(trimmed)
