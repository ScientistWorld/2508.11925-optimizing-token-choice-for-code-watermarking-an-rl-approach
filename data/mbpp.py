import contextlib
import io
import json
import multiprocessing as mp
import re
import signal
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MBPP = ROOT / "data" / "downloads" / "sanitized-mbpp.json"


def load_mbpp(path: str | Path = DEFAULT_MBPP, limit: int | None = None):
    path = Path(path)
    rows = json.loads(path.read_text(encoding="utf-8"))
    if limit is not None:
        rows = rows[:limit]
    return rows


def entry_point(problem: dict) -> str | None:
    """Return the function name expected by MBPP tests.

    The sanitized MBPP file stores canonical solutions but not a separate
    entry-point field. We only extract the function name, which is part of the
    benchmark interface needed to make generated code callable by the tests.
    """
    match = re.search(r"\bdef\s+([A-Za-z_]\w*)\s*\(", problem.get("code", ""))
    if match:
        return match.group(1)
    return None


def build_prompt(problem: dict) -> str:
    name = entry_point(problem)
    signature_hint = f"Define a function named `{name}`.\n" if name else ""
    return (
        "Write a Python function that satisfies the following task.\n"
        f"{problem['prompt']}\n\n"
        f"{signature_hint}"
        "Return only the Python code.\n"
    )


def _strip_markdown(text: str) -> str:
    fence = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1)
    return text


def trim_completion(text: str) -> str:
    text = _strip_markdown(text)
    marker_positions = [
        pos
        for marker in ("\n\n\n", "\n# Task", "\n###", "\nif __name__", "\nprint(")
        for pos in [text.find(marker)]
        if pos > 0
    ]
    if marker_positions:
        text = text[: min(marker_positions)]
    def_pos = text.find("def ")
    prefix = text[:def_pos].strip() if def_pos > 0 else ""
    if def_pos > 0 and not prefix.startswith(("import ", "from ")):
        text = text[def_pos:]
    if text and not text.endswith("\n"):
        text += "\n"
    return text


def _run_candidate(code: str, tests: list[str], imports: list[str], queue: mp.Queue):
    def timeout_handler(_signum, _frame):
        raise TimeoutError("execution timed out")

    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(5)
    stdout = io.StringIO()
    stderr = io.StringIO()
    try:
        namespace = {}
        program = "\n".join(imports + [code] + tests)
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            exec(program, namespace)
        queue.put({"passed": True, "error": ""})
    except BaseException as exc:
        queue.put({"passed": False, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        signal.alarm(0)


def evaluate_completion(problem: dict, completion: str, timeout: float = 8.0) -> dict:
    queue: mp.Queue = mp.Queue()
    proc = mp.Process(
        target=_run_candidate,
        args=(
            trim_completion(completion),
            list(problem.get("test_list", [])),
            list(problem.get("test_imports", [])),
            queue,
        ),
    )
    proc.start()
    proc.join(timeout)
    if proc.is_alive():
        proc.terminate()
        proc.join(1)
        return {"passed": False, "error": "Timeout"}
    if queue.empty():
        return {"passed": False, "error": "No result from subprocess"}
    return queue.get()
