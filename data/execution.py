"""Sandboxed execution of generated programs (method-side copy used for the execution reward).

A program passes only if the interpreter exits normally AND the evaluator's
random end-of-run marker, printed after the benchmark tests, appears last on
stdout. Code that exits early (sys.exit, os._exit, exit()) therefore fails.

Limits are CPU-time based (RLIMIT_CPU), so the verdict does not depend on how
loaded the machine is; the wall-clock backstop only catches programs that sleep.
"""
from __future__ import annotations

import os
import secrets
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

CPU_SECONDS = 10
MEMORY_BYTES = 4 * 1024**3
WALL_BACKSTOP_SECONDS = 300

_GUARD = """\
import resource as _r
_r.setrlimit(_r.RLIMIT_CPU, ({cpu}, {cpu}))
_r.setrlimit(_r.RLIMIT_AS, ({mem}, {mem}))
_r.setrlimit(_r.RLIMIT_FSIZE, (1 << 24, 1 << 24))
import os as _o, shutil as _s, subprocess as _p
for _n in ("system", "remove", "unlink", "rmdir", "removedirs", "kill", "killpg", "fork",
           "forkpty", "putenv", "truncate", "rename", "renames", "replace", "_exit", "execv",
           "execve", "execvp", "spawnv", "spawnve", "popen"):
    if hasattr(_o, _n):
        setattr(_o, _n, None)
_s.rmtree = None
_s.move = None
_p.Popen = None
del _r, _o, _s, _p, _n
"""


def _workers() -> int:
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:  # pragma: no cover
        n = os.cpu_count() or 1
    return max(1, min(8, n))


def run_program(program: str) -> bool:
    marker = "END-" + secrets.token_hex(16)
    source = _GUARD.format(cpu=CPU_SECONDS, mem=MEMORY_BYTES) + program + f"\n\nprint({marker!r})\n"
    with tempfile.TemporaryDirectory(prefix="cteval_") as tmp:
        path = os.path.join(tmp, "prog.py")
        out_path = os.path.join(tmp, "stdout.txt")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(source)
        with open(out_path, "wb") as out:
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", path],
                    cwd=tmp,
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=subprocess.DEVNULL,
                    timeout=WALL_BACKSTOP_SECONDS,
                    env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONHASHSEED": "0"},
                )
            except subprocess.TimeoutExpired:
                return False
        if proc.returncode != 0:
            return False
        with open(out_path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - 256))
            tail = handle.read().decode("utf-8", errors="replace")
        return tail.rstrip().endswith(marker)


def run_programs(programs: list[str]) -> list[bool]:
    if not programs:
        return []
    with ThreadPoolExecutor(max_workers=_workers()) as pool:
        return list(pool.map(run_program, programs))
