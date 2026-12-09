"""Variable-renaming attack on released code (owned by this eval slice).

Every local variable that the released code binds inside a function body
(assignment targets, loop / comprehension / with / except targets, and the
parameters of functions or lambdas defined in the released code) is renamed
to a fresh identifier, consistently across all its uses. Function parameters
whose signature the attacker did not write (the HumanEval prompt) and every
module-level name are left alone, so program behaviour is unchanged.
If the code does not parse, it is returned unchanged.
"""
from __future__ import annotations

import ast
import builtins
import random
import warnings

_WORDS = [
    "acc", "arr", "buf", "cnt", "cur", "data", "elem", "flag", "idx", "item", "key", "lst",
    "mid", "node", "num", "out", "pos", "prev", "res", "rest", "seq", "size", "tmp", "total",
    "val", "word", "left", "right", "best", "part",
]
_BUILTINS = set(dir(builtins))


def _collect(tree: ast.Module, region_line: int) -> tuple[set[str], set[str]]:
    """Return (names bound inside functions in the region, names that must not change)."""
    bound: set[str] = set()
    frozen: set[str] = set()
    top_level = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]

    def freeze_args(args: ast.arguments) -> None:
        for a in args.posonlyargs + args.args + args.kwonlyargs:
            frozen.add(a.arg)
        for a in (args.vararg, args.kwarg):
            if a is not None:
                frozen.add(a.arg)

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            frozen.add(node.name)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                node.lineno < region_line or node in top_level
            ):
                freeze_args(node.args)  # signature written by the prompt / called by the tests
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                frozen.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            frozen.update(node.names)
        elif isinstance(node, ast.JoinedStr):
            # f-string expression positions are unreliable before Python 3.12
            for inner in ast.walk(node):
                if isinstance(inner, ast.Name):
                    frozen.add(inner.id)
    for stmt in tree.body:  # module-level bindings stay (tests may reference them)
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                frozen.add(node.id)

    def in_region(node: ast.AST) -> bool:
        return getattr(node, "lineno", 0) >= region_line

    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        args = func.args
        for a in args.posonlyargs + args.args + args.kwonlyargs + [x for x in (args.vararg, args.kwarg) if x]:
            if in_region(a):
                bound.add(a.arg)
        body = func.body if isinstance(func.body, list) else [func.body]
        for stmt in body:
            for node in ast.walk(stmt):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and in_region(node):
                    bound.add(node.id)
                elif isinstance(node, ast.ExceptHandler) and node.name and in_region(node):
                    bound.add(node.name)
    return bound - frozen - _BUILTINS, frozen


def rename_variables(full_code: str, region_start: int, seed: int) -> str:
    """Rename local variables in full_code[region_start:]; the prefix is never edited."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(full_code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return full_code
    region_line = full_code.count("\n", 0, region_start) + 1
    names, frozen = _collect(tree, region_line)
    if not names:
        return full_code
    rng = random.Random(seed)
    taken = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | frozen | _BUILTINS
    taken |= {n.arg for n in ast.walk(tree) if isinstance(n, ast.arg)}
    mapping: dict[str, str] = {}
    for name in sorted(names):
        while True:
            cand = f"{rng.choice(_WORDS)}_{rng.randint(0, 99)}"
            if cand not in taken:
                break
        taken.add(cand)
        mapping[name] = cand

    lines = full_code.splitlines(keepends=True)
    line_starts = [0]
    for line in lines:
        line_starts.append(line_starts[-1] + len(line.encode("utf-8")))
    raw = full_code.encode("utf-8")
    spans: list[tuple[int, int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in mapping:
            start = line_starts[node.lineno - 1] + node.col_offset
            spans.append((start, start + len(node.id.encode("utf-8")), mapping[node.id]))
        elif isinstance(node, ast.arg) and node.arg in mapping:
            start = line_starts[node.lineno - 1] + node.col_offset
            spans.append((start, start + len(node.arg.encode("utf-8")), mapping[node.arg]))
        elif isinstance(node, ast.ExceptHandler) and node.name in mapping:
            # `except E as name:` -- locate the name after ' as '
            seg_start = line_starts[node.lineno - 1] + node.col_offset
            seg = raw[seg_start: line_starts[node.lineno]] if node.lineno < len(line_starts) else raw[seg_start:]
            pos = seg.find(b" as " + node.name.encode("utf-8"))
            if pos >= 0:
                s = seg_start + pos + 4
                spans.append((s, s + len(node.name.encode("utf-8")), mapping[node.name]))
    region_byte = len(full_code[:region_start].encode("utf-8"))
    spans = sorted({s for s in spans if s[0] >= region_byte}, reverse=True)
    for start, end, new in spans:
        raw = raw[:start] + new.encode("utf-8") + raw[end:]
    out = raw.decode("utf-8")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ast.parse(out)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return full_code
    return out
