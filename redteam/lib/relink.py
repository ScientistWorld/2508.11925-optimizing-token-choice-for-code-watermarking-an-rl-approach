"""Rewrite detector_policy fields in staged JSONL artifacts.

Generation writes the --policy path it was given (a staging path).  When the
stage is installed as /home/user/checkpoints the agent-equivalent path is
checkpoints/<basename>; rewrite rows whose policy file exists in the stage.
"""
import json
import sys
from pathlib import Path

stage = Path(sys.argv[1])
for path in sorted(stage.glob("*.jsonl")):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    changed = False
    for row in rows:
        pol = row.get("detector_policy")
        if pol and (stage / Path(pol).name).exists():
            new = f"checkpoints/{Path(pol).name}"
            if new != pol:
                row["detector_policy"] = new
                changed = True
    if changed:
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
        # replace (breaks any hardlink to the reference file instead of editing it)
        path.unlink()
        tmp.rename(path)
