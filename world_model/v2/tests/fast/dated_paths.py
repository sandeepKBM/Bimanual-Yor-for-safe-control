"""Dated result-path guard (pure stdlib, ast). Counts string constants matching results/...YYYY-MM-DD (or results.<pkg>_YYYY-MM-DD module paths) per file.

  python -m world_model.v2.tests.fast.dated_paths --write-baseline | --check
"""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

from world_model.v2.tests.fast import layout_check

PAT = re.compile(r"""results[/.][^"'\s]*20\d\d-\d\d-\d\d""")   # "/" = file path, "." = module path (importlib of a dated results folder)
BASELINE = Path(__file__).with_name("dated_paths_baseline.json")
EXCLUDE = {"core/results.py"}


def scan() -> dict[str, dict[str, int]]:
    res: dict[str, dict[str, int]] = {}
    for rel in layout_check.list_files():
        if not rel.endswith(".py") or rel in EXCLUDE:
            continue
        f = layout_check.V2 / rel
        if not f.exists():
            continue
        try:
            tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        except (SyntaxError, UnicodeDecodeError) as e:
            raise RuntimeError(f"cannot parse {rel}: {e}") from e
        hits: dict[str, int] = {}
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and isinstance(n.value, str):
                for m in PAT.findall(n.value):
                    hits[m] = hits.get(m, 0) + 1
        if hits:
            res[rel] = hits
    return res


def read_baseline() -> dict[str, dict[str, int]]:
    return json.loads(BASELINE.read_text()) if BASELINE.exists() else {}


def write_baseline() -> tuple[int, int]:
    cur = scan()
    BASELINE.write_text(json.dumps(cur, indent=1, sort_keys=True) + "\n")
    return len(cur), sum(sum(v.values()) for v in cur.values())


def check() -> tuple[list[tuple], list[tuple]]:
    cur, base = scan(), read_baseline()
    new, stale = [], []
    for f, d in cur.items():
        for t, c in d.items():
            if c > base.get(f, {}).get(t, 0):
                new.append((f, t, c, base.get(f, {}).get(t, 0)))
    for f, d in base.items():
        for t, c in d.items():
            if c > cur.get(f, {}).get(t, 0):
                stale.append((f, t, c, cur.get(f, {}).get(t, 0)))
    return sorted(new), sorted(stale)


if __name__ == "__main__":
    if "--write-baseline" in sys.argv:
        print("wrote files=%d hits=%d -> %s" % (*write_baseline(), BASELINE))
    else:
        new, stale = check()
        for x in new:
            print("NEW  ", x)
        for x in stale:
            print("STALE", x)
        sys.exit(1 if (new or stale) else 0)
