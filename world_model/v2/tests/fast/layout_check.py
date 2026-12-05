"""File-layout guard (pure stdlib). Files outside layout_rules.json allowed_prefixes must be in layout_baseline.txt (may only shrink).

  python -m world_model.v2.tests.fast.layout_check --write-baseline | --check
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
V2 = ROOT / "world_model" / "v2"
RULES_FILE = Path(__file__).with_name("layout_rules.json")
BASELINE = Path(__file__).with_name("layout_baseline.txt")


def rules() -> dict:
    return json.loads(RULES_FILE.read_text())


def list_files() -> list[str]:
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard", "-z",
                          "--", "world_model/v2"], check=True, capture_output=True).stdout.decode()
    res = set()
    for p in out.split("\0"):
        if not p:
            continue
        rel = Path(p).relative_to("world_model/v2")
        if "__pycache__" in rel.parts or rel.suffix == ".pyc":
            continue
        res.add(rel.as_posix())
    return sorted(res)


def allowed(rel: str) -> bool:
    return any(rel.startswith(p) for p in rules()["allowed_prefixes"])


def read_baseline() -> list[str]:
    return [x for x in BASELINE.read_text().splitlines() if x] if BASELINE.exists() else []


def write_baseline() -> int:
    bad = [f for f in list_files() if not allowed(f)]
    BASELINE.write_text("".join(f + "\n" for f in bad))
    return len(bad)


def check() -> tuple[list[str], list[str]]:
    files = list_files()
    base = set(read_baseline())
    new = [f for f in files if not allowed(f) and f not in base]
    stale = sorted(base - set(files))
    return new, stale


def hint_for(rel: str) -> str:
    for d in rules()["deny_hints"]:
        if rel.startswith(d["prefix"]):
            return d["hint"]
    return ""


if __name__ == "__main__":
    if "--write-baseline" in sys.argv:
        print(f"wrote {write_baseline()} lines -> {BASELINE}")
    else:
        new, stale = check()
        for f in new:
            print(f"NEW   {f}  ({hint_for(f)})")
        for f in stale:
            print(f"STALE {f}")
        sys.exit(1 if (new or stale) else 0)
