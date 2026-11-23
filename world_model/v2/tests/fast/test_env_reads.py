"""tests/fast/test_env_reads.py: no code reads a BIMANUAL_* environment variable outside core/config.py (pure; seconds).

A read = `os.environ.get("BIMANUAL_X")`, `os.getenv("BIMANUAL_X")`, `os.environ["BIMANUAL_X"]` not on the left of `=`,
`"BIMANUAL_X" in os.environ`, or a scan of `os.environ` for the prefix.  Setting a variable for a child process is allowed.
Skipped: core/config.py, archive trees, `_snap` copies, and the scripts kept with the measured cards under nero/results/
(records of how a card was made; they stay as they ran).
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

V2 = Path(__file__).resolve().parents[2]
REPO = V2.parents[1]
SKIP = ("world_model/v2/core/config.py", "/archive/", "_snap", "world_model/v2/nero/results/", "world_model/v2/tests/fast/test_env_reads.py")
READ = [
    re.compile(r"""environ\.get\(\s*["']BIMANUAL_"""),
    re.compile(r"""getenv\(\s*["']BIMANUAL_"""),
    re.compile(r"""environ\[\s*["']BIMANUAL_[A-Z0-9_]*["']\s*\](?!\s*=[^=])"""),
    re.compile(r"""["']BIMANUAL_[A-Z0-9_]*["']\s+(not\s+)?in\s+(os\.|__import__\(["']os["']\)\.)?environ"""),
    re.compile(r"""startswith\(\(?\s*["']BIMANUAL"""),
    re.compile(r"""environ\.pop\(\s*["']BIMANUAL_"""),
]


def reads():
    files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "--", "world_model/v2"],
                           cwd=REPO, capture_output=True, text=True, check=True).stdout.split()
    out = []
    for f in files:
        if not f.endswith(".py") or any(s in f for s in SKIP):
            continue
        try:
            text = (REPO / f).read_text()
        except (OSError, UnicodeDecodeError):
            continue
        for i, line in enumerate(text.splitlines(), 1):
            if any(r.search(line) for r in READ):
                out.append(f"{f}:{i}: {line.strip()[:120]}")
    return out


def test_no_env_reads_outside_config():
    hits = reads()
    assert not hits, "read the setting with core.config.config().<field> (or set it with core.config.override):\n" + "\n".join(hits)
