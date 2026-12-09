"""runs/goldens.py -- golden outputs of four fixed deterministic sim smokes, for the restructure (every move commit must reproduce them).  SIMULATION ONLY.

  python -m world_model.v2.runs.goldens --write [--only carry,rows]   write <dir>/<smoke>.json (+ <smoke>.sha256); refused (exit 2) when <dir> already holds one of them
  python -m world_model.v2.runs.goldens --check [--only ...]          recompute and compare to the written JSON: SAME / DIFF per smoke, exit 1 on any DIFF

Smokes (cheapest existing calls, the arguments the tests use):
  carry      nero/contents/carry.py world_trial(SC.sample_tray_world(2, default_rng(3), fill_max=0.1), "t", branch_backups=False)   (test_carry.test_nominal_tray_carry_ends_in_R)
  base_route envs/table_behind/base_episode.py run_loaded(worlds.behind_world("tray6_behind", 2, nominal=True)[1], box_of(0.25), base="swerve", turn=True)   (the loaded base smoke: line, turn pi, line; base MPC)
  rows       nero/contents/carry_cert.py static_cell + support_row on tray2 and box, the middle cell, world P._world(task, P._seed("e2e", task, 1))   (stack/tests/golden/make_golden.py admission())
  run3_mock  nero/contents/run3_geo.py main(--worlds 0 --spec mock:geo:oracle --noise clean), the world-0 record
Canonical form: floats rounded to 9 significant digits, sorted keys, dict keys as str; every excluded key is listed in "_excluded".
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
os.environ.setdefault("BIMANUAL_NO_NETWORK", "1")

from world_model.v2.core.results import GOLDEN_STORE  # noqa: E402

GOLDEN_DIR = Path(GOLDEN_STORE)
SMOKES = ("carry", "base_route", "rows", "run3_mock", "run3_mock_w2")
SIG = 9

# keys dropped anywhere in a record (wall-clock, paths, host, date, process); extended per smoke
EXCLUDE_COMMON = {"wall_s", "capture_wall_s", "t_wall", "wall", "elapsed", "elapsed_s", "time_s_wall", "t_wall_s", "timestamp", "date", "host", "hostname", "pid", "tb", "git_rev", "git"}


ROOT = str(Path(__file__).resolve().parents[3])
SUBST = [(ROOT, "<root>")]                                       # run3_mock appends its scratch dir


def _round(x):
    if x == 0 or not math.isfinite(x):
        return x
    return float(f"{x:.{SIG - 1}e}")


def canon(x, exclude, dropped):
    """JSON-safe canonical copy: np types -> python, floats to SIG digits, keys to str, `exclude` keys dropped (recorded in `dropped`)."""
    import numpy as np
    import dataclasses
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            ks = k if isinstance(k, str) else repr(k)
            if ks in exclude:
                dropped.add(ks)
                continue
            out[ks] = canon(v, exclude, dropped)
        return out
    if isinstance(x, (list, tuple)):
        return [canon(v, exclude, dropped) for v in x]
    if isinstance(x, (set, frozenset)):
        return sorted((canon(v, exclude, dropped) for v in x), key=repr)
    if isinstance(x, np.ndarray):
        return canon(x.tolist(), exclude, dropped)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return canon(float(x), exclude, dropped)
    if isinstance(x, str):
        for pre, tag in SUBST:                       # absolute paths: the checkout root and the run's scratch dir are not part of the numbers
            x = x.replace(pre, tag)
        return x
    if isinstance(x, bool) or x is None or isinstance(x, int):
        return x
    if isinstance(x, float):
        return _round(x) if math.isfinite(x) else repr(x)
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return canon({f.name: getattr(x, f.name) for f in dataclasses.fields(x)}, exclude, dropped)
    if isinstance(x, Path):
        return "<path>"
    return repr(x)


# ------------------------------------------------------------------------------------------------------------------------------ the four smokes
def smoke_carry():
    import numpy as np
    from world_model.v2.backends.carry import carry as CR
    from world_model.v2.backends.scenes import contents as SC
    w = SC.sample_tray_world(2, np.random.default_rng(3), fill_max=0.1)
    return CR.world_trial(w, "t", branch_backups=False), set()


def smoke_base_route():
    from world_model.v2.envs.table_behind import base_episode as SM
    from world_model.v2.envs.table_behind import worlds as SMW
    _, w = SMW.behind_world("tray6_behind", 2, nominal=True)         # the fixed test scene (nominal geometry), world 2 of the e2e list
    from world_model.v2.core import base_box as BX
    return SM.run_loaded(w, BX.box_of(0.25), base="swerve", turn=True), set()


def smoke_rows():
    from world_model.v2.backends.carry import probe as P
    from world_model.v2.backends.carry import carry_cert as CC
    out = {}
    for task in ("tray2", "box"):
        cs = CC.cells(task)
        cell = tuple(cs[len(cs) // 2][0])
        seed = P._seed("e2e", task, 1)
        world = P._world(task, seed)
        spec = CC.cell_spec(task, cell)
        out[task] = dict(cell=list(cell), world_seed=seed,
                         static_cell=CC.static_cell(task, cell, world, planner="scripted"),
                         support_row=CC.support_row(task, spec, spec.contents, world, None))
    return out, set()


def smoke_run3_mock(world=0):
    """one Run 3 geometry world with the oracle mock proposer: world 0 is refused at the grasp (rounds); world 2 carries."""
    from world_model.v2.runs.carry import run3_geo as R3
    base = Path(tempfile.mkdtemp(prefix="goldens_run3_", dir=os.environ.get("TMPDIR") or None))
    SUBST.insert(0, (str(base), "<tmp>"))
    env0 = dict(os.environ)                                    # the smoke sets a temp plan cache (and whatever the run sets): restored below so a later smoke in this process does not read it
    os.environ["BIMANUAL_PLAN_CACHE"] = str(base / "plancache")
    out = base / "run"
    try:
        R3.main(["--task", "box_bookcase", "--worlds", str(world), "--spec", "mock:geo:oracle", "--noise", "clean", "--out", str(out)])
    finally:
        for k in set(os.environ) - set(env0):
            del os.environ[k]
        os.environ.update(env0)
    rec = json.loads((out / "worlds" / f"w{world:02d}.json").read_text())
    return rec, {"out_dir"}


FUNS = dict(carry=smoke_carry, base_route=smoke_base_route, rows=smoke_rows, run3_mock=smoke_run3_mock,
            run3_mock_w2=lambda: smoke_run3_mock(2))


def compute(name):
    t0 = time.time()
    raw, extra = FUNS[name]()
    dropped = set()
    doc = canon(raw, EXCLUDE_COMMON | extra, dropped)
    return dict(smoke=name, sig_digits=SIG, _excluded=sorted(dropped | extra | EXCLUDE_COMMON), data=doc), time.time() - t0


def dumps(doc):
    return json.dumps(doc, sort_keys=True, indent=1, ensure_ascii=True) + "\n"


def first_diffs(a, b, path="", out=None, n=8):
    out = [] if out is None else out
    if len(out) >= n:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: missing in {'written' if k not in a else 'new'}")
            else:
                first_diffs(a[k], b[k], f"{path}/{k}", out, n)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (u, v) in enumerate(zip(a, b)):
            first_diffs(u, v, f"{path}[{i}]", out, n)
    elif a != b:
        out.append(f"{path}: {str(a)[:60]} != {str(b)[:60]}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    ap.add_argument("--only", default=",".join(SMOKES))
    ap.add_argument("--dir", default=str(GOLDEN_DIR))
    a = ap.parse_args(argv)
    names = [s for s in a.only.split(",") if s]
    bad = [s for s in names if s not in FUNS]
    if bad:
        ap.error(f"unknown smoke {bad}; choose from {SMOKES}")
    gd = Path(a.dir)
    if a.write:                                                   # a store is written once: a re-baseline goes to a NEW folder (and GOLDEN_DIR moves to it)
        have = [s for s in names if (gd / f"{s}.json").exists()]
        if have:
            print(f"refused: {gd} already holds {have}; write a new store with --dir <new folder>", file=sys.stderr, flush=True)
            return 2
    rc = 0
    for name in names:
        doc, wall = compute(name)
        text = dumps(doc)
        sha = hashlib.sha256(text.encode()).hexdigest()
        p = gd / f"{name}.json"
        if a.write:
            gd.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
            (gd / f"{name}.sha256").write_text(f"{sha}  {name}.json\n")
            print(f"{name}: WROTE sha256={sha[:16]} wall={wall:.1f}s", flush=True)
        else:
            if not p.exists():
                print(f"{name}: DIFF (no written golden {p}) wall={wall:.1f}s", flush=True)
                rc = 1
                continue
            old = p.read_text()
            if old == text:
                print(f"{name}: SAME sha256={sha[:16]} wall={wall:.1f}s", flush=True)
            else:
                print(f"{name}: DIFF wall={wall:.1f}s; first differing keys: {first_diffs(json.loads(old), json.loads(text))}", flush=True)
                rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
