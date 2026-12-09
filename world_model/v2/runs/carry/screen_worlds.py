"""runs/carry/screen_worlds.py -- the Run 3 world screen (USER 11-23 "Screen worlds on truth").  SIMULATION ONLY, no model calls.

  python -m world_model.v2.runs.carry.screen_worlds --task <task> --out DIR [--worlds 0-49] [--take 10] [--procs N] [--resume] [--spec mock:geo:search] [--review-base-clearance-m M]

Pre-registration (written to DIR/PREREG.json BEFORE any world runs):
  plan      the mock oracle (proposer/mock.py, spec mock:geo:oracle): the fixture plan aimed from the TRUE world (no model)
  pipeline  the Run 3 pipeline unchanged (runs/carry/run3_geo -> geom_loop: photos, binder, probes, set, compile, planner, admission rows, carry, score)
  geometry  noise "clean": the measured error table halfwidth_clean.json (MEASURED, n = 40 per field, max half-width <= 7 mm, most < 1 mm).  This stands in for
            "the true world": box_bookcase's admission chain reads the measured set only, and a separate truth-backend chain would duplicate it.
  pass      the world's outcome is "delivered" (admitted, carried, scored as delivered)
  take      the first `take` passing worlds in index order; the mock gate and the live Run 3 use exactly those (DIR/SCREEN.json "selected")
Every screened-out world is listed with its refusal code and reason.
"""
from __future__ import annotations

import argparse
import datetime
import json
import subprocess
from pathlib import Path

from world_model.v2.core.results import finish_run_dir
from world_model.v2.runs.carry import run3_geo as R3

SPEC = "mock:geo:oracle"
SPECS = ("mock:geo:oracle", "mock:geo:search")      # search = the oracle's plan family searched on the run's own set (USER 11-23 "Search + review the 5 mm")
NOISE = "clean"
PASS = "delivered"


def _rev():
    try:
        return subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() or "unknown"
    except Exception as e:                                       # noqa: BLE001
        return f"unknown ({e})"


def prereg(worlds, take, spec=SPEC, review_clr=None, task=None):
    return dict(date=datetime.date.today().isoformat(), ruling="USER 11-23 'Screen worlds on truth'", task=task, worlds=list(worlds), spec=spec, noise=NOISE,
                review_base_clearance_m=review_clr, review_note=None if review_clr is None else "DIAGNOSTIC: not the adopted clearance; never selects worlds for a reported run",
                pass_rule=f"outcome == {PASS!r}", take=int(take), take_rule="the first `take` passing worlds in index order", git_rev=_rev(),
                caveat="geometry = clean measured set (MEASURED half-widths <= 7 mm), not the exact truth; the oracle is the mock's, not a model")


def select(out, worlds, take, task=None):
    rows = []
    for i in worlds:
        f = Path(out) / "worlds" / f"w{i:02d}.json"
        if not f.exists():
            rows.append(dict(world=i, outcome="missing", refused_by=None, why="no record"))
            continue
        d = json.loads(f.read_text())
        ref = d.get("refusal") or {}
        why = ref.get("why") or ""
        ra = (d.get("plan") or {}).get("rejected_attempts") or []
        if ra and ra[-1].get("reasons"):
            why = f"{why} | last rejection ({ra[-1].get('stage')}): {ra[-1]['reasons'][0]}"
        se = (d.get("plan") or {}).get("search") or {}
        rows.append(dict(world=i, outcome=d.get("outcome"), refused_by=d.get("refused_by"), why=str(why)[:400],
                         feasibility_2026_11_20=R3.feasibility_class(i, task), search_checks=len(se.get("tried") or []), search_admitted=se.get("admitted")))
    passing = [r["world"] for r in rows if r["outcome"] == PASS]
    return dict(selected=passing[:take], n_pass=len(passing), passing=passing, enough=len(passing) >= take, rows=rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", required=True, choices=R3.carry_tasks())
    ap.add_argument("--worlds", default="0-49")
    ap.add_argument("--take", type=int, default=10)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--spec", default=SPEC, choices=SPECS)
    ap.add_argument("--review-base-clearance-m", type=float, default=None, help="DIAGNOSTIC: see run3_geo")
    ap.add_argument("--cause", default="", help="why this run exists; written to README.md")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    worlds = R3.parse_worlds(a.worlds)
    pr = out / "PREREG.json"
    if not pr.exists():
        pr.write_text(json.dumps(prereg(worlds, a.take, a.spec, a.review_base_clearance_m, a.task), indent=1))
    R3.main(["--task", a.task, "--worlds", a.worlds, "--spec", a.spec, "--noise", NOISE, "--procs", str(a.procs), "--out", str(out), "--no-finish"] + (["--resume"] if a.resume else [])
            + ([] if a.review_base_clearance_m is None else ["--review-base-clearance-m", str(a.review_base_clearance_m)]))
    sel = select(out, worlds, a.take, a.task)
    (out / "SCREEN.json").write_text(json.dumps(dict(prereg=json.loads(pr.read_text()), **sel), indent=1))
    lines = [f"# Run 3 world screen, task {a.task} ({a.spec}, noise {NOISE}" + ("" if a.review_base_clearance_m is None else f", DIAGNOSTIC base clearance {a.review_base_clearance_m * 1e3:g} mm") + ")", "", f"passing: {sel['n_pass']}/{len(worlds)}; selected (first {a.take}): {sel['selected']}"
             + ("" if sel["enough"] else f"  -- FEWER than {a.take} passed"), "", "| world | outcome | refused_by | 11-20 grasp class | reason |", "|---|---|---|---|---|"]
    lines[-2:] = ["| world | outcome | refused_by | 11-20 grasp class | search checks | admitted knobs | reason |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['world']} | {r['outcome']} | {r['refused_by'] or ''} | {r.get('feasibility_2026_11_20', '')} | {r['search_checks']} | {r['search_admitted'] or ''} | {r['why'].replace('|', '/')[:200]} |"
              for r in sel["rows"]]
    (out / "SCREEN.md").write_text("\n".join(lines) + "\n")
    finish_run_dir(out, cause=a.cause)
    print(f"screen: {sel['n_pass']}/{len(worlds)} delivered; selected {sel['selected']}", flush=True)


if __name__ == "__main__":
    main()
