"""data/base_drift_tubeon.py -- tube-ON, carry-like logged base drives (USER 2026-12-15 "Fix the model first").  Same drive record as data/base_drift_data (tracked parts G0 / P1-P3 of an HPP carry through
runs/hpp_wb_smoke, trace columns of robots/yor_base/drive), but:
  * the tube rows are ON (hpp_wb_smoke --tube 1: the base speed is limited by v_allow(r(s)) and the run-time clock slows / stops at the tube wall), under the CARD envelope (the regression is what this data fits);
  * the plan box is core/base_box.box_of(cmd) limited by the kinodynamic caps at the planning mass (backends/base_kino_caps.plan_box; the prior's upper end: the true mass is never given);
  * the tube is attached by planners/tube_attach.attach_tubes (hpp_wb_smoke --tube 1) on the TRUE scene (no set, load margin 0): the data are about the tracker, not about the set margin;
  * the carried mass levels are inside the task's contents prior (envs/box_stand/task.yaml prior lo 0.5, hi 5.0 kg).
Drives: every HPP plan folder of the plan set PLAN_SET (core/results.BASE_DRIFT_TUBEON_PLAN_SETS) that holds a complete solution x contents levels x the speed commands (the planner picks v <= cmd by the tube; the forced levels cap it).
CLI: gen | fit | table.   Resume-safe (data/base_drift_data._done), atomic per drive, MANIFEST.sha256, split by DRIVE (backends/base_drift_model.split_of)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from world_model.v2.core import results as RES
from world_model.v2.data import base_drift_data as BD

KG_LEVELS = (0.5, 2.5, 4.5)                   # ASSUMED: contents masses [kg], inside the task prior [0.5, 5.0] (envs/box_stand/task.yaml; 5 levels in the first launch, 3 after the plan set grew to 11); 5.0 itself is not run
TASK = "box_stand"


PLAN_SET = "grown_s6"      # core/results.BASE_DRIFT_TUBEON_PLAN_SETS key; "grown" = erratum 2's plans (all refused at P2 by the card tube)


def plans(plan_set=None):
    """-> [dict(label, sol_dir, world, nominal)] of every complete HPP plan under the named plan set's roots (G0-G2, P1-P3 present)."""
    out = []
    for root, nominal in RES.BASE_DRIFT_TUBEON_PLAN_SETS[plan_set or PLAN_SET]:
        for d in sorted(Path(root).glob("box_stand_w*_clean")):
            f = d / "solution.json"
            if not f.exists():
                continue
            try:
                sol = json.loads(f.read_text())
            except ValueError:
                continue
            if not all(k in (sol.get("parts") or {}) for k in ("G0", "G1", "G2", "P1", "P2", "P3")):
                continue
            w = int(d.name.split("_w")[1].split("_")[0])
            out.append(dict(label=f"{'n' if nominal else 'w'}{w}", sol_dir=str(d), world=w, nominal=int(nominal)))
    return out


def jobs():
    J = []
    for pl in plans():
        for kg in KG_LEVELS:
            for c in BD.SPEEDS:
                J.append(dict(src="track", design="bundle", tube=1, drive_id=f"TT-{pl['label']}-kg{kg:g}-c{c:g}", task=TASK, world=pl["world"], nominal=pl["nominal"], sol_dir=pl["sol_dir"],
                              contents_kg=kg, cmd=c, box=BD._bundle_box(c)))
    return J


def smoke_jobs():
    J = jobs()
    pick = [j for j in J if j["contents_kg"] == 2.5 and j["cmd"] == 0.1][:1] + [j for j in J if j["contents_kg"] == 4.5 and j["cmd"] == 0.05][:1]
    return pick


def prereg(out, J, smoke=False):
    n_pl = len({j["sol_dir"] for j in J})
    txt = f"""# Pre-registration: tube-ON carry-like base drift data (simulation only; written before any drive ran)

Written 2026-12-15, code `{BD._git_head()}` (branch wp-drift-1215).  Purpose (USER "Fix the model first"): the drift model of the base tracker must be fitted on drives that look like the deployed carry:
tracked HPP parts (G0, P1-P3) of box_stand plans, the tube rows ON, the kinodynamic caps in the plan box, masses inside the task prior.

## Design (fixed before the run)
- Plans ({n_pl}): every complete HPP solution under core/results.BASE_DRIFT_TUBEON_PLAN_ROOTS (nominal fixed scene world 0; drawn worlds 1 and the fresh solves of 0, 2, 5-9 that planned).  World 3 (hpp no_junction)
  and 4 (grasp_unreachable) have no plan and are not run.  Plans are not re-solved per drive.
- Contents masses {list(KG_LEVELS)} kg (ASSUMED levels inside the prior [0.5, 5.0] kg of envs/box_stand/task.yaml, tag ASSUMED user-approved 11-02); carried mass = contents + 0.25 kg crate.  4.5 kg contents is inside the prior;
  it is above the 3 kg datasheet payload rating of ONE arm (config.MANUAL), the box is held by two arms (reported, not decided here).
- Speed commands {list(BD.SPEEDS)} m/s = the top of box_of(x) (v = a = x, w = alpha = min(2x, 1.57)): 0.1 = the planner's own choice (the tube limits v <= 0.1 along the path), 0.025 / 0.05 / 0.075 = forced lower caps.
- Tube: ON, card envelope (backends/tube_clearance.error_model with the fitted file ignored), map error 0 (true scene), CLEARANCE_MIN 5 mm, e_arm = the MEASURED arm-track card.
- Caps: backends/base_kino_caps.plan_box at the planning mass (the prior's upper end + crate).  Recorded in every drive.
- Drives: {len(J)} (plans x masses x speeds).  One drive = one whole carry; its base parts G0, P1, P2, P3 each keep the per-step trace (robots/yor_base/drive.TRACE_COLS).
- Labels: a drive that stops (tube wall, U flag) is KEPT and labelled; a refused plan (tube_too_thin) is kept as status `refused` (a result, not fitted).
- Split: sha256(drive_id) mod 10: 0-5 train, 6-7 calibration, 8-9 test (by drive).  The conformal bound is calibrated on tube-on TRACKED drives only.
- Not claimed: a hardware error model.  The truth pose is the sim pose (no sensing noise).  Designed drives are not an i.i.d. sample of deployment; exchangeability is ASSUMED.

## Stopping rule
All {len(J)} jobs run once (error records retried once on resume).  No drive is dropped for its result.
"""
    (Path(out) / "PREREG.md").write_text(txt)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("gen", "table"))
    ap.add_argument("--out", default=RES.BASE_DRIFT_TUBEON_DIR)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "gen":
        BD.generate(a.out, a.procs, a.smoke, a.limit, jobs=smoke_jobs() if a.smoke else jobs(), prereg_fn=prereg)
    else:
        J = jobs()
        print(len(J), "jobs;", len(plans()), "plans:", [p["label"] for p in plans()])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
