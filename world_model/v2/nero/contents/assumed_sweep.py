"""nero/contents/assumed_sweep.py -- sweeps of the performance knobs and distributions behind the safety bounds, on HELD-OUT box_bookcase worlds.  SIMULATION ONLY, CPU, no network, no LLM.   (P3, 11-21)

  python -m world_model.v2.nero.contents.assumed_sweep <sub> --worlds 100-149 --procs N --out DIR [--no-resume] [sub options]
  subs: heldout | grasp_settle | base_samples | redraw | bind | plan_now | errbox_class | safety_dists | summarize

Why: docs/status/assumed_inventory_2026-11-21.md lists every ASSUMED value of the box_bookcase pipeline.  The ones that only cost time (performance) are swept here on worlds the MEASURED tables
were NOT built on; the safety bounds are only MEASURED here (distributions), never chosen.  Every sweep reports n, p50 / p95 / max over n and what the data leaves out.

Machinery (all subs): one JSON per job in <out>/<sub>/jobs/<key>.json (atomic: .tmp then os.replace); a job whose file parses is skipped unless --no-resume; a leftover .tmp is deleted;
threads pinned to 1; spawn Pool(--procs, maxtasksperchild=3) (--procs 1 runs in this process); a job never raises (the error is the record).  <out>/<sub>/SUMMARY.md + summary.json are written
from the job files by the pure summarizers (python -m ... summarize --sub <sub> --out DIR rebuilds them).
Knob values are PARAMETERS of a job; the worker monkeypatches the module constant inside its own process (never an env var, never the repo).  Worlds: held-out = indices NOT in 0..49 (the error
tables of nero/results/geom_noise_2026-11-19, the 2026-11-20 grasp-alternatives classes and the mock fixtures use 0..49) and not an E1 world (nero/base/end_error_card.BASE_MOVE_WORLDS);
default 100-149.  `heldout` checks that and classifies each world (default grasp | pre-grasp base move | none) into <out>/heldout/classes.json, which the other subs read (--classes).

What each sub measures (n = jobs; the unit is stated in each summary):
  grasp_settle  only for cells whose pre-grasp records ADMIT (others: recorded skipped with the refusing row).  Per executed grasp: arm path deviation (nero/contents/arm_track.py), executed min clearance,
                contacts -> <out>/grasp_settle/CARD.json (the arm_track card).  One long TCP-error trace at the end of the approach (dt 0.01 s) of the executed grasp (CarryEpisode start free -> executor._run_grasp), post-processed for every
                (GRASP_SETTLE_MAX_S, GRASP_POLL_S): reached?, settle time, wall.  Also the claw TCP error at the grasp (the safety distribution of CAPTURE_MARGIN_M).
  base_samples  adapters/grasp_rows.grasp_rows with the base end-pose box sampled at N = 9 (nominal + 8 corners, as built) | 25 | 81 points (nested: the 9, then Halton points inside the
                MEASURED tucked L1 / L2 box); rows that flip ok -> refused with more samples; wall.
  redraw        tilt_measure.set_members redraw counts (natural sets: truth +- the MEASURED zed2i_lab half-widths; stress sets: the crate size interval widened below 0, ASSUMED stress).
  bind          adapters/geom_bind.bind_from_views on fixture boxes of the held-out world perturbed by the MEASURED Sonnet step-10 box errors, per BIND_FRAC (FULL_FRAC fixed).
  plan_now      geom_loop.run_world_geo with mock:geo:oracle / mock:geo:queries / two scripted stand-ins that keep asking for more geometry, per MAX_PLAN_NOW.
  errbox_class  the E1 error box per (arms, level) vs per route class (|line|, |turn|, segments) from E1 runs.jsonl: widths and grasp-row admit rate on the held-out worlds under each box.
  safety_dists  measure only: claw TCP error at the grasp (from grasp_settle jobs) + the E1 tucked box -> CAPTURE_MARGIN_M; the crate-pose error distribution of the M7 study ->
                the COM yaw bound and the support-row double count.  No value is chosen.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import re
import sys
import time
import traceback
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("BIMANUAL_NO_NETWORK", "1")                       # existing switch: no LLM call can leave this process

import numpy as np  # noqa: E402

SCHEMA = "assumed_sweep/1"
TASK = "box_bookcase"
GOAL = "counter2"                      # = stack.tasks.task(TASK).goal_support (read lazily where used)
V2 = Path(__file__).resolve().parents[2]
ROOT = V2.parents[1]
IN_SAMPLE = frozenset(range(50))       # worlds the MEASURED tables / the 2026-11-20 grasp classes / the mock fixtures were built on
DEFAULT_WORLDS = "100-149"
E1_RUNS_DEFAULT = Path("/common/home/ss5772/.tmp/claude-1905239669/-common-users-ss5772-bimanual/11ef0d6a-cd13-4f5b-ab60-b0fd2fa712c1/scratchpad/e1_full/runs.jsonl")
STEP10_ROWS = Path("/common/users/ss5772/downloads/bimanual/2026-11-20_box_score_step10/03_rows.jsonl")
DATA_DIR = V2 / "nero" / "results" / "assumed_sweep_2026-11-21"
BOX_MODEL = DATA_DIR / "box_error_model.json"
M7_RUNS = V2 / "nero" / "results" / "geom_noise_2026-11-19" / "fill_1120b" / "runs"
M7_HW = V2 / "nero" / "results" / "geom_noise_2026-11-19" / "fill_1120b" / "halfwidth_zed2i_lab.json"

# sweep grids (the user's lists; ASSUMED grids of THIS tool, not of the pipeline)
SETTLE_MAX_GRID = (2.0, 4.0, 6.0, 10.0, 15.0)
POLL_GRID = (0.01, 0.02, 0.05, 0.1)
TRACE_DT_S = 0.01                      # = the finest POLL of the grid: every coarser poll is a subsample of the trace
TRACE_MAX_S = 15.0                     # = the largest GRASP_SETTLE_MAX_S of the grid
TRACE_POST_S = 0.5                     # the trace ends this long after the first entry into the tolerance (a later grid time counts as reached if the whole window stayed inside)
N_GRID = (9, 25, 81)
REDRAW_CAPS = (100, 300, 1000, 3000)
BIND_GRID = (0.4, 0.5, 0.6, 0.7, 0.8)
PLAN_NOW_GRID = (0, 1, 2)
STRESS_A = (0.1, 0.5, 1.0, 3.0)        # ASSUMED stress: crate size interval lower end = -a * upper end


# ------------------------------------------------------------------------------------------------------------------------------ pure helpers
def parse_worlds(s):
    out = []
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def pct(v, q):
    v = [float(x) for x in v if x is not None and math.isfinite(float(x))]
    return float(np.percentile(v, q)) if v else None


def stats(v):
    """-> dict(n, p50, p95, max, min) over the finite values (max over n, never a bound)."""
    v = [float(x) for x in v if x is not None and math.isfinite(float(x))]
    if not v:
        return dict(n=0, p50=None, p95=None, max=None, min=None)
    return dict(n=len(v), p50=float(np.percentile(v, 50)), p95=float(np.percentile(v, 95)), max=float(max(v)), min=float(min(v)))


def fmt(x, nd=3):
    return "-" if x is None else (f"{x:.{nd}g}" if isinstance(x, float) else str(x))


def st_row(s, nd=3):
    return f"n={s['n']} p50 {fmt(s['p50'], nd)} p95 {fmt(s['p95'], nd)} max {fmt(s['max'], nd)}"


def check_heldout(worlds, e1_worlds=()):
    """-> list of the reasons why `worlds` is not a held-out set (empty = held out): any index in 0..49 or in the E1 worlds."""
    bad = []
    ins = sorted(set(worlds) & IN_SAMPLE)
    if ins:
        bad.append(f"worlds {ins} are in 0..49 (the error tables, the grasp-alternatives classes and the mock fixtures were built on them)")
    e1 = sorted(set(worlds) & set(e1_worlds))
    if e1:
        bad.append(f"worlds {e1} are E1 worlds (the end-pose error card was measured on them)")
    return bad


def sample_set(box, n):
    """[(dx m, dy m, dyaw deg)]: n base end-pose samples of `box` ({dx_m, dy_m, dyaw_deg: (lo, hi)}).  The first 9 are grasp_rows.corners(box) (nominal + the 8 corners); the rest Halton points (bases 2, 3, 5)
    inside the box, so the sets are NESTED (9 within 25 within 81).  n < 9 -> the first n."""
    pts = [(0.0, 0.0, 0.0)]
    for c in itertools.product(box["dx_m"], box["dy_m"], box["dyaw_deg"]):      # = adapters/grasp_rows.corners (a test keeps them equal; no call to it: the worker patches it)
        c = tuple(float(v) for v in c)
        if c not in pts:
            pts.append(c)
    ks = ("dx_m", "dy_m", "dyaw_deg")

    def halton(i, b):
        f, r = 1.0, 0.0
        while i > 0:
            f /= b
            r += f * (i % b)
            i //= b
        return r
    i = 1
    while len(pts) < n:
        u = [halton(i, b) for b in (2, 3, 5)]
        pts.append(tuple(float(box[k][0] + ui * (box[k][1] - box[k][0])) for k, ui in zip(ks, u)))
        i += 1
    return pts[:n]


def settle_table(mm, deg, max_grid=SETTLE_MAX_GRID, poll_grid=POLL_GRID, tol_mm=1.0, tol_deg=1.0, dt=TRACE_DT_S, complete=True, post_s=TRACE_POST_S):
    """post-process ONE trace (mm[k], deg[k] = the claw TCP error after k*dt s of waiting, k = 0 is the end of the approach) for every (GRASP_SETTLE_MAX_S, GRASP_POLL_S).
    The executor loop: check at waited = 0, then run POLL and check again, while not reached and waited < MAX.  Grid times n*POLL (n = 0 .. round(MAX/POLL)); reached at the first grid time whose
    sample is inside both tolerances.  A grid time beyond the trace end counts as reached when the trace ended after an entry AND its last `post_s` s were all inside (stated assumption);
    complete False (trace cut at TRACE_MAX_S before any entry) -> not reached.
    -> {f"{MAX}/{POLL}": dict(reached, settle_s, err_mm, err_deg)}."""
    inside = [(a <= tol_mm and b <= tol_deg) for a, b in zip(mm, deg)]
    n = len(inside)
    tail_ok = n > 0 and complete and all(inside[max(0, n - 1 - int(round(post_s / dt))):])
    out = {}
    for mx in max_grid:
        for pl in poll_grid:
            kmax = int(round(mx / pl))
            res = dict(reached=False, settle_s=None, err_mm=None, err_deg=None)
            for j in range(kmax + 1):
                k = int(round(j * pl / dt))
                if k >= n:
                    if tail_ok:
                        res = dict(reached=True, settle_s=round(j * pl, 4), err_mm=mm[-1], err_deg=deg[-1])
                    else:
                        res = dict(reached=False, settle_s=None, err_mm=mm[-1], err_deg=deg[-1])
                    break
                if inside[k]:
                    res = dict(reached=True, settle_s=round(j * pl, 4), err_mm=mm[k], err_deg=deg[k])
                    break
                res = dict(reached=False, settle_s=None, err_mm=mm[k], err_deg=deg[k])
            out[f"{mx:g}/{pl:g}"] = res
    return out


def class_of_route(route, line_bins=(0.1, 0.3, 0.6), turn_bins=(15.0, 60.0, 120.0)):
    """the route class of an E1 / plan route [(kind, value)]: (line bin, turn bin, n segments) from max |line| (line | shift) in m and max |turn| in deg.  Bin k = first edge >= the value, else len(edges)."""
    ln = max([abs(float(v)) for k, v in route if k in ("line", "shift")] or [0.0])
    tn = max([abs(float(v)) for k, v in route if k == "turn"] or [0.0])
    li = next((i for i, e in enumerate(line_bins) if ln <= e + 1e-12), len(line_bins))
    ti = next((i for i, e in enumerate(turn_bins) if tn <= e + 1e-12), len(turn_bins))
    return dict(line_bin=li, turn_bin=ti, n_seg=len(route), key=f"L{li}T{ti}", line_max_m=ln, turn_max_deg=tn)


def box_of_errs(errs):
    """symmetric max |error| box over n runs per axis (as nero/base/end_error_card._box): {dx_m: [-m, m], ...}."""
    ks = ("dx_m", "dy_m", "dyaw_deg")
    return {k: [-m, m] for k in ks for m in [max(abs(e[k]) for e in errs)]}


def edge_errors(reply_box, truth_box):
    """(du0, dv0, du1, dv1) of a reply box vs the truth box, each divided by the truth box width (u) / height (v)."""
    w, h = truth_box[2] - truth_box[0], truth_box[3] - truth_box[1]
    return [(reply_box[0] - truth_box[0]) / w, (reply_box[1] - truth_box[1]) / h, (reply_box[2] - truth_box[2]) / w, (reply_box[3] - truth_box[3]) / h]


def perturb_box(box, err, size):
    """the fixture box moved by a measured relative edge error `err` (edge_errors form), clipped to the image `size` (w, h).  None when the result is empty (u0 >= u1 or v0 >= v1)."""
    w, h = box[2] - box[0], box[3] - box[1]
    nb = [box[0] + err[0] * w, box[1] + err[1] * h, box[2] + err[2] * w, box[3] + err[3] * h]
    nb = [min(max(nb[0], 0.0), size[0]), min(max(nb[1], 0.0), size[1]), min(max(nb[2], 0.0), size[0]), min(max(nb[3], 0.0), size[1])]
    if nb[0] >= nb[2] - 1 or nb[1] >= nb[3] - 1:
        return None
    return [int(round(x)) for x in nb]


def redraw_counts(bnd, seeds, size_fields=("sx", "sy", "sz"), cap=10 ** 9):
    """pure stress version of tilt_measure.set_members' redraw loop: per seed, the number of consecutive redraws before every size field of every entity is > 0 (the SIZE fields only are drawn:
    the rule does not depend on the others).  bnd = {entity: {field: (lo, hi)}}.  A seed that exceeds `cap` redraws gets cap + 1."""
    fl = [(lo, hi) for e in bnd.values() for f, (lo, hi) in e.items() if f in size_fields]
    lo = np.array([a for a, _ in fl])
    hi = np.array([b for _, b in fl])
    out = []
    for s in seeds:
        rng = np.random.default_rng(int(s))
        n = 0
        while True:
            if np.all(rng.uniform(lo, hi) > 0.0):
                break
            n += 1
            if n > cap:
                break
        out.append(n)
    return out


def _pin_threads():
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"


def write_atomic(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1, default=float) + "\n")
    os.replace(tmp, path)


def load_job(path):
    try:
        d = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) and d.get("schema") == SCHEMA else None


# ------------------------------------------------------------------------------------------------------------------------------ plan acquisition (shared by the grasp subs)
def _cells(max_cells):
    """the 2026-11-20 grasp-alternatives base grid (dx, dy in -0.20..0.20 step 0.05 m; dyaw -15..15 step 5 deg; ASSUMED grid of that scan), nominal removed, ordered by (|dx|+|dy|, |dyaw|), first max_cells."""
    g = [round(-0.20 + 0.05 * i, 2) for i in range(9)]
    cells = [(dx, dy, yaw) for dx in g for dy in g for yaw in (-15, -10, -5, 0, 5, 10, 15) if not (dx == 0 and dy == 0 and yaw == 0)]
    cells.sort(key=lambda c: (abs(c[0]) + abs(c[1]), abs(c[2]), c))
    return cells[:max_cells]


def cell_route(w0, cell):
    """the pre-grasp route that moves the base by the world-frame offset `cell` = (dx m, dy m, dyaw deg): turn to the drive direction, line, turn to the final yaw (as stack/proposer/mock._oracle_plan)."""
    from world_model.v2.adapters import base_sweep as BSW
    c0 = BSW.start_pose(w0)
    dx, dy, dyaw = (float(v) for v in cell)
    rt = []
    if abs(dx) + abs(dy) > 1e-9:
        phi = math.degrees(math.atan2(dy, dx)) - math.degrees(c0[2])
        phi = (phi + 180.0) % 360.0 - 180.0
        rt = [("turn", round(phi, 4)), ("line", round(math.hypot(dx, dy), 4))]
        back = (dyaw - phi + 180.0) % 360.0 - 180.0
    else:
        back = dyaw
    if abs(back) > 1e-9:
        rt.append(("turn", round(back, 4)))
    return tuple(rt)


def _plan_dict(w, pre_route, arms):
    """the proposer's plan for world `w` (copy of adapters/tests/test_pregrasp_world_gate._plan_dict): [base_move(pre_route, arms)] -> grasp -> lift -> base_move -> insert -> place -> release."""
    import numpy as np
    from world_model.v2.adapters import base_sweep as BSW
    from world_model.v2.planners import base_route as BR
    from world_model.v2.planners import closed_chain as CCP
    from world_model.v2.stack.proposer import mock as MK
    wpl = CCP.planning_world_route(w, pre_route) if pre_route is not None else w
    _, dwp = CCP.default_waypoint_form(TASK, wpl)
    (after, broute, lv), = dwp.base
    p1 = BSW.start_pose(wpl)
    R = BR.rot(BR.route_end(p1, broute)[2] - p1[2])
    xy = R @ np.array(dwp.deltas[1][:2])
    steps = ([dict(skill="base_move", args=dict(route=[{k: v} for k, v in pre_route], arms=arms), why="move to the grasp base pose")] if pre_route is not None else []) + [
             dict(skill="grasp", args=dict(side="same", roll_deg=None, pitch_deg=0.0), why="grasp"),
             dict(skill="lift", args=dict(dz=dwp.deltas[0][2]), why="lift"),
             dict(skill="base_move", args=dict(route=[{k: v} for k, v in broute]), why="route"),
             dict(skill="move", args=dict(dx=round(float(xy[0]), 6), dy=round(float(xy[1]), 6), dz=0.0), why="insert"),
             dict(skill="place", args=dict(support="bookcase_l1"), why="place"),
             dict(skill="release", args={}, why="let go")]
    return dict(phenomena=MK.fixture_plan_v2(TASK)["phenomena"], probes=[dict(skill="weigh")], steps=steps,
                recoveries={str(i): [dict(skill="hold", args={})] for i in range(6 if pre_route is not None else 5)}, fallback=[dict(skill="let_go", args={})])


def compile_world(w, pre_route=None, arms="tucked", level="L1"):
    """-> CompiledPlan of the default grasp (pre_route None) or of the pre-grasp base move; raises on a refusal (PlanRejected / PlanRefused / GraspUnreachable ...)."""
    from world_model.v2.stack.proposer import compile as PC, schema as S
    tp = S.validate(_plan_dict(w, pre_route, arms), TASK, ("counter", "bookcase_l1"))
    return PC.compile_plan(tp, TASK, world=w, level=level, level_pre=level, build=True)


def classify_world(i, max_cells=30, arms=None):
    """-> dict(world, cls: default_ok | base_move | none, cell, route, arms, n_tried, why_default, wall_s).  The default grasp first; else the first compiling base offset of the grid (tucked arms: the only valid card)."""
    from world_model.v2.envs.table_behind import worlds as SM
    from world_model.v2.stack.proposer import mock as MK
    arms = arms or MK.ORACLE_PRE_ARMS
    t0 = time.time()
    w = SM.behind_world(TASK, i)[1]
    rec = dict(world=int(i), cls="none", cell=None, route=None, arms=arms, n_tried=0, why_default="", max_cells=int(max_cells))
    try:
        compile_world(w, None)
        rec.update(cls="default_ok")
    except Exception as e:                                           # a refusal is the answer, never an error here
        rec["why_default"] = f"{type(e).__name__}: {e}"[:300]
        for cell in _cells(max_cells):
            rec["n_tried"] += 1
            try:
                rt = cell_route(w, cell)
                compile_world(w, rt, arms)
            except Exception:
                continue
            rec.update(cls="base_move", cell=list(cell), route=[list(s) for s in rt])
            break
    rec["wall_s"] = round(time.time() - t0, 1)
    return rec


def plan_of(i, classes, max_cells=30):
    """-> (world, class record, CompiledPlan | None) from the classes file entry of world i (classified on the fly when absent)."""
    from world_model.v2.envs.table_behind import worlds as SM
    cl = (classes or {}).get(str(i)) or classify_world(i, max_cells)
    w = SM.behind_world(TASK, i)[1]
    if cl["cls"] == "none":
        return w, cl, None
    rt = None if cl["cls"] == "default_ok" else tuple((k, v) for k, v in cl["route"])
    return w, cl, compile_world(w, rt, cl["arms"])


# ------------------------------------------------------------------------------------------------------------------------------ job workers
def w_heldout(p, ctx):
    return classify_world(p["world"], p.get("max_cells", 30))


ZERO_BOX = dict(dx_m=(0.0, 0.0), dy_m=(0.0, 0.0), dyaw_deg=(0.0, 0.0))        # the nominal base pose only (no base-error corners)
ADMIT_BOXES = ("card", "nominal")
POPULATION_TAGS = dict(
    nominal="measurement population admitted at the nominal base pose, zero arm margin (ASSUMED population rule)",
    card="measurement population admitted at the base end-pose card box corners, zero arm margin (ASSUMED population rule)")


def admit_kwargs(admit_box, arm_track_card=None):
    """-> kwargs of grasp_rows.pre_records for the admission of a grasp_settle cell.  admit_box "card": the base end-pose box from the card as built; "nominal": the zero box.  The arm margin is the installed
    arm_track card when given, else ZERO (the run that measures the margin)."""
    if admit_box not in ADMIT_BOXES:
        raise ValueError(f"admit_box must be one of {ADMIT_BOXES}, got {admit_box!r}")
    kw = dict(arm_track_card_path=arm_track_card) if arm_track_card else dict(arm_margin=dict(travel=0.0, final=0.0, all=0.0))
    if admit_box == "nominal":
        kw["base_box"] = dict(ZERO_BOX)
    return kw


def cell_job_key(i, k=None):
    """job id: w<idx> (one cell per world, the first compiling one) or w<idx>_c<k> (--cells all)."""
    return f"w{int(i):03d}" if k is None else f"w{int(i):03d}_c{int(k)}"


def cells_of(i, cl, max_cells, cap, cache_dir=None, compile_fn=None, cells_fn=None):
    """-> [cell (dx, dy, dyaw) lists]: the compiling pre-grasp cells of base_move world i in grid order, at most `cap` (the first = the class entry's cell, then the grid scan resumes after its n_tried).  Cached in
    <cache_dir>/cells_w<i>.json under a file lock (parallel k-jobs of one world scan once).  A world that is not base_move -> []."""
    import fcntl
    if cl.get("cls") != "base_move":
        return []
    cache = None if cache_dir is None else Path(cache_dir) / f"cells_w{int(i):03d}.json"
    lock = None
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        lock = open(str(cache) + ".lock", "w")
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            c = json.loads(cache.read_text())
            if c.get("cap") == cap and c.get("max_cells") == max_cells:
                return [list(x) for x in c["cells"]]
        except (OSError, ValueError):
            pass
    try:
        from world_model.v2.envs.table_behind import worlds as SM
        w = SM.behind_world(TASK, i)[1]
        grid = (cells_fn or _cells)(max_cells)
        out = [list(cl["cell"])]
        for cell in grid[int(cl.get("n_tried", 0)):]:
            if len(out) >= cap:
                break
            try:
                (compile_fn or compile_world)(w, cell_route(w, cell), cl.get("arms"))
            except Exception:
                continue
            out.append(list(cell))
        out = out[:cap]
        if cache is not None:
            write_atomic(cache, dict(cap=cap, max_cells=max_cells, cells=out))
        return out
    finally:
        if lock is not None:
            lock.close()


def w_grasp_settle(p, ctx):
    from world_model.v2.nero.contents import carry as CR
    from world_model.v2.executor import executor as EX
    from world_model.v2.stack import tasks as TK
    k = p.get("cell_k")
    if k is None:
        w, cl, cp = plan_of(p["world"], p.get("classes"), p.get("max_cells", 30))
    else:                                                            # --cells all: the k-th compiling cell of a base_move world
        from world_model.v2.envs.table_behind import worlds as SM
        cl = (p.get("classes") or {}).get(str(p["world"])) or classify_world(p["world"], p.get("max_cells", 30))
        w = SM.behind_world(TASK, p["world"])[1]
        cells = cells_of(p["world"], cl, p.get("max_cells", 30), int(p.get("max_cells_per_world", 4)), p.get("cells_cache"))
        if cl["cls"] == "none" or (cl["cls"] == "base_move" and k >= len(cells)) or (cl["cls"] == "default_ok" and k > 0):
            return dict(cls=cl["cls"], cell=None, route=None, arms=cl.get("arms"), skipped=True, refusal=f"no cell {k} (class {cl['cls']}, {len(cells)} compiling cell(s) found)")
        if cl["cls"] == "base_move":
            rt = cell_route(w, cells[k])
            cl = dict(cl, cell=list(cells[k]), route=[list(x) for x in rt])
            cp = compile_world(w, rt, cl["arms"])
        else:
            cp = compile_world(w, None)
    out = dict(cls=cl["cls"], cell=cl.get("cell"), route=cl.get("route"), arms=cl.get("arms"), cell_k=k, admit_box=p.get("admit_box", "card"))
    if cp is None:
        return out
    from world_model.v2.adapters import grasp_rows as GR
    from world_model.v2.nero.contents import arm_track as AT
    # 11-21 USER rule: only cells whose pre-grasp records ADMIT are executed (truth backend, base box from the base end-pose card as built).  The arm path-tracking margin of grasp_approach is the
    # installed arm_track card when p["arm_track_card"] is given, else ZERO (the run that MEASURES the margin cannot need it; its admitted set is then a superset of the final one: conservative).
    atc = p.get("arm_track_card")
    recs_pre = GR.pre_records(w, cp, task=TASK, **admit_kwargs(p.get("admit_box", "card"), atc))
    out["admission"] = dict(admitted=bool(recs_pre) and all(r["admitted"] for r in recs_pre), arm_margin=("card " + str(atc)) if atc else "zero (measurement run)", admit_box=p.get("admit_box", "card"),
                            rows=[dict(step=r["seg"], rows=_rows_brief(r["rows"])) for r in recs_pre])
    if not out["admission"]["admitted"]:
        out["skipped"] = True
        out["refusal"] = "; ".join(str(r.get("refusal")) for r in recs_pre if not r["admitted"])[:600] or "no pre-grasp record"
        return out
    goal = TK.task(TASK).goal_support
    store = {}
    orig = EX._run_grasp

    def traced(ep, sg, rec):
        ph = list(sg.meta["phases"])
        k = next((i for i, q in enumerate(ph) if q[0] == "claw"), None)
        q_hold = sg.meta["q_hold"]
        if k is None:
            ep.run_phases(ph)
            return True
        mon = AT.ArmTrackMonitor(ep, n_legs=sum(1 for q_ in ph[:k] if q_[0] == "jpath"))
        ep.step_hooks.append(mon)
        try:
            ep.run_phases(ph[:k])
        finally:
            ep.step_hooks.remove(mon)
        store["arm_track"] = mon.result()
        e = ep.tcp_error(q_hold)
        bp = ep.sb.pose() if getattr(ep, "base", "") == "swerve" else None
        store["e0"] = dict(mm=float(e["tcp_err_mm"]), deg=float(e["tcp_err_deg"]), per_side=e["per_side"], q_residual_inf=float(e["q_residual_inf"]))
        if bp is not None:
            store["r_claw_m"] = {s: float(np.linalg.norm(ep.d.site_xpos[ep.site[s]][:2] - np.asarray(bp)[:2])) for s in ("left", "right")}
        mm, deg = [float(e["tcp_err_mm"])], [float(e["tcp_err_deg"])]
        first = 0 if (mm[0] <= EX.GRASP_TOL_MM and deg[0] <= EX.GRASP_TOL_DEG) else None
        t = 0.0
        while t < TRACE_MAX_S - 1e-9:
            if first is not None and t >= first + TRACE_POST_S - 1e-9:
                break
            ep.run_phases([("hold", TRACE_DT_S)])
            t += TRACE_DT_S
            e = ep.tcp_error(q_hold)
            mm.append(float(e["tcp_err_mm"]))
            deg.append(float(e["tcp_err_deg"]))
            if first is None and mm[-1] <= EX.GRASP_TOL_MM and deg[-1] <= EX.GRASP_TOL_DEG:
                first = t
        store.update(mm=mm, deg=deg, first_entry_s=first, sim_s=t)
        rec["grasp"] = dict(note="sweep trace (not welded)")
        rec["refused"] = "refuse (grasp): assumed_sweep trace, nothing welded"
        return False

    t0 = time.time()
    EX._run_grasp = traced
    try:
        ep = CR.CarryEpisode(w, wp=cp.wp, base="swerve", goal_support=goal, m_hat=0.0, fric_comp=True)
        ep.run_phases([("hold", 0.4)])
        CR.run_segments(ep, dict(segments=[]), branch_backups=False, part="pre")
    finally:
        EX._run_grasp = orig
    out["wall_run_s"] = round(time.time() - t0, 1)
    if "mm" not in store:
        out["no_trace"] = True
        return out
    complete = store["first_entry_s"] is not None
    out["arm_track"] = store.get("arm_track")
    out.update(e0=store["e0"], r_claw_m=store.get("r_claw_m"), first_entry_s=store["first_entry_s"], sim_s=store["sim_s"], complete=complete,
               table=settle_table(store["mm"], store["deg"], complete=complete), trace_mm=[round(x, 4) for x in store["mm"]], trace_deg=[round(x, 4) for x in store["deg"]],
               final=dict(mm=store["mm"][-1], deg=store["deg"][-1]), wall_per_sim_s=round(out["wall_run_s"] / max(store["sim_s"], 1e-9), 3))
    if p.get("verify"):                                              # the unmodified executor loop at (10 s, 0.05 s): its settle_s must equal the table's entry (poll grid effects)
        ep2 = CR.CarryEpisode(w, wp=cp.wp, base="swerve", goal_support=goal, m_hat=0.0, fric_comp=True)
        ep2.run_phases([("hold", 0.4)])
        r2 = CR.run_segments(ep2, dict(segments=[]), branch_backups=False, part="pre")
        g = (r2 or {}).get("grasp") or {}
        out["verify"] = dict(executor_settle_s=g.get("settle_s"), executor_refused=bool(g.get("refused")), table_entry=out["table"].get("10/0.05"), executor_tcp_mm=g.get("tcp_err_mm"))
    return out


def _base_boxes(keys=("tucked/L1", "tucked/L2")):
    from world_model.v2.adapters import grasp_rows as GR
    out = {}
    for k in keys:
        arms, lv = k.split("/")
        b, _c, why = GR.load_card(None, arms, lv)
        out[k] = b if b is not None else None
        if b is None:
            out[k + "_why"] = why
    return out


def _rows_brief(rows):
    return [dict(name=r["name"], ok=bool(r["ok"]), margin=r.get("margin"), n=r.get("n"), why=str(r.get("why", ""))[:200],
                 corner=(r.get("worst") or {}).get("corner") if isinstance(r.get("worst"), dict) else None) for r in rows]


def w_base_samples(p, ctx):
    from world_model.v2.adapters import grasp_rows as GR
    w, cl, cp = plan_of(p["world"], p.get("classes"), p.get("max_cells", 30))
    out = dict(cls=cl["cls"], arms=cl.get("arms"), runs={})
    if cp is None:
        return out
    boxes = _base_boxes(tuple(p.get("boxes", ("tucked/L1", "tucked/L2"))))
    orig = GR.corners
    try:
        for bk in p.get("boxes", ("tucked/L1", "tucked/L2")):
            box = boxes[bk]
            if box is None:
                out["runs"][bk] = dict(error=boxes[bk + "_why"])
                continue
            for n in p.get("Ns", N_GRID):
                GR.corners = lambda b, n=n: sample_set(b, n)         # the knob: the monkeypatched module function, inside this worker
                t0 = time.time()
                rows = GR.grasp_rows(w, cp, base_box=box, task=TASK)
                out["runs"][f"{bk}|N{n}"] = dict(box=bk, N=n, wall_s=round(time.time() - t0, 2), rows=_rows_brief(rows), admitted=bool(rows) and all(r["ok"] for r in rows))
    finally:
        GR.corners = orig
    return out


def _natural_bounds(i):
    """-> {entity: {field: (lo, hi)}} of the set a clean measurement of held-out world i would give: truth +- the MEASURED zed2i_lab half-widths (fill_1120b table, n = 160 per field); fields
    the table has no entry for are dropped (as geom_probe_run: a field without a reading has no interval)."""
    import importlib
    S = importlib.import_module("world_model.v2.nero.results.geom_noise_2026-11-19.study")
    w, m, d = S._scene(TASK, i)
    hw = json.loads(M7_HW.read_text())
    truth = {"crate": S._fold(S._true_crate(m, d))}
    for name in S.BOARDS:
        if name in hw:
            try:
                truth[name] = S._fold(S._true_geom_box(m, d, S.GEOM_OF.get(name, name)))
            except Exception:
                pass
    return {e: {f: (t[f] - hw[e][f]["max"], t[f] + hw[e][f]["max"]) for f in ("cx", "cy", "cz", "sx", "sy", "sz", "yaw") if f in hw[e]} for e, t in truth.items() if e in hw}, truth, hw


def w_redraw(p, ctx):
    from world_model.v2.nero.contents import tilt_measure as TM
    from world_model.v2.core import geometry as G
    from world_model.v2.adapters import geom_world as GW
    i, n = p["world"], int(p.get("n_draws", 200))
    bnd, truth, hw = _natural_bounds(i)
    g = G.GeometrySet()
    for e, fl in bnd.items():
        g.add_entity(e, "object" if e == "crate" else "support" if e in ("counter", "bookcase_l1_floor") else "obstacle", ("carried",) if e == "crate" else ("goal_support",) if e == "bookcase_l1_floor" else ())
        for f, (lo, hi) in fl.items():
            g.add_reading(e, f, G.Reading("measure_scene", 0.5 * (lo + hi), 0.5 * (hi - lo), "sampled", "assumed_sweep natural set", 160))
    gw = GW.GeomWorld(g, TASK)
    seeds = [int(p.get("seed", 20261121)) + 1000 * i + k for k in range(8 + n)]
    t0 = time.time()
    mem = TM.set_members(gw, 8 + n, seeds)
    nat = [m["n_rejected"] for m in mem[8:]]
    out = dict(natural=dict(n=len(nat), counts=nat, wall_s=round(time.time() - t0, 2),
                            size_lo_min=min(v[0] for e in bnd.values() for f, v in e.items() if f in TM.SIZE_FIELDS)), stress={}, caps=list(REDRAW_CAPS))
    sd = np.random.SeedSequence([p.get("seed", 20261121), i]).generate_state(n)
    for a in STRESS_A:
        b2 = {e: dict(fl) for e, fl in bnd.items()}
        for f in TM.CORNER_FIELDS:
            hi = b2["crate"][f][1]
            b2["crate"][f] = (-a * hi, hi)                           # ASSUMED stress: the interval reaches below 0
        cnt = redraw_counts(b2, sd, cap=max(REDRAW_CAPS))
        out["stress"][f"{a:g}"] = dict(a=a, counts=cnt, p_accept_model=(1.0 / (1.0 + a)) ** len(TM.CORNER_FIELDS))
    return out


BIND_MODES = ("crate_only", "roles", "roles+missing")
BIND_PERTURBED = {"crate_only": {"crate"}, "roles": {"crate", "counter", "bookcase_l1_floor"}, "roles+missing": {"crate", "counter", "bookcase_l1_floor"}}


def _pool_of(model, ent):
    pl = model["pools"].get(ent)
    return pl if pl and len(pl["errs"]) >= model["min_pool"] else model["pools"]["_all"]


def w_bind(p, ctx):
    import importlib
    from world_model.v2.adapters import geom_bind as GB
    from world_model.v2.nero.contents import geo_box_fixtures as GF
    from world_model.v2.nero.contents import plan_images as PI
    i = p["world"]
    model = json.loads(Path(p["model"]).read_text())
    S = importlib.import_module("world_model.v2.nero.results.geom_noise_2026-11-19.study")
    w, m, d = S._scene(TASK, i)
    size = PI.room_size()
    views = GB.segmentation_views(m, d, w, size=size)
    gm = GB.sim_geom_map(m)
    fx = GF.fixture_from_views(i, views, gm, size)
    fx_ent = {e["name"]: e for e in fx["entities"]}
    out = dict(entities=sorted(fx_ent), n_draws=int(p["n_draws"]), fracs=list(p["fracs"]), modes={})
    orig = GB.BIND_FRAC
    try:
        for mode in BIND_MODES:
            res = {f"{fr:g}": dict(ok=0, wrong=0, refused=0, kinds={}) for fr in p["fracs"]}
            for dr in range(int(p["n_draws"])):
                rng = np.random.default_rng(np.random.SeedSequence([int(p.get("seed", 20261121)), i, dr]))
                ents = []
                for name, e in fx_ent.items():
                    pl = _pool_of(model, name)
                    if name not in BIND_PERTURBED[mode]:            # every other fixture entity (the bookcase boards ...) keeps its exact box: the step-10 data has no boxes for them
                        ents.append(dict(name=name, kind=e["kind"], roles=e["roles"], boxes={k: list(v) for k, v in e["boxes"].items()}))
                        continue
                    if mode.endswith("+missing") and rng.random() < model["missing_entity_rate"].get(name, 0.0):
                        continue
                    boxes = {}
                    for lab, bx in e["boxes"].items():
                        if mode.endswith("+missing") and rng.random() < pl["missing_view_rate"]:
                            continue
                        nb = perturb_box(bx, pl["errs"][int(rng.integers(len(pl["errs"])))], size)
                        if nb is not None:
                            boxes[lab] = nb
                    ents.append(dict(name=name, kind=e["kind"], roles=e["roles"], boxes=boxes))
                for fr in p["fracs"]:
                    GB.BIND_FRAC = float(fr)                        # the knob: the monkeypatched module constant, inside this worker
                    b = GB.bind_from_views(dict(entities=ents), views, gm)
                    r = res[f"{fr:g}"]
                    if b.refusal is not None:
                        r["refused"] += 1
                        kd = r["kinds"]
                        kd[b.refusal["kind"]] = kd.get(b.refusal["kind"], 0) + 1
                    # exact = each entity binds its own sim entity, or (USER 11-22) all the true parts of its one assembly (geom_bind.exact_bind)
                    elif GB.exact_bind(b, {e["name"] for e in ents}):
                        r["ok"] += 1
                    else:
                        r["wrong"] += 1
            out["modes"][mode] = res
    finally:
        GB.BIND_FRAC = orig
    return out


def _patch_mock_world_of():
    """mock._world_of reads a 2-digit world index from the photo path ('w100' -> None -> world 2!): patch it to read any number of digits (inside the worker only)."""
    from world_model.v2.stack.proposer import mock as MK
    MK._world_of = lambda images: next((int(mm.group(1)) for mm in (re.search(r"(?:^|/)w(\d+)(?:/|_|\.|$)", str(x)) for x in (images or [])) if mm), None)


def _patch_more(mode):
    """scripted stand-ins for a proposer that keeps asking for more geometry: 'always' never plans; 'until_notice' plans only after the 'ROUND LIMIT' notice.  NOT a model (ASSUMED behaviour)."""
    from world_model.v2.stack.proposer import mock as MK
    orig = MK.MockProposer._ask_geo

    def fn(self, text, images, task):
        if MK.GEO_ROUND in text and MK.GEO_MARK not in text and MK.GEO_REJECT not in text:
            if mode == "always" or (mode == "until_notice" and "ROUND LIMIT" not in text):
                return json.dumps(dict(probes=[], queries=[], why="stand-in: asks for more geometry"))
        return orig(self, text, images, task)
    MK.MockProposer._ask_geo = fn


def w_plan_now(p, ctx):
    from world_model.v2.envs.table_behind import worlds as SM
    from world_model.v2.nero.contents import geo_box_fixtures as GF
    from world_model.v2.nero.contents import geom_loop as GL
    from world_model.v2.stack.proposer import mock as MK
    i, spec = p["world"], p["spec"]
    base_spec, _, behaviour = spec.partition("+")
    cl = (p.get("classes") or {}).get(str(i)) or dict(cls="unknown")
    work = Path(ctx["work"])
    fx_dir = work / "fixtures"
    GF.make(i, fx_dir)
    MK.FIXTURE_DIR = fx_dir                                          # fixtures of the held-out world (generated from the sim segmentation, as geo_box_fixtures) instead of the repo's 0..9
    _patch_mock_world_of()
    if cl.get("cls") == "base_move":
        MK.ORACLE_PREMOVE[int(i)] = tuple(float(v) for v in cl["cell"])         # the oracle's pre-grasp offset of this world = the first compiling cell of heldout's search
    if behaviour:
        _patch_more(behaviour)
    out = dict(cls=cl.get("cls"), spec=spec, runs={})
    orig = GL.MAX_PLAN_NOW
    try:
        for k in p.get("ks", PLAN_NOW_GRID):
            GL.MAX_PLAN_NOW = int(k)                                 # the knob: the monkeypatched module constant, inside this worker
            gcfg = GL.GeoCfg(spec=base_spec, cache_dir=str(work / f"cache_k{k}"), offline=False, noise="clean", noise_seed=int(p.get("noise_seed", 1000)) + int(i),
                             out_dir=str(work / f"k{k}"), task=TASK)
            t0 = time.time()
            _, world = SM.behind_world(TASK, i)
            rec = GL.run_world_geo(TASK, i, world, gcfg)
            out["runs"][str(k)] = dict(k=int(k), outcome=rec["outcome"], refused_by=rec.get("refused_by"), why=str((rec.get("refusal") or {}).get("why", ""))[:200],
                                       plan_used=rec["requests"]["plan"]["used"], callback_used=rec["requests"]["callback"]["used"], rounds_used=rec["geometry"].get("rounds_used"),
                                       wall_s=round(time.time() - t0, 1))
    finally:
        GL.MAX_PLAN_NOW = orig
    return out


def class_boxes(runs, arms="tucked", level="L1", min_n=20):
    """{class key: dict(n, box, class)} of the E1 runs (status ok, `arms`, `level`) grouped by class_of_route; classes with n < min_n are dropped (stated in the summary).  `runs` = list of E1 records."""
    groups = {}
    for r in runs:
        if r.get("status") != "ok" or r["arms"] != arms or r["level"] != level or not r.get("route"):
            continue
        c = class_of_route([tuple(s) for s in r["route"]])
        groups.setdefault(c["key"], []).append((c, r["err"]))
    out = {}
    for k, v in sorted(groups.items()):
        if len(v) >= min_n:
            out[k] = dict(n=len(v), box=box_of_errs([e for _, e in v]), cls=v[0][0])
    return out


def w_errbox_class(p, ctx):
    from world_model.v2.adapters import grasp_rows as GR
    w, cl, cp = plan_of(p["world"], p.get("classes"), p.get("max_cells", 30))
    out = dict(cls=cl["cls"], arms=cl.get("arms"), route_class=(class_of_route([tuple(s) for s in cl["route"]])["key"] if cl.get("route") else None), runs={})
    if cp is None:
        return out
    for name, box in p["boxes"].items():
        b = {k: tuple(v) for k, v in box.items()}
        t0 = time.time()
        rows = GR.grasp_rows(w, cp, base_box=b, task=TASK)
        out["runs"][name] = dict(wall_s=round(time.time() - t0, 2), admitted=bool(rows) and all(r["ok"] for r in rows), rows=_rows_brief(rows))
    return out


WORKERS = dict(heldout=w_heldout, grasp_settle=w_grasp_settle, base_samples=w_base_samples, redraw=w_redraw, bind=w_bind, plan_now=w_plan_now, errbox_class=w_errbox_class)


def _work(args):
    """(sub, key, params, jobs dir) -> writes <jobs dir>/<key>.json atomically.  Never raises."""
    sub, key, params, jdir = args
    _pin_threads()
    out_root = Path(jdir).parent
    os.environ["BIMANUAL_PLAN_CACHE"] = str(out_root / "plan_cache")             # existing variable: a cache under the output, never the repo's
    Path(os.environ["BIMANUAL_PLAN_CACHE"]).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rec = dict(schema=SCHEMA, sub=sub, key=key, params={k: v for k, v in params.items() if k != "classes"}, ok=True, error=None, result=None)
    try:
        work = out_root / "work" / key
        work.mkdir(parents=True, exist_ok=True)
        rec["result"] = WORKERS[sub](params, dict(work=str(work), out=str(out_root)))
    except Exception as e:
        rec.update(ok=False, error=dict(why=f"{type(e).__name__}: {e}"[:400], tb=traceback.format_exc()[-1500:]))
    rec["wall_s"] = round(time.time() - t0, 1)
    write_atomic(Path(jdir) / f"{key}.json", rec)
    return key, rec["ok"], rec["wall_s"]


def run_jobs(sub, jobs, out, procs=1, resume=True):
    """jobs = [(key, params)].  -> number run now.  Resume skips a key whose file parses; a leftover .tmp is deleted."""
    jdir = Path(out) / sub / "jobs"
    jdir.mkdir(parents=True, exist_ok=True)
    for t in jdir.glob("*.tmp"):
        t.unlink()
    todo = [(sub, k, p, str(jdir)) for k, p in jobs if not (resume and load_job(jdir / f"{k}.json"))]
    print(f"{sub}: {len(jobs)} jobs, {len(jobs) - len(todo)} done already, running {len(todo)} on {procs} proc(s)", flush=True)
    if not todo:
        return 0
    if procs <= 1:
        for a in todo:
            print("  ", _work(a), flush=True)
    else:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(procs, maxtasksperchild=3) as pool:
            for r in pool.imap_unordered(_work, todo, chunksize=1):
                print("  ", r, flush=True)
    return len(todo)


# ------------------------------------------------------------------------------------------------------------------------------ summarizers (pure: job records in, (dict, markdown) out)
def _res(recs):
    """[(world index, result dict)] of the ok job records."""
    return [(int(r["params"]["world"]), r["result"]) for r in recs if r.get("ok") and r.get("result") is not None and "world" in r["params"]]


def _errors(recs):
    return [(r["key"], r["error"]["why"]) for r in recs if not r.get("ok")]


def sum_heldout(recs):
    rs = _res(recs)
    c = {}
    for _, r in rs:
        c[r["cls"]] = c.get(r["cls"], 0) + 1
    walls = [r["wall_s"] for _, r in rs]
    classes = {str(i): r for i, r in rs}
    md = [f"classes of {len(rs)} held-out worlds (default grasp | pre-grasp base move (first compiling cell of the grid, tucked arms) | none): {c}", f"classification wall per world: {st_row(stats(walls), 3)} s",
          f"errors: {_errors(recs)}" if _errors(recs) else "errors: none"]
    return dict(counts=c, classes=classes, wall=stats(walls)), "\n".join(md)


def sum_grasp_settle(recs):
    rs = [(i, r) for i, r in _res(recs) if r.get("table")]
    skipped = [(i, r["cls"], r.get("refusal", "")[:120] if r.get("skipped") else "not executed (class none / no trace)") for i, r in _res(recs) if not r.get("table")]
    tab = {}
    for mx in SETTLE_MAX_GRID:
        for pl in POLL_GRID:
            kk = f"{mx:g}/{pl:g}"
            ent = [r["table"][kk] for _, r in rs]
            ok = [e for e in ent if e["reached"]]
            tab[kk] = dict(n=len(ent), reached=len(ok), rate=(len(ok) / len(ent) if ent else None), settle=stats([e["settle_s"] for e in ok]))
    walls = [r["wall_per_sim_s"] * (min(10.0, r["sim_s"])) for _, r in rs]
    md = [f"n = {len(rs)} held-out worlds with an executed grasp trace ({sum(1 for _, r in rs if r['cls'] == 'default_ok')} default, {sum(1 for _, r in rs if r['cls'] == 'base_move')} base-move); not run (class none / no trace): {len(skipped)}",
          "", "| GRASP_SETTLE_MAX_S / GRASP_POLL_S | reached | rate | settle_s p50 / p95 / max |", "|---|---|---|---|"]
    for kk, t in tab.items():
        md.append(f"| {kk} | {t['reached']}/{t['n']} | {fmt(t['rate'], 3)} | {fmt(t['settle']['p50'])} / {fmt(t['settle']['p95'])} / {fmt(t['settle']['max'])} |")
    fe = [r["first_entry_s"] for _, r in rs if r["first_entry_s"] is not None]
    md += ["", f"first entry into 1 mm / 1 deg (0.01 s trace): {st_row(stats(fe))} s; traces without an entry within {TRACE_MAX_S:g} s: {sum(1 for _, r in rs if r['first_entry_s'] is None)}",
           f"wall per simulated second of waiting: {st_row(stats([r['wall_per_sim_s'] for _, r in rs]))}",
           "A grid time beyond the trace end counts as reached when the trace's last 0.5 s stayed inside (assumption).  Verify entries: " + str([(i, r["verify"]) for i, r in rs if r.get("verify")]),
           f"errors: {_errors(recs)}" if _errors(recs) else "errors: none"]
    from world_model.v2.nero.contents import arm_track as AT
    card = AT.aggregate([r.get("arm_track") for _, r in rs], settle=dict(table=tab, n=len(rs), tag="MEASURED (this run; max over n executed grasps)"))
    boxes = sorted({r.get("admit_box", "card") for _, r in rs})
    card["population"] = dict(note="cells of one world share its geometry (not independent draws)", admit_box=boxes, tag="; ".join(POPULATION_TAGS[b] for b in boxes), n_executed=len(rs), n_skipped=len(skipped))
    ad = card["arm_dev"]
    md += ["", f"skipped (not admitted by the pre-grasp records, or no plan): {len(skipped)} {skipped}", "",
           f"arm path deviation (hull-point displacement FK(q actual) vs FK(q planned), every {AT.EVERY} steps of the approach jpath legs), per executed grasp: n = {ad['n']}; max / p50 / p95 [mm] = "
           f"{fmt(None if ad['max_m'] is None else 1e3 * ad['max_m'])} / {fmt(None if ad['p50'] is None else 1e3 * ad['p50'])} / {fmt(None if ad['p95'] is None else 1e3 * ad['p95'])} (max over n, never a bound)",
           "by leg (max mm, n): " + str({l: (round(1e3 * e["max_m"], 2), e["n"]) for l, e in ad.get("by_leg", {}).items()}),
           f"executed min clearance to world geoms [mm] (min / p50 over grasps): {fmt(None if card['min_clear_exec_m']['min'] is None else 1e3 * card['min_clear_exec_m']['min'])} / {fmt(None if card['min_clear_exec_m']['p50'] is None else 1e3 * card['min_clear_exec_m']['p50'])}; grasps with an arm-world/object contact in the approach: {card['n_with_contact']}"]
    return dict(table=tab, n=len(rs), skipped=skipped, card=card), "\n".join(md)


def sum_base_samples(recs):
    rs = _res(recs)
    ran = [(i, r) for i, r in rs if r.get("runs")]
    keys = sorted({k.split("|")[0] for _, r in ran for k in r["runs"] if "|" in k})
    md = [f"n = {len(ran)} held-out worlds with a compiling plan (boxes: {keys}); rows = grasp_approach, grasp_hold (set backend adds grasp_capture only in the loop)", ""]
    out = dict(by_box={})
    for bk in keys:
        md += [f"### box {bk}", "", "| N | admitted | wall_s p50 / p95 / max |", "|---|---|---|"]
        out["by_box"][bk] = {}
        for n in N_GRID:
            ent = [r["runs"].get(f"{bk}|N{n}") for _, r in ran]
            ent = [e for e in ent if e and "rows" in e]
            adm = sum(1 for e in ent if e["admitted"])
            w = stats([e["wall_s"] for e in ent])
            out["by_box"][bk][str(n)] = dict(n=len(ent), admitted=adm, wall=w)
            md.append(f"| {n} | {adm}/{len(ent)} | {fmt(w['p50'])} / {fmt(w['p95'])} / {fmt(w['max'])} |")
        flips = []
        for i, r in ran:
            a = {n: r["runs"].get(f"{bk}|N{n}") for n in N_GRID}
            if a[9] and a[9].get("admitted"):
                for n in N_GRID[1:]:
                    if a[n] and "rows" in a[n] and not a[n]["admitted"]:
                        flips.append(dict(world=i, N=n, rows=[(x["name"], x["why"]) for x in a[n]["rows"] if not x["ok"]]))
                        break
        out["by_box"][bk]["flips_ok_to_refused"] = flips
        md += ["", f"worlds ok at N = 9 and refused at a larger N: {len(flips)}  " + str([(f['world'], f['N']) for f in flips]), ""]
    md.append(f"errors: {_errors(recs)}" if _errors(recs) else "errors: none")
    return out, "\n".join(md)


def sum_redraw(recs):
    rs = _res(recs)
    nat = [c for _, r in rs for c in r["natural"]["counts"]]
    out = dict(natural=dict(stats=stats(nat), n_sets=len(rs), n_draws=len(nat), over_cap={str(c): sum(1 for x in nat if x > c) for c in REDRAW_CAPS},
                            size_lo_min=min([r["natural"]["size_lo_min"] for _, r in rs] or [None])), stress={})
    md = [f"natural sets (truth +- MEASURED zed2i_lab half-widths): {len(rs)} held-out sets, n = {len(nat)} random members; redraws {st_row(stats(nat))}; smallest size lower bound {fmt(out['natural']['size_lo_min'])} m;"
          f" draws over cap {out['natural']['over_cap']}", "", "stress sets (ASSUMED: crate size interval [-a*hi, hi]; 3 size fields; model P(accept) = (1/(1+a))^3):", "",
          "| a | redraws p50 / p95 / max | failures at cap " + " / ".join(map(str, REDRAW_CAPS)) + " (of n) |", "|---|---|---|"]
    for a in STRESS_A:
        cnt = [c for _, r in rs for c in r["stress"][f"{a:g}"]["counts"]]
        fl = {str(c): sum(1 for x in cnt if x > c) for c in REDRAW_CAPS}
        out["stress"][f"{a:g}"] = dict(stats=stats(cnt), n=len(cnt), fail=fl)
        s = out["stress"][f"{a:g}"]["stats"]
        md.append(f"| {a:g} | {fmt(s['p50'])} / {fmt(s['p95'])} / {fmt(s['max'])} | " + " / ".join(f"{fl[str(c)]}" for c in REDRAW_CAPS) + f" (of {len(cnt)}) |")
    md.append(f"\nerrors: {_errors(recs)}" if _errors(recs) else "\nerrors: none")
    return out, "\n".join(md)


def sum_bind(recs):
    rs = _res(recs)
    out, md = dict(modes={}), [f"n = {len(rs)} held-out worlds x {rs[0][1]['n_draws'] if rs else 0} perturbed-reply draws per world (the same draw is bound at every BIND_FRAC; FULL_FRAC fixed 0.9); wrong = bound but an entity bound to another object"]
    for mode in BIND_MODES:
        md += ["", f"### perturbation: {mode} (perturbed entities {sorted(BIND_PERTURBED[mode])}; the others exact)", "", "| BIND_FRAC | ok | wrong-bind | refused | refusal kinds |", "|---|---|---|---|---|"]
        out["modes"][mode] = {}
        for fr in BIND_GRID:
            k = f"{fr:g}"
            ok = sum(r["modes"][mode][k]["ok"] for _, r in rs)
            wr = sum(r["modes"][mode][k]["wrong"] for _, r in rs)
            rf = sum(r["modes"][mode][k]["refused"] for _, r in rs)
            kinds = {}
            for _, r in rs:
                for kk, v in r["modes"][mode][k]["kinds"].items():
                    kinds[kk] = kinds.get(kk, 0) + v
            tot = ok + wr + rf
            out["modes"][mode][k] = dict(ok=ok, wrong=wr, refused=rf, n=tot, kinds=kinds)
            md.append(f"| {k} | {ok}/{tot} | {wr}/{tot} | {rf}/{tot} | {kinds} |")
    md.append(f"\nerrors: {_errors(recs)}" if _errors(recs) else "\nerrors: none")
    return out, "\n".join(md)


def sum_plan_now(recs):
    rs = _res(recs)
    out, md = dict(by_spec={}), ["per proposer stand-in and MAX_PLAN_NOW: outcomes over the held-out worlds; plan requests used = p50 / max.  oracle = aimed from the truth (never a proposer result);",
                                 "+more_always / +more_until_notice = scripted stand-ins that keep asking for more geometry (ASSUMED behaviour, not a model).", ""]
    specs = sorted({r["spec"] for _, r in rs})
    for sp in specs:
        md += [f"### {sp}", "", "| MAX_PLAN_NOW | outcomes | refused_by | plan requests p50 / max | wall_s p50 |", "|---|---|---|---|---|"]
        out["by_spec"][sp] = {}
        for k in PLAN_NOW_GRID:
            ent = [r["runs"][str(k)] for _, r in rs if r["spec"] == sp and str(k) in r["runs"]]
            oc, rb = {}, {}
            for e in ent:
                oc[e["outcome"]] = oc.get(e["outcome"], 0) + 1
                if e["refused_by"]:
                    rb[e["refused_by"]] = rb.get(e["refused_by"], 0) + 1
            pu = stats([e["plan_used"] for e in ent])
            out["by_spec"][sp][str(k)] = dict(n=len(ent), outcomes=oc, refused_by=rb, plan_used=pu)
            md.append(f"| {k} | {oc} | {rb} | {fmt(pu['p50'])} / {fmt(pu['max'])} | {fmt(stats([e['wall_s'] for e in ent])['p50'])} |")
        md.append("")
    md.append(f"errors: {_errors(recs)}" if _errors(recs) else "errors: none")
    return out, "\n".join(md)


def sum_errbox_class(recs):
    rs = [(i, r) for i, r in _res(recs) if r.get("runs")]
    names = sorted({k for _, r in rs for k in r["runs"]})
    out, md = dict(admit={}), [f"n = {len(rs)} held-out worlds with a compiling plan; admit = grasp_approach and grasp_hold both ok at base end-pose samples = grasp_rows.corners(box) (nine points);",
                               "box = symmetric max abs(error) over n E1 runs (MEASURED, sampled); class = (max abs(line) bin <= 0.1 / 0.3 / 0.6 / more m: L0..L3, max abs(turn) bin <= 15 / 60 / 120 / more deg: T0..T3)", "",
                               "| box | E1 n | dx / dy half-width [mm] | dyaw half-width [deg] | admitted | wall_s p50 |", "|---|---|---|---|---|---|"]
    prm = next((r["params"] for r in recs if r.get("params", {}).get("boxes")), {})
    for nm in names:
        ent = [r["runs"][nm] for _, r in rs if nm in r["runs"]]
        a = sum(1 for e in ent if e["admitted"])
        b = (prm.get("boxes") or {}).get(nm)
        out["admit"][nm] = dict(n=len(ent), admitted=a, box=b, e1_n=(prm.get("box_n") or {}).get(nm))
        w = "- | - " if not b else f"{b['dx_m'][1] * 1e3:.1f} / {b['dy_m'][1] * 1e3:.1f} | {b['dyaw_deg'][1]:.2f}"
        md.append(f"| {nm} | {(prm.get('box_n') or {}).get(nm, '-')} | {w} | {a}/{len(ent)} | {fmt(stats([e['wall_s'] for e in ent])['p50'])} |")
    md.append(f"\nerrors: {_errors(recs)}" if _errors(recs) else "\nerrors: none")
    return out, "\n".join(md)


SUMMARIZERS = dict(heldout=sum_heldout, grasp_settle=sum_grasp_settle, base_samples=sum_base_samples, redraw=sum_redraw, bind=sum_bind, plan_now=sum_plan_now, errbox_class=sum_errbox_class)


def summarize(sub, out):
    jdir = Path(out) / sub / "jobs"
    recs = [r for r in (load_job(f) for f in sorted(jdir.glob("*.json"))) if r]
    if sub not in SUMMARIZERS or not recs:
        return None
    d, md = SUMMARIZERS[sub](recs)
    walls = [r["wall_s"] for r in recs if r.get("wall_s") is not None]
    head = f"# assumed_sweep {sub}\n\njobs {len(recs)} (ok {sum(1 for r in recs if r['ok'])}); wall per job {st_row(stats(walls), 3)} s\n\n"
    (Path(out) / sub).mkdir(parents=True, exist_ok=True)
    write_atomic(Path(out) / sub / "summary.json", d)
    if sub == "grasp_settle" and d.get("card") and d["card"]["arm_dev"]["n"]:
        write_atomic(Path(out) / sub / "CARD.json", d["card"])          # the arm path-tracking card; the owner installs it as nero/results/arm_track_2026-11-21/CARD.json
    (Path(out) / sub / "SUMMARY.md").write_text(head + md + "\n")
    return d


# ------------------------------------------------------------------------------------------------------------------------------ sub-specific drivers (main process)
def _load_classes(a):
    p = Path(a.classes) if a.classes else Path(a.out) / "heldout" / "classes.json"
    if p.exists():
        return json.loads(p.read_text())
    print(f"note: no classes file {p}: every job classifies its own world (slow); run `heldout` first", flush=True)
    return {}


def _e1_worlds():
    try:
        from world_model.v2.runs import end_error_card as EC
        return tuple(EC.BASE_MOVE_WORLDS)
    except Exception:
        return (5, 6, 22, 24, 29, 31, 41)


def heldout_report(worlds):
    """the held-out checks (pure data in, dict out): disjointness from 0..49 / the E1 worlds / the noise-study runs, geometry draws distinct from the in-sample draws and inside the prior."""
    import glob
    from world_model.v2.nero.base import geom_prior as GP
    bad = check_heldout(worlds, _e1_worlds())
    study = sorted({int(re.search(r"_w(\d+)_", f).group(1)) for f in glob.glob(str(V2 / "nero/results/geom_noise_2026-11-19/*/runs/*.json"))})
    fx = sorted(int(re.search(r"w(\d+)", f.name).group(1)) for f in (V2 / "stack/proposer/fixtures/geo_boxes").glob("w*.json"))
    e1 = sorted({int(json.loads(l)["world"]) for l in E1_RUNS_DEFAULT.read_text().splitlines()}) if E1_RUNS_DEFAULT.exists() else list(_e1_worlds())
    ins = [GP.draw(TASK, i) for i in sorted(IN_SAMPLE)]
    held = {i: GP.draw(TASK, i) for i in worlds}
    dup = [i for i, d in held.items() if any(d == x for x in ins)]
    lo_hi = GP.GEOM_PRIOR[TASK]
    outside = [i for i, d in held.items() if any(not (lo_hi[k][0] <= v <= lo_hi[k][1]) for k, v in d.items())]
    if set(worlds) & set(study):
        bad.append(f"worlds {sorted(set(worlds) & set(study))} have noise-study runs")
    if set(worlds) & set(fx):
        bad.append(f"worlds {sorted(set(worlds) & set(fx))} have a mock geometry fixture")
    if dup:
        bad.append(f"geometry draws equal to an in-sample draw: {dup}")
    if outside:
        bad.append(f"geometry draws outside GEOM_PRIOR: {outside}")
    return dict(worlds=list(worlds), problems=bad, held_out=not bad, noise_study_worlds=[min(study), max(study), len(study)] if study else None, e1_worlds=e1, fixture_worlds=fx,
                geom_prior_supports_index=True, n_draws_checked=len(held),
                tables=dict(err_tables="MEASURED nero/results/geom_noise_2026-11-19/fill_1120b (worlds 0..49, n = 160 per field)", grasp_classes="MEASURED 2026-11-20 grasp alternatives (worlds 0..49)",
                            e1_card="MEASURED nero/results/base_end_error_2026-11-22/CARD.json (E1 worlds, not indices of held-out sets)", step10="MEASURED step-10 box scores (worlds 0..9)"))


def build_box_error_model(rows_path=STEP10_ROWS, out_path=BOX_MODEL, spec="claude:claude-sonnet-5-5:high"):
    """MEASURED perturbation model of the proposer's 2-D boxes from the step-10 rows of `spec` (Sonnet, high; 10 worlds 0..9, 4 photos): for each truth element the matched reply entity's box in every
    photo where the truth is visible vs the truth visible-pixel box (box_score.truth_boxes): relative edge errors (edge_errors).  Pools per fixture entity (crate -> element crate, counter -> counter,
    bookcase_l1_floor -> goal_support) + `_all` (every element incl. table / bookcase); a pool below min_pool pairs falls back to `_all`.  missing_view_rate = share of truth-visible photos with no reply
    box (of the matched entity); missing_entity_rate = share of worlds where the element was matched to no entity.  Written to `out_path` with n, the stat and the noise model (none: one reply per
    world, one model run each; leaves out other proposers, other photos, prompt versions)."""
    from world_model.v2.envs.table_behind import worlds as SM
    from world_model.v2.nero.contents import box_score as BSC
    rows = [json.loads(l) for l in Path(rows_path).read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r.get("spec") == spec and r.get("status") == "ok"]
    emap = dict(crate="crate", counter="counter", bookcase_l1_floor="goal_support")
    pools = {k: dict(errs=[], n_view_truth=0, n_view_missing=0) for k in list(emap) + ["_all"]}
    n_world_el = {k: [0, 0] for k in emap}
    for r in rows:
        i = int(r["world"])
        truth = BSC.truth_boxes(SM.behind_world(TASK, i)[1])
        try:
            from world_model.v2.stack.proposer import schema as PS
            reply = PS.parse_reply(r["reply_text"]) if isinstance(r.get("reply_text"), str) else None      # the LAST top-level JSON object (AGENTS.md)
        except Exception:
            reply = None
        if not reply:
            continue
        ents = {e["name"]: e for e in reply.get("entities", []) if isinstance(e, dict)}
        for el, el_s in r["score"]["elements"].items():
            tb = truth["elements"][el]["box2d"]
            fx = [k for k, v in emap.items() if v == el]
            if fx:
                n_world_el[fx[0]][0] += 1
                n_world_el[fx[0]][1] += 0 if el_s.get("matched") else 1
            if not el_s.get("matched"):
                continue
            rb = (ents.get(el_s["matched"]) or {}).get("boxes") or {}
            for lab, t in tb.items():
                if not t:
                    continue
                for pk in ([fx[0]] if fx else []) + ["_all"]:
                    pools[pk]["n_view_truth"] += 1
                b = rb.get(lab)
                if not (isinstance(b, list) and len(b) == 4 and b[0] < b[2] and b[1] < b[3]):
                    for pk in ([fx[0]] if fx else []) + ["_all"]:
                        pools[pk]["n_view_missing"] += 1
                    continue
                e = edge_errors(b, t)
                for pk in ([fx[0]] if fx else []) + ["_all"]:
                    pools[pk]["errs"].append(e)
    model = dict(tag=f"MEASURED {rows_path} spec {spec}: {len(rows)} replies (worlds {sorted(int(r['world']) for r in rows)}), relative edge errors vs the truth visible-pixel boxes of nero/contents/box_score.truth_boxes",
                 stat="empirical resampling of whole edge-error vectors (du0/w, dv0/h, du1/w, dv1/h); no parametric fit", noise_model="none (one reply per world, one model run; no repeated trials)",
                 leaves_out="other proposers, other photo sets, prompt versions other than geo1, hand-drawn boxes; the shape of the error is the empirical vectors only", min_pool=8,
                 pools={k: dict(n=len(v["errs"]), errs=v["errs"], missing_view_rate=(v["n_view_missing"] / v["n_view_truth"] if v["n_view_truth"] else 0.0), n_view_truth=v["n_view_truth"])
                        for k, v in pools.items()},
                 missing_entity_rate={k: (v[1] / v[0] if v[0] else 0.0) for k, v in n_world_el.items()}, n_replies=len(rows))
    write_atomic(out_path, model)
    return model


def safety_report(grasp_recs, e1_card, m7_runs=M7_RUNS, m7_hw=M7_HW):
    """pure-ish: the safety distributions.  grasp_recs = grasp_settle result dicts (with e0, r_claw_m); e1_card = the E1 CARD dict.  -> (dict, markdown).  No value is chosen."""
    out, md = {}, []
    e0 = [r["e0"] for r in grasp_recs if r.get("e0")]
    mm = [x["mm"] for x in e0]
    fin = [r["final"]["mm"] for r in grasp_recs if r.get("final")]
    out["tcp_err_mm_start_of_wait"] = stats(mm)
    out["tcp_err_deg_start_of_wait"] = stats([x["deg"] for x in e0])
    out["tcp_err_mm_after_trace"] = stats(fin)
    md += [f"CAPTURE_MARGIN_M (ASSUMED 5 mm): claw TCP error vs the planned hold at the end of the approach (executor tcp_error: encoders + FK, base error NOT included), n = {len(e0)} held-out grasps:",
           f"- at the end of the approach: mm {st_row(stats(mm))}; deg {st_row(stats([x['deg'] for x in e0]))}", f"- after the settle trace (<= {TRACE_MAX_S:g} s): mm {st_row(stats(fin))}"]
    rall = [max(r["r_claw_m"].values()) for r in grasp_recs if r.get("r_claw_m")]
    rmax = max(rall) if rall else None
    out["r_claw_m"] = dict(max=rmax)
    for key in ("tucked/L1", "tucked/L2"):
        e = (e1_card or {}).get("per", {}).get(key)
        if not e:
            continue
        b = e["box"]
        dxy = math.hypot(b["dx_m"][1], b["dy_m"][1])
        yaw_m = (rmax * math.radians(b["dyaw_deg"][1])) if rmax is not None else None
        tmax = max(fin + mm) if (fin or mm) else None
        t95 = pct(mm + fin, 95)
        out[key] = dict(e1_box_half=dict(dx_m=b["dx_m"][1], dy_m=b["dy_m"][1], dyaw_deg=b["dyaw_deg"][1]), e1_n=e["n"], e1_valid=e["valid"], dxy_m=dxy, yaw_arc_m=yaw_m,
                        sum_max_m=(None if tmax is None or yaw_m is None else tmax / 1e3 + dxy + yaw_m), sum_p95_tcp_m=(None if t95 is None or yaw_m is None else t95 / 1e3 + dxy + yaw_m))
        md.append(f"- E1 {key} (n = {e['n']}, valid {e['valid']}): box half-widths dx {b['dx_m'][1] * 1e3:.1f} mm, dy {b['dy_m'][1] * 1e3:.1f} mm (|xy| {dxy * 1e3:.1f} mm), dyaw {b['dyaw_deg'][1]:.2f} deg"
                  f" (arc at the largest base-to-claw distance {fmt(rmax)} m: {fmt(None if yaw_m is None else yaw_m * 1e3)} mm); worst-case sum, max TCP error + |xy| + arc: {fmt(out[key]['sum_max_m'] and out[key]['sum_max_m'] * 1e3)} mm;"
                  f" with p95 TCP error: {fmt(out[key]['sum_p95_tcp_m'] and out[key]['sum_p95_tcp_m'] * 1e3)} mm  (sum of maxima over different sources: an envelope, not a joint measurement)")
    # ---- M7 crate-pose error
    import glob
    cx, cy, yw, ctr_sz = [], [], [], []
    files = sorted(glob.glob(str(Path(m7_runs) / "box_bookcase_w*_zed2i_lab_s*.json")))
    for f in files:
        d = json.loads(Path(f).read_text())
        ce = d.get("entities", {}).get("crate", {})
        fl = ce.get("fields") or ce                                   # the fill_1120b runs store the fields directly under the entity; the varied_1119 runs under "fields"
        if all(k in fl and fl[k].get("error") is not None for k in ("cx", "cy", "yaw")):
            cx.append(fl["cx"]["error"])
            cy.append(fl["cy"]["error"])
            yw.append(math.radians(fl["yaw"]["error"]))
            ctr_sz.append((fl["sx"]["truth"], fl["sy"]["truth"]))
    hw = json.loads(Path(m7_hw).read_text())["crate"]
    out["m7"] = dict(n=len(yw), files=len(files), cx_abs=stats([abs(x) for x in cx]), cy_abs=stats([abs(x) for x in cy]), yaw_abs_rad=stats([abs(x) for x in yw]),
                     halfwidth_table=dict(cx=hw["cx"]["max"], cy=hw["cy"]["max"], yaw_rad=hw["yaw"]["max"], n=hw["yaw"]["n"]))
    yb = 0.03
    out["m7"]["yaw_bound_rad"] = yb
    out["m7"]["yaw_exceed"] = sum(1 for x in yw if abs(x) >= yb)
    md += ["", f"COM yaw bound (< 0.03 rad assumed in contents_specs.COM_OFFSET_TAG): crate pose error of the M7 study ({m7_runs}, zed2i_lab, 4 seeds x worlds 0..49; observed fits n = {len(yw)} of {len(files)} runs; truth = the model's pose;"
           " the noise model is the study's synthetic zed2i_lab depth noise, a virtual camera):",
           f"- |yaw| [rad] {st_row(stats([abs(x) for x in yw]), 4)}; the MEASURED table half-width {hw['yaw']['max']:.4f} rad (n = {hw['yaw']['n']}); observations >= 0.03 rad: {out['m7']['yaw_exceed']}",
           f"- |cx| [m] {st_row(stats([abs(x) for x in cx]), 3)}; |cy| [m] {st_row(stats([abs(x) for x in cy]), 3)}; table half-widths cx {hw['cx']['max']:.4f}, cy {hw['cy']['max']:.4f} m"]
    # double count: the COM box and the support rows both carry the crate pose half-widths
    r_up = 0.5 * math.hypot(*(max(s[0] for s in ctr_sz) + hw["sx"]["max"], max(s[1] for s in ctr_sz) + hw["sy"]["max"])) if ctr_sz else None
    if r_up is not None:
        com_hx = hw["cx"]["max"] + r_up * hw["yaw"]["max"]
        com_hy = hw["cy"]["max"] + r_up * hw["yaw"]["max"]
        obs = [math.hypot(a, b) + r_up * abs(c) for a, b, c in zip(cx, cy, yw)]
        out["double_count"] = dict(r_up_m=r_up, com_box_hw_m=(com_hx, com_hy), support_row_pos_hw_m=(hw["cx"]["max"], hw["cy"]["max"]), support_row_yaw_hw_rad=hw["yaw"]["max"], extra_yaw_term_m=r_up * hw["yaw"]["max"],
                                   observed_corner_displacement_m=stats(obs))
        md += ["", "support-row double count: the crate-pose half-widths enter (a) the COM offset box (adapters/contents_specs.com_offset_hw: hx = cx_hw + r*yaw_hw, hy = cy_hw + r*yaw_hw, r = xy half diagonal of the UPPER size)"
               " and (b) the support rows (adapters/geom_world.support_geo_bounds: obj_pos_hw = (cx_hw, cy_hw) and obj_yaw_hw, with the grown upper-size crate).  Magnitudes (MODEL, this study's table):",
               f"- r (upper size) {r_up * 1e3:.0f} mm; COM box hx {com_hx * 1e3:.1f} mm, hy {com_hy * 1e3:.1f} mm; the yaw term r*yaw_hw {r_up * hw['yaw']['max'] * 1e3:.1f} mm is inside the COM box AND the support row separately",
               f"- observed displacement of the farthest crate corner per fit, |(dcx, dcy)| + r|dyaw|: {st_row({k: (v * 1e3 if isinstance(v, float) else v) for k, v in stats(obs).items()}, 3)} (mm)"]
    return out, "\n".join(md)


def run_safety_dists(a):
    gdir = Path(a.grasp_settle_dir) if a.grasp_settle_dir else Path(a.out) / "grasp_settle" / "jobs"
    recs = [load_job(f) for f in sorted(gdir.glob("*.json"))] if gdir.exists() else []
    grs = [r["result"] for r in recs if r and r.get("ok") and r.get("result") and r["result"].get("e0")]
    e1 = json.loads((V2 / "nero/results/base_end_error_2026-11-22/CARD.json").read_text())
    d, md = safety_report(grs, e1)
    p = Path(a.out) / "safety_dists"
    p.mkdir(parents=True, exist_ok=True)
    write_atomic(p / "summary.json", d)
    (p / "SUMMARY.md").write_text("# assumed_sweep safety_dists (measure only; no value chosen)\n\n" + md + "\n")
    print(md)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sub", choices=list(WORKERS) + ["safety_dists", "summarize"])
    ap.add_argument("--worlds", default=DEFAULT_WORLDS)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--classes", default=None, help="classes.json of `heldout` (default <out>/heldout/classes.json)")
    ap.add_argument("--max-cells", type=int, default=30, help="heldout: base offsets tried per world after the default grasp")
    ap.add_argument("--verify", action="store_true", help="grasp_settle: also run the unmodified executor loop at (10 s, 0.05 s) and record its settle_s")
    ap.add_argument("--arm-track-card", default=None, help="grasp_settle: the installed arm path-tracking card to use for the admission margin (default: none = zero margin, the measurement run)")
    ap.add_argument("--admit-box", choices=list(ADMIT_BOXES), default="card", help="grasp_settle: base-error box of the admission rows: card = the base end-pose card box corners (default); nominal = the zero box (nominal base pose), zero arm margin")
    ap.add_argument("--cells", choices=["first", "all"], default="first", help="grasp_settle: first = the first compiling cell per world (job w<idx>); all = every compiling cell of a base_move world (jobs w<idx>_c<k>)")
    ap.add_argument("--max-cells-per-world", type=int, default=4, help="grasp_settle --cells all: at most this many cells per world")
    ap.add_argument("--n-draws", type=int, default=None, help="redraw: members per set (default 200); bind: perturbed replies per world (default 20)")
    ap.add_argument("--box-model", default=str(BOX_MODEL), help="bind: the MEASURED box error model (built from the step-10 rows when absent)")
    ap.add_argument("--specs", default="mock:geo:oracle,mock:geo:queries,mock:geo:oracle+until_notice,mock:geo:oracle+always", help="plan_now: comma list (spec[+stand-in])")
    ap.add_argument("--e1-runs", default=str(E1_RUNS_DEFAULT), help="errbox_class: E1 runs.jsonl")
    ap.add_argument("--e1-level", default="L1,L2", help="errbox_class: levels of the tucked boxes")
    ap.add_argument("--min-class-n", type=int, default=20, help="errbox_class: smallest E1 class (runs) that gets a box")
    ap.add_argument("--grasp-settle-dir", default=None, help="safety_dists: grasp_settle jobs dir (default <out>/grasp_settle/jobs)")
    ap.add_argument("--sub-name", default=None, help="summarize: which sub")
    a = ap.parse_args(argv)
    worlds = parse_worlds(a.worlds)
    out = Path(a.out)
    if a.sub == "summarize":
        for s in ([a.sub_name] if a.sub_name else list(SUMMARIZERS)):
            print(s, "->", "summary written" if summarize(s, out) is not None else "no jobs")
        return
    if a.sub == "safety_dists":
        return run_safety_dists(a)
    rep = None
    if a.sub == "heldout":
        rep = heldout_report(worlds)
        write_atomic(out / "heldout" / "heldout.json", rep)
        print(json.dumps({k: rep[k] for k in ("held_out", "problems", "noise_study_worlds", "e1_worlds", "fixture_worlds")}, default=str), flush=True)
        if not rep["held_out"]:
            sys.exit(2)
    else:
        bad = check_heldout(worlds, _e1_worlds())
        if bad:
            sys.exit("not held-out worlds: " + "; ".join(bad))
    classes = {} if a.sub == "heldout" else _load_classes(a)
    resume = not a.no_resume
    if a.sub == "heldout":
        jobs = [(f"w{i:03d}", dict(world=i, max_cells=a.max_cells)) for i in worlds]
    elif a.sub == "grasp_settle":
        base = dict(classes=classes, max_cells=a.max_cells, verify=a.verify, arm_track_card=a.arm_track_card, admit_box=a.admit_box)
        if a.cells == "all":
            cc = str(out / "grasp_settle" / "cells")
            jobs = []
            for i in worlds:
                cls_i = (classes.get(str(i)) or {}).get("cls")
                for k in (range(a.max_cells_per_world) if cls_i in (None, "base_move") else range(1) if cls_i == "default_ok" else ()):
                    jobs.append((cell_job_key(i, k), dict(base, world=i, cell_k=k, max_cells_per_world=a.max_cells_per_world, cells_cache=cc)))
        else:
            jobs = [(cell_job_key(i), dict(base, world=i)) for i in worlds]
    elif a.sub == "base_samples":
        jobs = [(f"w{i:03d}", dict(world=i, classes=classes, max_cells=a.max_cells, Ns=list(N_GRID), boxes=["tucked/L1", "tucked/L2"])) for i in worlds]
    elif a.sub == "redraw":
        jobs = [(f"w{i:03d}", dict(world=i, n_draws=a.n_draws or 200)) for i in worlds]
    elif a.sub == "bind":
        if not Path(a.box_model).exists():
            print("building the MEASURED box error model from the step-10 rows ...", flush=True)
            build_box_error_model(out_path=Path(a.box_model))
        jobs = [(f"w{i:03d}", dict(world=i, model=a.box_model, n_draws=a.n_draws or 20, fracs=list(BIND_GRID))) for i in worlds]
    elif a.sub == "plan_now":
        jobs = [(f"w{i:03d}_{s.replace(':', '-').replace('+', '_')}", dict(world=i, spec=s, classes=classes, ks=list(PLAN_NOW_GRID))) for i in worlds for s in a.specs.split(",")]
    elif a.sub == "errbox_class":
        runs = [json.loads(l) for l in Path(a.e1_runs).read_text().splitlines() if l.strip()]
        card = json.loads((V2 / "nero/results/base_end_error_2026-11-22/CARD.json").read_text())
        boxes = {"top-level": card["box"]}
        class_n = {"top-level": card["n"]}
        for lv in a.e1_level.split(","):
            key = f"tucked/{lv}"
            if card["per"].get(key, {}).get("valid"):
                boxes[f"key {key}"] = card["per"][key]["box"]
                class_n[f"key {key}"] = card["per"][key]["n"]
            for ck, c in class_boxes(runs, "tucked", lv, a.min_class_n).items():
                boxes[f"class {ck} {lv}"] = c["box"]
                class_n[f"class {ck} {lv}"] = c["n"]
        write_atomic(out / "errbox_class" / "boxes.json", boxes)
        jobs = [(f"w{i:03d}", dict(world=i, classes=classes, max_cells=a.max_cells, boxes=boxes, box_n=class_n)) for i in worlds]
    run_jobs(a.sub, jobs, out, a.procs, resume)
    d = summarize(a.sub, out)
    if a.sub == "heldout" and d is not None:
        write_atomic(out / "heldout" / "classes.json", d["classes"])
    print((out / a.sub / "SUMMARY.md").read_text() if (out / a.sub / "SUMMARY.md").exists() else "no summary", flush=True)


if __name__ == "__main__":
    main()
