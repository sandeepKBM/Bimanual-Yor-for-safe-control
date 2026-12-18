"""backends/reach_map.py -- where can the base stand so that both claws hold the object?  A map over a grid of base poses around the start pose (S2, 12-15).  SIMULATION ONLY, no network.

    reach_map(task, gw, plan, grid=None, procs=1, out_dir=None, use_cache=True, cap_s=None) -> dict(grid, feasible, best, tag="SAMPLED", n, n_unknown, image, ...)
    with_plan(rm, task, gw, plan, out_dir, tag)  -> a copy of a reach map with the star (plan_cell) and the heat map recomputed for ANOTHER plan; the grid cells are reused (no new solve but the star's own)

For every cell (dx m, dy m, dyaw deg) of the grid, measured from the start pose of the base: nyu_hold.hold_report on the PLANNING POINT world of the set (geom_world.point_world, the crate at its
midpoint size and pose) with the base moved by the cell.  One cell = one solve (1 to 25 s, measured in tests/sim/test_ac_render.py).  Per cell:
    ok            both claws hold with >= CLEARANCE_MIN (ASSUMED 5 mm) at the hold and at the lift pose, base geoms included (the solver's own rule)
    left_ik / right_ik   an exact IK solution exists for that arm at the tab (False = that arm is out of reach or against a joint limit there)
    margin_min    the smallest normalised joint margin of the hold pose over both arms (1 = mid-range, 0 = at a limit); None when not ok
    margin_left / margin_right   the same per arm
    clear_min_m   the smallest hold / lift clearance [m] (when not ok: the best pair minimum the solver reached); pair = the binding geom pair; binding = the failing step
Guarantee: SAMPLED (the grid cells, n of them; the point world only, NOT the members of the set; an unsampled pose between cells is not judged).  tag = "SAMPLED over n cells, MODEL hold solver on the planning point".
Frames: dx, dy world-frame offsets of the base rotation centre from the start pose, dyaw about the base geometry centre (scenes.apply_base_pose, as nyu_hold); x, y, yaw = the absolute pose.

grid = dict(dx_m=(lo, hi), dy_m=(lo, hi), dyaw_deg=(lo, hi), dxy_m=step, dyaw_step_deg=step); GRID_DEFAULT (ASSUMED) when None.  Cells are cached one file each under
<plan_cache>/reach_map/<set key>_<task>_<solver fingerprint>/ (a re-run, or a killed run, resumes).  `procs` > 1 solves cells in a fork pool (pin the threads in the caller's env).
The heat map: one panel per dyaw; colour = margin_min where both claws hold; grey = an arm has no IK there (L / R names it); amber = IK exists but the clearance rule fails (mm shown);
a star marks the plan's pre-grasp base pose, a square the start pose.
Wall cap: REACH_CAP_S for the whole map (ASSUMED).  Cells (and the star) not solved when it runs out are `unknown` (unknown=True, ok=False, left_ik / right_ik / margins / clearance None): a cell that was cached on
disk is still read; an unknown cell is not cached and not feasible; it is neither a hold nor a refusal.  n_unknown counts them.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from world_model.v2.core.config import config
from world_model.v2.robots.nero_arm import clearance as CL
from world_model.v2.backends import config_pose as CP

GRID_DEFAULT = dict(dx_m=(-0.2, 0.2), dy_m=(-0.2, 0.2), dyaw_deg=(-15.0, 15.0), dxy_m=0.1, dyaw_step_deg=15.0)     # ASSUMED (raised): 5 x 5 x 3 = 75 cells, wider than the planner's GRASP_BASE_REGION (+-0.15 m, +-15 deg) in x / y, same in yaw
REACH_CAP_S = 300.0                                                                                               # ASSUMED (raised 12-15): wall cap of one reach map [s]; the cells not done by then are `unknown`
N_BEST = 5                                                                                                        # ASSUMED: cells listed in "best"
TAG = "SAMPLED over the grid cells (point world of the set; MODEL hold solver nyu_hold with the claw tilt free per claw in -10..+30 deg on a 5 deg grid ASSUMED, clearance rule ASSUMED 5 mm)"
_W = {}                                                                                                           # fork-inherited: the point world the pool workers solve


def cells_of(grid):
    """[(dx, dy, dyaw_deg)] of the grid, nearest the start first (hpp_problem._grid_cells)."""
    from world_model.v2.backends import hpp_problem as HPR
    g = dict(GRID_DEFAULT, **(grid or {}))
    return HPR._grid_cells(dict(dx_m=g["dx_m"], dy_m=g["dy_m"], dyaw_deg=g["dyaw_deg"]), dict(dxy_m=g["dxy_m"], dyaw_deg=g["dyaw_step_deg"]))


def _cell_dir(gw, task):
    from world_model.v2.backends.carry import nyu_hold as NH
    return config().plan_cache / "reach_map" / f"{gw.key()}_{task}_tiltfree_{NH.solver_fingerprint()[:16]}"


def _cell_file(root, cell):
    return root / ("c_{:+.4f}_{:+.4f}_{:+.3f}.json".format(*cell))


def unknown_cell():
    """the result of a cell the wall cap did not let finish (neither a hold nor a refusal)."""
    return dict(ok=False, unknown=True, left_ik=None, right_ik=None, margin_min=None, margin_left=None, margin_right=None, clear_min_m=None, pair=None, tilt_deg=None, binding="unknown (time cap)", solve_s=0.0)


def solve_cell(world, cell, deadline=None):
    """one hold solve of the point world `world` (base_dpose 0) with the base moved by `cell` -> the cell's result dict (no pose fields).  deadline = time.monotonic() value: unknown_cell() past it."""
    from world_model.v2.backends.carry import nyu_hold as NH
    t = time.time()
    off = tuple(float(v) for v in cell)
    try:
        r = NH.hold_report(world, grasp=dict(side="same", roll_deg=None, pitch_deg=NH.FREE), base_pose=off, deadline=deadline)          # always a base pose: the base geoms are in the clearance check for every cell, the start cell included
    except NH.HoldTimeout:
        return unknown_cell()
    ev = r.get("evidence") or {}
    no_ik = {s.get("side") for s in ev.get("sides", [])} if ev.get("step") == "ik_joint_limit" else set()
    ok = bool(r["ok"])
    mb = r.get("margin_by_joint")
    out = dict(ok=ok, left_ik=ok or "left" not in no_ik, right_ik=ok or "right" not in no_ik,
               margin_min=None if not ok else float(min(min(v) for v in mb.values())),
               margin_left=None if not ok else float(min(mb["left"])), margin_right=None if not ok else float(min(mb["right"])),
               clear_min_m=None if r.get("clear_min_m") is None else float(r["clear_min_m"]), pair=r.get("pair"),
               tilt_deg=r.get("tilt_deg"), binding=None if ok else str(ev.get("step", "unknown")), solve_s=round(time.time() - t, 2))
    if not ok and ev.get("step") == "ik_joint_limit":
        out["no_ik_detail"] = [dict(side=s.get("side"), kind=s.get("kind"), joint=s.get("joint"), over_rad=s.get("over_rad")) for s in ev.get("sides", [])]
    return out


def _work(args):
    root, cell = args
    f = _cell_file(root, cell)
    try:
        return cell, json.loads(f.read_text()), True
    except (OSError, ValueError):
        pass
    dl = _W.get("deadline")
    r = solve_cell(_W["world"], cell, dl)
    if r.get("unknown"):
        return cell, r, False                   # not cached: a later run with time solves it
    try:
        root.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(r))
        os.replace(tmp, f)
    except OSError:
        pass
    return cell, r, False


def _best(cells, plan_cell):
    ok = [c for c in cells if c["ok"]]
    key = lambda c: (-(c["margin_min"] or 0.0), -(c["clear_min_m"] or 0.0))
    out = sorted(ok, key=key)[:N_BEST]
    return [dict(dx=c["dx"], dy=c["dy"], dyaw_deg=c["dyaw_deg"], x=c["x"], y=c["y"], yaw=c["yaw"], margin_min=c["margin_min"], clear_min_m=c["clear_min_m"]) for c in out]


def _plan_cell(plan, nb, out_cells, root):
    """the plan's own pre-grasp base pose as a cell (a grid cell when it is one, else one more solve under the current deadline); None when plan is None."""
    if plan is None:
        return None
    g = CP.planned_bases(plan, nb)["grasp"]
    off = (g[0] - nb[0], g[1] - nb[1], float(np.degrees(g[2] - nb[2])))
    hit = [c for c in out_cells if abs(c["dx"] - off[0]) < 1e-6 and abs(c["dy"] - off[1]) < 1e-6 and abs(c["dyaw_deg"] - off[2]) < 1e-6]
    if hit:
        return dict(hit[0])
    _, r, _ = _work((root, tuple(round(v, 6) for v in off)))
    return dict(dx=off[0], dy=off[1], dyaw_deg=off[2], x=g[0], y=g[1], yaw=g[2], **r)


def reach_map(task, gw, plan=None, grid=None, procs=1, out_dir=None, use_cache=True, cap_s=None) -> dict:
    """see the module doc.  -> dict(grid (every cell with its result), feasible (the cells with ok), best (<= N_BEST by margin_min), tag, n, n_feasible, per_arm, axes, plan_cell, start, timing_s, image, assumptions).
    plan: a plan dict (its pre-grasp base_move gives the starred cell); None = no star.  out_dir: where the PNG goes (default: next to the cell cache).
    cap_s: wall cap of the whole map (default REACH_CAP_S): cells not solved by then are `unknown`."""
    t0 = time.time()
    _W["deadline"] = time.monotonic() + (REACH_CAP_S if cap_s is None else float(cap_s))
    w0 = CP._unmoved(gw)
    nb = CP.nominal_base(gw, w0)
    root = _cell_dir(gw, task)
    cells = cells_of(grid)
    jobs = [(root, c) for c in cells]
    _W["world"] = w0
    if not use_cache:
        for c in cells:
            _cell_file(root, c).unlink(missing_ok=True)
    if procs > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(procs, maxtasksperchild=3) as pool:
            res = pool.map(_work, jobs, chunksize=1)
    else:
        res = [_work(j) for j in jobs]
    out_cells, n_cached = [], 0
    for cell, r, cached in res:
        n_cached += int(cached)
        dx, dy, dyaw = cell
        out_cells.append(dict(dx=dx, dy=dy, dyaw_deg=dyaw, x=nb[0] + dx, y=nb[1] + dy, yaw=nb[2] + np.radians(dyaw), **r))
    pc = _plan_cell(plan, nb, out_cells, root)         # the plan's own pre-grasp base pose (one extra solve when it is not a cell)
    _W.pop("deadline", None)
    feas = [c for c in out_cells if c["ok"]]
    res_d = dict(grid=out_cells, feasible=feas, best=_best(out_cells, pc), tag="SAMPLED", tag_text=TAG, n=len(out_cells), n_feasible=len(feas), n_unknown=sum(bool(c.get("unknown")) for c in out_cells),
                 per_arm=dict(left_ik=sum(bool(c["left_ik"]) for c in out_cells), right_ik=sum(bool(c["right_ik"]) for c in out_cells)),
                 axes=dict(dx_m=sorted({c["dx"] for c in out_cells}), dy_m=sorted({c["dy"] for c in out_cells}), dyaw_deg=sorted({c["dyaw_deg"] for c in out_cells})),
                 plan_cell=pc, start=dict(x=nb[0], y=nb[1], yaw=nb[2]), n_cached=n_cached,
                 solve_s=dict(sum=round(sum(c["solve_s"] for c in out_cells), 1), max=max((c["solve_s"] for c in out_cells), default=0.0)), cap_s=REACH_CAP_S if cap_s is None else float(cap_s),
                 task=task, root=str(root),
                 assumptions=dict(grid=dict(value={k: (list(v) if isinstance(v, tuple) else v) for k, v in dict(GRID_DEFAULT, **(grid or {})).items()}, tag="ASSUMED (S2 default, raised 12-15)"),
                                  clearance_min_m=dict(value=CL.CLEARANCE_MIN, tag="ASSUMED robots/nero_arm/clearance.CLEARANCE_MIN"),
                                  world="the planning point of the set (midpoints), not the set's members: SAMPLED over cells only"))
    od = Path(out_dir) if out_dir is not None else root
    od.mkdir(parents=True, exist_ok=True)
    res_d["image"] = _heatmap(res_d, od / f"reach_map_{task}_{gw.key()[:10]}.png", task)
    res_d["timing_s"] = round(time.time() - t0, 1)
    return res_d


def with_plan(rm, task, gw, plan, out_dir=None, tag="", cap_s=None) -> dict:
    """a copy of the reach map `rm` (of the same task / set) with plan_cell and the heat map recomputed for `plan`; the grid cells are kept as they are (an `unknown` cell is not retried).  The star's own solve, when the plan's
    pre-grasp pose is not a cell, is cached like any cell and capped by cap_s (default REACH_CAP_S).  tag goes into the PNG name (one picture per plan)."""
    w0 = CP._unmoved(gw)
    nb = CP.nominal_base(gw, w0)
    root = _cell_dir(gw, task)
    _W["world"] = w0
    _W["deadline"] = time.monotonic() + (REACH_CAP_S if cap_s is None else float(cap_s))
    try:
        pc = _plan_cell(plan, nb, rm["grid"], root)
    finally:
        _W.pop("deadline", None)
    out = dict(rm, plan_cell=pc, best=_best(rm["grid"], pc))
    od = Path(out_dir) if out_dir is not None else root
    od.mkdir(parents=True, exist_ok=True)
    out["image"] = _heatmap(out, od / f"reach_map_{task}_{gw.key()[:10]}{('_' + tag) if tag else ''}.png", task)
    return out


def reach_lines(rm) -> list:
    """plain text of a reach map for a prompt: the counts, the best cells, the plan's cell (each number with the SAMPLED tag)."""
    unk = rm.get("n_unknown", 0)
    L = [f"REACH MAP (SAMPLED, n={rm['n']} base cells around the start pose, hold solver on the planning point; {rm['n_feasible']} cells hold with both claws; "
         f"arm has IK: left {rm['per_arm']['left_ik']}, right {rm['per_arm']['right_ik']}" + (f"; {unk} cells UNKNOWN: the time cap ({rm.get('cap_s') or 0:g} s) ended before they were solved, they are neither holds nor refusals" if unk else "") + ")"]
    for c in rm["best"]:
        L.append(f"best cell dx={c['dx']:+.2f} m dy={c['dy']:+.2f} m dyaw={c['dyaw_deg']:+.0f} deg: min joint margin {c['margin_min']:.3f}, min clearance {1e3 * c['clear_min_m']:.1f} mm")
    p = rm.get("plan_cell")
    if p is not None:
        L.append(f"plan pre-grasp base pose dx={p['dx']:+.3f} dy={p['dy']:+.3f} dyaw={p['dyaw_deg']:+.1f}: " + ("unknown (time cap)" if p.get("unknown") else "both claws hold" if p["ok"] else f"no hold ({p['binding']}; left IK {p['left_ik']}, right IK {p['right_ik']})"))
    return L


def _heatmap(rm, path, task):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    xs, ys, ws = rm["axes"]["dx_m"], rm["axes"]["dy_m"], rm["axes"]["dyaw_deg"]
    byk = {(c["dx"], c["dy"], c["dyaw_deg"]): c for c in rm["grid"]}
    stx = (xs[1] - xs[0]) if len(xs) > 1 else 0.1
    sty = (ys[1] - ys[0]) if len(ys) > 1 else 0.1
    fig, axs = plt.subplots(1, len(ws), figsize=(4.3 * len(ws), 4.6), squeeze=False)
    cmap = plt.get_cmap("Blues")
    for ax, w in zip(axs[0], ws):
        for x in xs:
            for y in ys:
                c = byk.get((x, y, w))
                if c is None:
                    continue
                if c.get("unknown"):
                    col, txt = "#ffffff", "?"
                elif c["ok"]:
                    col, txt = cmap(0.25 + 0.7 * min(1.0, max(0.0, c["margin_min"] / 0.5))), f"{c['margin_min']:.2f}\n{1e3 * c['clear_min_m']:.0f}mm"
                elif c["left_ik"] and c["right_ik"]:
                    col, txt = "#f0b429", ("" if c["clear_min_m"] is None else f"{1e3 * c['clear_min_m']:.0f}mm")
                else:
                    col, txt = "#c8c8c8", ("L" if not c["left_ik"] else "") + ("R" if not c["right_ik"] else "")
                ax.add_patch(Rectangle((x - stx / 2, y - sty / 2), stx, sty, facecolor=col, edgecolor="white", lw=1.2))
                ax.text(x, y, txt, ha="center", va="center", fontsize=7.5, color="black")
        ax.plot([0], [0], "s", mfc="none", mec="black", ms=9, mew=1.2)
        p = rm.get("plan_cell")
        if p is not None and abs(p["dyaw_deg"] - w) < 1e-6:
            ax.plot([p["dx"]], [p["dy"]], "*", color="#d62728", ms=16, mec="black")
        ax.set_xlim(xs[0] - stx / 2, xs[-1] + stx / 2)
        ax.set_ylim(ys[0] - sty / 2, ys[-1] + sty / 2)
        ax.set_aspect("equal")
        ax.set_title(f"dyaw = {w:+.0f} deg", fontsize=10)
        ax.set_xlabel("dx from start pose [m]")
        ax.set_ylabel("dy [m]")
    fig.suptitle(f"{task}: both-claw hold by base pose. blue = holds (min joint margin / min clearance), amber = IK ok, clearance < 5 mm, grey = no IK (L / R arm)\n"
                 f"{TAG}; n={rm['n']}, {rm['n_feasible']} feasible; square = start pose, star = plan's pre-grasp pose", fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return str(path)
