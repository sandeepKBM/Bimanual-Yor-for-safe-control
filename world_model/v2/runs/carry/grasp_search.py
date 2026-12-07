"""grasp_search.py -- for each varied world of a grasp task, which alternatives to the default grasp of nyu_hold.solve exist (11-20, step 12; READ-ONLY on the scene code).

A port of the 11-20 box search (downloads/bimanual/2026-11-20_grasp_alternatives/04_search.py + 05_summary.py + 06_owner_check.py), generalised by --task
{box_bookcase, tray6_behind}, with two additions: stage 1 (grasp alternatives at the nominal base through the public API nyu_hold.hold_report) and the claw-vs-mug column.

Stages (per world; --stages picks, default 0,1,2,3):
  0  default grasp at the nominal base (decomposition below, diag) + the box-search base0 alternatives (jaw sign only, tab swap) + reproduction check vs nyu_hold.solve.
  1  (only when stage 0 fails) side {same, swap} x roll {None, 0, 180} x pitch PITCH_LIST_DEG through nyu_hold.hold_report (29 non-default specs), nominal base.
  2  (only when stage 0 fails) base grid (dx, dy, dyaw) x {default tabs, swapped tabs}: GRID_D x GRID_D x GRID_YAW, the same 9 x 9 x 7 grid as the box table.
  3  (only when a grid cell passes) the cell with the largest base clearance re-solved by hold_report(world, grasp, base_pose=cell) (the planner path): agree / disagree.
Decomposition (exact, same threshold as solve): the min clearance of a pair (qL, qR) = min(single_L, single_R, arm_arm), single_s = arm s vs world / floor / object /
jaw-vs-object-body / claw-vs-mug; the lift pose of arm s depends on q_s only.  Scene = the one nyu_hold.hold_pose builds in the planner path (plain fixed-base scene + pick counter).
cup_clear_min_m (diagnostic, information only; the 5 mm claw-vs-mug row is in clearance.report since 11-20): min GJK distance of the claw geoms (and, separately, all robot geoms) vs
the `cup*` geoms at the hold and lift pose of every passing result of stages 0, 1, 3.

Verdict classes.  Box-comparable (stage 1 ignored; 04_search.verdict): "reachable (default)" | "B: ..." (a base-0 alternative or a base move works) | "A: no feasible grasp under any
tried alternative".  Full: reachable (default) | reachable (grasp choice at base0: <specs>) | base_move (<n> cells[, swap]) | unreachable (all tried).
Unreachable reason (at the default grasp): finger-vs-counter (hold clearance, pair finger vs counter) | joint-7 limit | other.

usage: python -m world_model.v2.runs.carry.grasp_search --task {box_bookcase,tray6_behind} --worlds 0-49 --procs N --out DIR [--stages 0,1,2,3] [--max-cells K] [--no-grid]
       python -m world_model.v2.runs.carry.grasp_search --task ... --out DIR --summary [--md FILE]
Per-world JSON w<NN>.json is written atomically on completion; a rerun skips the worlds already done.  Hold results are host-dependent (CPU tag in every file).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import pathlib
import time

os.environ.setdefault("BIMANUAL_NO_NETWORK", "1")
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import mujoco

from world_model.v2.robots.nero_arm import clearance as CL
from world_model.v2.robots.nero_arm import config as C
from world_model.v2.nero.ik import ArmIK
from world_model.v2.backends.democ import kin as K
from world_model.v2.backends.carry import nyu_hold as NH
from world_model.v2.backends.scenes import contents as SC
from world_model.v2.nero.base import geom_prior as GP
from world_model.v2.envs.table_behind import worlds as SM
from world_model.v2.robots.nero_arm.srs_ik import SRSArm

from world_model.v2.core import tasks as TK
TASKS = TK.task_set("grasp_search")
GRID_D = [round(x, 2) for x in np.arange(-0.20, 0.2001, 0.05)]       # ASSUMED search range (ours, 11-20)
GRID_YAW = [-15, -10, -5, 0, 5, 10, 15]                                # deg, ASSUMED (11-20)
PITCH_LIST_DEG = (-10, -5, 0, 5, 10)                                   # ASSUMED (12-A1): range = schema.GRASP_PITCH_DEG, the 5 deg step is ours
ROLLS = (None, 0, 180)
SIDE_MODES = ("same", "swap")
THR = CL.CLEARANCE_MIN
SIDES = C.SIDES
APP0, JAW0, LIFT = NH.APPROACH, NH.JAW, NH.LIFT
DEFAULT_SPEC = dict(side="same", roll_deg=None, pitch_deg=0.0)


def grasp_specs():
    """the 29 non-default grasp specs of stage 1: side x roll x pitch."""
    out = []
    for sd, rl, pt in itertools.product(SIDE_MODES, ROLLS, PITCH_LIST_DEG):
        sp = dict(side=sd, roll_deg=rl, pitch_deg=float(pt))
        if NH._grasp_norm(sp) is not None:
            out.append(sp)
    return out


def spec_name(sp):
    return f"{sp['side']}/roll{sp['roll_deg']}/pitch{sp['pitch_deg']:+g}"


def nn(m, g):
    return m.geom(g).name or f"g{g}:{m.body(m.geom_bodyid[g]).name}"


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


class Ctx:
    """one world: model, data (grippers set), IK objects, geometry lists, base pose."""

    def __init__(self, world):
        self.world = world
        self.m, self.d = NH._model(world)
        m, d = self.m, self.d
        self.shift = NH.SHIFT_M
        self.opening = NH.set_grip(m, d, shift=self.shift, world=world)
        self.ik = {s: ArmIK(m, s) for s in SIDES}
        self.srs = {s: SRSArm(m, s) for s in SIDES}
        self.pik = {s: K.PoseIK(m, s) for s in SIDES}
        self.Ro = d.xmat[m.body("obj").id].reshape(3, 3).copy()
        self.site = {t: d.site_xpos[m.site(f"obj_grasp_{t}").id].copy() for t in SIDES}
        self.robot, self.worldg, self.obj = CL.classify(m, "obj")
        self.cups = CL.cup_geoms(m, "obj")
        self.obj_body = [g for g in self.obj if not nn(m, g).startswith("tab")]
        self.bid = m.body("base").id
        self.p0, self.q0 = m.body_pos[self.bid].copy(), m.body_quat[self.bid].copy()
        from world_model.v2.backends.scenes import base_scene as BS
        self.c = np.asarray(BS.base_geometry()[0], float)           # rotation centre (xy) of the swerve base (MODEL, nero/base/scene.py)
        self.base_geoms = NH._base_geoms(m)
        self.set_base((0.0, 0.0, 0.0))

    def set_base(self, off):
        """off = (dx, dy [m], dyaw [deg]) in WORLD frame: T' = Trans(dx,dy) . Rot_z(dyaw about the base rotation centre c) . T0."""
        dx, dy, dyaw = off
        a = np.deg2rad(dyaw)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        pxy = self.c + R @ (self.p0[:2] - self.c) + np.array([dx, dy])
        self.m.body_pos[self.bid] = [pxy[0], pxy[1], self.p0[2]]
        qz = np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)])
        self.m.body_quat[self.bid] = _qmul(qz, self.q0)
        mujoco.mj_forward(self.m, self.d)
        for s in SIDES:
            self.srs[s].refresh_base(self.d)

    def base_clear(self):
        """min distance of the base geoms (frame, lift column, wheels) to the world geoms and the object [m], (pair)."""
        m, d = self.m, self.d
        best = (CL._DMAX, None)
        for g in self.base_geoms:
            for w in self.worldg + self.obj:
                v = CL._dist(m, d, g, w)
                if v < best[0]:
                    best = (v, (nn(m, g), nn(m, w)))
        return best

    def single(self, s, q):
        """arm s alone at q: min over world(+floor), object (non-welded-grip geoms), jaw/palm vs object body, claw vs mug.  -> (min, pair)"""
        m, d = self.m, self.d
        d.qpos[self.ik[s].qa] = q
        mujoco.mj_kinematics(m, d)
        best = (CL._DMAX, None)
        for g in self.robot[s]:
            Pg, _ = CL._hull_pts(m, g)
            z = float((Pg @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2].min())
            if z < best[0]:
                best = (z, (nn(m, g), "floor"))
            for w in self.worldg:
                v = CL._dist(m, d, g, w)
                if v < best[0]:
                    best = (v, (nn(m, g), nn(m, w)))
            grip = CL._is_grip(m, g)
            for o in (self.obj_body if grip else self.obj):
                v = CL._dist(m, d, g, o)
                if v < best[0]:
                    best = (v, (nn(m, g), nn(m, o)))
            if grip:
                for c in self.cups:
                    v = CL._dist(m, d, g, c)
                    if v < best[0]:
                        best = (v, (nn(m, g), nn(m, c)))
        return best

    def arm_arm(self, qL, qR):
        m, d = self.m, self.d
        d.qpos[self.ik["left"].qa] = qL
        d.qpos[self.ik["right"].qa] = qR
        mujoco.mj_kinematics(m, d)
        best = (CL._DMAX, None)
        for g in self.robot["left"]:
            for h in self.robot["right"]:
                v = CL._dist(m, d, g, h)
                if v < best[0]:
                    best = (v, (nn(m, g), nn(m, h)))
        return best

    def lift_q(self, s, q):
        pik = self.pik[s]
        p0, R0 = pik.ik.pose(q)
        qq, err = pik.solve(p0 + [0, 0, LIFT], R0, q, q_post=q, k_post=0.1, iters=200, tol=1e-9)
        return qq


def jaw_sign(ctx, s, q):
    ik = ctx.ik[s]
    ik.set_q(q)
    return 1 if float(ik.d.xmat[ik.gb].reshape(3, 3)[:, 1] @ JAW0) >= 0 else -1


def candidates(ctx, arm, tab, i, dls_seeds, jaw_signs=(1, -1), n=12):
    """IK candidates of arm `arm` for the tab `tab` (same procedure as nyu_hold.solve: DLS (tips-toward filter) then + SRS).  -> (dls, srs, merged, tgt, app)"""
    ik = ctx.ik[arm]
    app = ctx.Ro @ APP0[tab]
    tgt = ctx.site[tab] - ctx.shift * app
    dls = []
    if dls_seeds > 0:
        sols = NH._tips_toward_object(ik, ik.collect(tgt, app, JAW0, n_sol=12, seeds=dls_seeds, seed=i), app)
        dls = [q for q, _ in sols if jaw_sign(ctx, arm, q) in jaw_signs]
    arm_srs = ctx.srs[arm]
    found = []
    for sg in jaw_signs:
        y = sg * JAW0
        T = np.eye(4)
        T[:3, :3] = np.column_stack([np.cross(y, app), y, app])
        T[:3, 3] = tgt
        for psi in np.linspace(-np.pi, np.pi, 360, endpoint=False):
            for r in arm_srs.ik_full(T, psi):
                if r["pos_err"] <= 1e-5 and r["rot_err"] <= 1e-4 and r["in_limits"]:
                    found.append((ik.margin(r["q"]), r["q"]))
    found.sort(key=lambda t: -t[0])
    srs = []
    for mg, q in found:
        if all(np.abs(q - o).max() > 0.08 for o in srs):
            srs.append(q)
        if len(srs) >= n:
            break
    merged = list(dls) + [q for q in srs if all(np.abs(q - o).max() > 0.08 for o in dls)]
    return dls, srs, merged, tgt, app


def srs_unlimited(ctx, arm, tab):
    """SRS re-solve ignoring joint limits: the candidate (psi, branch, jaw sign) with the smallest max joint-limit violation."""
    app = ctx.Ro @ APP0[tab]
    tgt = ctx.site[tab] - ctx.shift * app
    a = ctx.srs[arm]
    best = None
    n_exact = 0
    for sg in (1, -1):
        y = sg * JAW0
        T = np.eye(4)
        T[:3, :3] = np.column_stack([np.cross(y, app), y, app])
        T[:3, 3] = tgt
        for psi in np.linspace(-np.pi, np.pi, 360, endpoint=False):
            for r in a.ik_full(T, psi):
                if r["pos_err"] <= 1e-5 and r["rot_err"] <= 1e-4:
                    n_exact += 1
                    viol = np.maximum(np.maximum(a.lo - r["q"], r["q"] - a.hi), 0.0)
                    if best is None or viol.max() < best[0]:
                        best = (float(viol.max()), viol, r["q"], sg, float(psi), r["branch"])
    if best is None:
        return dict(reachable=False, note="no exact SRS solution at any psi (target out of reach / singular)")
    viol = best[1]
    return dict(reachable=True, n_exact_solutions=n_exact, max_violation_rad=best[0], jaw_sign=best[3], psi=best[4], branch=list(best[5]),
                joints_exceeding={f"joint{j+1}": float(v) for j, v in enumerate(viol) if v > 0},
                limits=dict(lo=a.lo.tolist(), hi=a.hi.tolist()), q=best[2].tolist())


def evaluate(ctx, tabs, dls_seeds, jaw_signs=(1, -1), diag=False, check_base=False, i=0):
    """one choice (base already set).  tabs = {arm: tab}.  -> dict(ok, n_cand, ...).  diag=True: no pruning, full pair tables."""
    cand, nd, ns = {}, {}, {}
    for k, s in enumerate(SIDES):
        dls, srs, mg, tgt, app = candidates(ctx, s, tabs[s], k, dls_seeds, jaw_signs)
        cand[s] = mg
        nd[s], ns[s] = len(dls), len(srs)
    out = dict(n_dls=dict(nd), n_srs=dict(ns), n_cand={s: len(cand[s]) for s in SIDES})
    if any(len(cand[s]) == 0 for s in SIDES):
        out.update(ok=False, step="IK (joint limit)")
        return out
    sh = {s: [ctx.single(s, q) for q in cand[s]] for s in SIDES}
    keep = {s: [k for k in range(len(cand[s])) if sh[s][k][0] >= THR] for s in SIDES}
    out["n_single_hold_pass"] = {s: len(keep[s]) for s in SIDES}
    if not diag and any(len(keep[s]) == 0 for s in SIDES):
        out.update(ok=False, step="hold clearance")
        return out
    idx = {s: (range(len(cand[s])) if diag else keep[s]) for s in SIDES}
    ql, sl = {}, {}
    for s in SIDES:
        for k in idx[s]:
            ql[(s, k)] = ctx.lift_q(s, cand[s][k])
            sl[(s, k)] = ctx.single(s, ql[(s, k)])
    keepl = {s: [k for k in keep[s] if sl[(s, k)][0] >= THR] for s in SIDES}
    out["n_single_lift_pass"] = {s: len(keepl[s]) for s in SIDES}
    best_hold = (-1e9, None)
    best_lift_among_hold = (-1e9, None)
    n_hold_pairs = n_both = 0
    ok_pair = None
    scored = []
    for a, b in itertools.product(idx["left"], idx["right"]):
        h1, h2 = sh["left"][a], sh["right"][b]
        if not diag and (h1[0] < THR or h2[0] < THR):
            continue
        aa = ctx.arm_arm(cand["left"][a], cand["right"][b])
        cat = min(((h1[0], ("left", h1[1])), (h2[0], ("right", h2[1])), (aa[0], ("arm_arm", aa[1]))), key=lambda t: t[0])
        if cat[0] > best_hold[0]:
            best_hold = (cat[0], cat[1])
        if cat[0] >= THR:
            n_hold_pairs += 1
            scored.append((min(ctx.ik["left"].margin(cand["left"][a]), ctx.ik["right"].margin(cand["right"][b])), a, b))
    out["n_hold_pairs_pass"] = n_hold_pairs
    out["best_hold_clear_m"] = None if best_hold[1] is None else best_hold[0]
    out["best_hold_pair"] = best_hold[1]
    scored.sort(key=lambda t: -t[0])
    for sc, a, b in scored:
        l1, l2 = sl[("left", a)], sl[("right", b)]
        if l1[0] < THR or l2[0] < THR:
            cat = min(((l1[0], ("left", l1[1])), (l2[0], ("right", l2[1]))), key=lambda t: t[0])
        else:
            aa = ctx.arm_arm(ql[("left", a)], ql[("right", b)])
            cat = min(((l1[0], ("left", l1[1])), (l2[0], ("right", l2[1])), (aa[0], ("arm_arm", aa[1]))), key=lambda t: t[0])
        if cat[0] > best_lift_among_hold[0]:
            best_lift_among_hold = (cat[0], cat[1])
        if cat[0] >= THR:
            ok_pair = (sc, a, b)
            n_both += 1
            if not diag:
                break
    out["best_lift_clear_among_hold_pass_m"] = None if best_lift_among_hold[1] is None else best_lift_among_hold[0]
    out["best_lift_pair"] = best_lift_among_hold[1]
    out["n_both_pairs_pass"] = n_both if diag else (1 if ok_pair else 0)
    out["ok"] = ok_pair is not None
    if ok_pair is not None:
        out["margin"] = ok_pair[0]
    else:
        out["step"] = "hold clearance" if n_hold_pairs == 0 else "lift clearance"
    if check_base:
        bc = ctx.base_clear()
        out["base_clear_m"], out["base_pair"] = bc
    return out


# ------------------------------------------------------------------------------------------------------------------------------ world info, mug column
def world_info(i, w, task):
    """per-world description: the geometry draw (GP.draw), the object footprint / height and the mug count."""
    dr = GP.draw(task, i)
    if TK.task(task).kind == "box":                         # a box task (crate); the others carry a tray with mugs
        size = [float(v) for v in w.box_outer]
        n_cups = 0
    else:
        size = [float(w.tray_lx), float(w.tray_ly), float(w.base_t + w.rim_h)]      # tray body (base plate + rim); the mugs stand above it
        n_cups = int(w.n_cups)
    yaw = float(np.rad2deg(w.obj_yaw))
    return dict(world=i, task=task, obj_yaw_deg=yaw, crate_yaw_deg=yaw, obj_dx=dr.get("obj_dx"), obj_dy=dr.get("obj_dy"), obj_xy=list(map(float, w.obj_xy)),
                crate_size=size, counter_dz=dr.get("counter_dz"), n_cups=n_cups)


def cup_clear(world, q, grasp=None, base_pose=None):
    """MODEL diagnostic: min GJK distance [m] of the claw geoms, and of all robot geoms, vs the `cup*` geoms at the hold pose q ({side: q7}) and at the lift pose (PoseIK, +LIFT, as solve),
    in the hold scene (nyu_hold._model of the world, base moved by base_pose, claws at the hold opening of the grasp's pitch).  None when the world has no mugs."""
    gs = NH._grasp_norm(grasp)
    pitch = 0.0 if gs is None else gs[2]
    m, d = NH._model(world) if base_pose is None else NH._model(world, base_pose)
    cups = CL.cup_geoms(m, "obj")
    if not cups:
        return None
    NH.set_grip(m, d, shift=NH.SHIFT_M, world=world, pitch=pitch) if pitch != 0.0 else NH.set_grip(m, d, shift=NH.SHIFT_M, world=world)
    ik = {s: ArmIK(m, s) for s in SIDES}
    robot, _, _ = CL.classify(m, "obj")
    out = {}
    qs = {"hold": {s: np.asarray(q[s], float) for s in SIDES}}
    pik = {s: K.PoseIK(m, s) for s in SIDES}
    ql = {}
    for s in SIDES:
        p0, R0 = pik[s].ik.pose(qs["hold"][s])
        ql[s], _ = pik[s].solve(p0 + [0, 0, LIFT], R0, qs["hold"][s], q_post=qs["hold"][s], k_post=0.1, iters=200, tol=1e-9)
    qs["lift"] = ql
    for at, qq in qs.items():
        for s in SIDES:
            d.qpos[ik[s].qa] = qq[s]
        mujoco.mj_forward(m, d)
        claw, anyg = CL._DMAX, CL._DMAX
        for s in SIDES:
            for g in robot[s]:
                for c in cups:
                    v = CL._dist(m, d, g, c)
                    anyg = min(anyg, v)
                    if CL._is_grip(m, g):
                        claw = min(claw, v)
        out[at] = dict(claw_m=float(claw), robot_m=float(anyg))
    return dict(claw_min_m=min(out["hold"]["claw_m"], out["lift"]["claw_m"]), robot_min_m=min(out["hold"]["robot_m"], out["lift"]["robot_m"]), at=out)


# ------------------------------------------------------------------------------------------------------------------------------ one world
def _cell_subset(cells, max_cells):
    if max_cells:      # smoke only: a spread-out subset of the grid
        cells = cells[::max(1, len(cells) // max_cells)][:max_cells]
    return cells


def verdict(res):
    """04_search.verdict (box-comparable, stage 1 ignored)."""
    fixes = []
    a = res.get("alt", {})
    if a.get("jaw_plus_only", {}).get("ok"):
        fixes.append("jaw_plus_only")
    if a.get("jaw_minus_only", {}).get("ok"):
        fixes.append("jaw_minus_only")
    if a.get("swap_tabs_base0", {}).get("ok"):
        fixes.append("swap_tabs")
    g = res.get("grid", {})
    nb = sum(1 for r in g.get("base_grid", []) if r["ok"])
    ns = sum(1 for r in g.get("swap_grid", []) if r["ok"])
    if nb:
        fixes.append(f"base_move({nb} cells)")
    if ns:
        fixes.append(f"swap+base_move({ns} cells)")
    if "grid" not in res:
        return ("B: " + ",".join(fixes) if fixes else "A?: only default-base alternatives tried (grid not run)")
    return "B: " + ",".join(fixes) if fixes else "A: no feasible grasp under any tried alternative"


def verdict_full(res):
    """the full class including stage 1."""
    if res.get("default_ok"):
        return "reachable (default)"
    s1 = [r["spec_name"] for r in res.get("stage1", {}).get("specs", []) if r["ok"]]
    if s1:
        return "reachable (grasp choice at base0: " + ", ".join(s1) + ")"
    g = res.get("grid", {})
    nb = sum(1 for r in g.get("base_grid", []) if r["ok"])
    ns = sum(1 for r in g.get("swap_grid", []) if r["ok"])
    if nb or ns:
        return f"base_move ({nb + ns} cells" + (f", {ns} swap)" if ns else ")")
    a = res.get("alt", {})
    if any(a.get(k, {}).get("ok") for k in ("jaw_plus_only", "jaw_minus_only", "swap_tabs_base0")):
        return "reachable (alternative at base0: jaw sign / tab swap)"
    return "unreachable (all tried)"


def unreachable_reason(res):
    """at the default grasp: finger-vs-counter | joint-7 limit | other."""
    d = res.get("default", {})
    if d.get("step") == "IK (joint limit)":
        js = set()
        for s in SIDES:
            u = res.get("ik_unlimited", {}).get(s, {})
            js |= set(u.get("joints_exceeding", {}))
        return "joint-7 limit" if js == {"joint7"} or "joint7" in js else "other"
    if d.get("step") == "hold clearance":
        pr = d.get("best_hold_pair")
        if pr and isinstance(pr[1], (list, tuple)) and "counter" in str(pr[1][1]) and "finger" in str(pr[1][0]):
            return "finger-vs-counter"
    return "other"


def run_world(i, task, stages=(0, 1, 2, 3), alt_dls_seeds=0, grid=True, assert_repro=True, dls_seeds=80, max_cells=0):
    t0 = time.time()
    seed, w = SM.behind_world(task, i)
    res = world_info(i, w, task)
    res["cpu_tag"] = NH._cpu_tag()
    res["stages"] = list(stages)
    res["assumed"] = dict(grid_d=GRID_D, grid_yaw_deg=GRID_YAW, pitch_list_deg=list(PITCH_LIST_DEG),
                          note="search ranges are ASSUMED (ours, 11-20; pitch step 11-20 step 12); yaw about the swerve rotation centre; alt DLS seeds=%d (SRS exact always on)" % alt_dls_seeds)
    res["scene"] = "plain fixed-base scene of nyu_hold._model (as hold_pose in the planner path; no counter2 / table2 / bookcase)"
    ctx = Ctx(w)
    tabs0 = {"left": "left", "right": "right"}
    swap = {"left": "right", "right": "left"}
    # ---- stage 0
    de = evaluate(ctx, tabs0, dls_seeds, diag=True, check_base=True)
    res["default"] = de
    res["default_ok"] = bool(de["ok"])
    ref = bool(de["ok"])
    if assert_repro:
        try:
            ref_r = NH.solve(w)
            ref = True
        except RuntimeError:
            ref_r, ref = None, False
        res["nyu_hold_solve_ok"] = ref
        res["repro_match"] = (ref == de["ok"])
    if not de["ok"] and de.get("step") == "IK (joint limit)":
        res["ik_unlimited"] = {s: srs_unlimited(ctx, s, tabs0[s]) for s in SIDES if de["n_cand"][s] == 0}
    if de["ok"] and ref:
        rep = NH.hold_report(w)
        res["default_hold_report"] = dict(clear_min_m=rep["clear_min_m"], pair=rep["pair"])
        res["cup_clear"] = cup_clear(w, rep["q"])
    res["t_default_s"] = time.time() - t0
    if de["ok"]:
        res["verdict"] = res["verdict_full"] = "reachable (default)"
        res["t_s"] = time.time() - t0
        return res
    alts = {}
    for nm, js in (("jaw_plus_only", (1,)), ("jaw_minus_only", (-1,))):
        r = evaluate(ctx, tabs0, dls_seeds, jaw_signs=js)
        alts[nm] = dict(ok=bool(r["ok"]), n_cand=r["n_cand"], step=r.get("step"))
    r = evaluate(ctx, swap, dls_seeds, diag=True)
    alts["swap_tabs_base0"] = dict(ok=bool(r["ok"]), n_cand=r["n_cand"], step=r.get("step"), best_hold_clear_m=r.get("best_hold_clear_m"),
                                   best_hold_pair=r.get("best_hold_pair"), best_lift_clear_among_hold_pass_m=r.get("best_lift_clear_among_hold_pass_m"))
    res["alt"] = alts
    # ---- stage 1: grasp alternatives at the nominal base through the public API
    if 1 in stages:
        t1 = time.time()
        rows = []
        for sp in grasp_specs():
            rep = NH.hold_report(w, grasp=sp)
            row = dict(spec=sp, spec_name=spec_name(sp), ok=bool(rep["ok"]), step=(rep.get("evidence") or {}).get("step"))
            if rep["ok"]:
                row.update(clear_min_m=rep["clear_min_m"], margin_min=float(min(min(v) for v in rep["margin_by_joint"].values())), pair=rep["pair"])
                row["cup_clear"] = cup_clear(w, rep["q"], grasp=sp)
            else:
                ev = rep.get("evidence") or {}
                row["evidence"] = ev          # JSON-safe by construction (nyu_hold._NoHold.evidence)
            rows.append(row)
        res["stage1"] = dict(specs=rows, n_ok=sum(1 for r in rows if r["ok"]), t_s=time.time() - t1)
    # ---- stage 2: base grid
    if grid and 2 in stages:
        gr = {"base_grid": [], "swap_grid": []}
        t2 = time.time()
        cells = _cell_subset([c for c in itertools.product(GRID_D, GRID_D, GRID_YAW) if c != (0.0, 0.0, 0)], max_cells)
        for dx, dy, dyaw in cells:
            ctx.set_base((dx, dy, dyaw))
            bc = ctx.base_clear()
            row = dict(off=[dx, dy, dyaw], base_clear_m=bc[0], base_pair=bc[1])
            if bc[0] < THR:
                row["blocked_by_base_clearance"] = True      # the moved base itself is < 5 mm from the scene: infeasible, arm IK not run
                gr["base_grid"].append(dict(row, ok=False, step="base clearance"))
                gr["swap_grid"].append(dict(row, ok=False, step="base clearance"))
                continue
            for key, tb in (("base_grid", tabs0), ("swap_grid", swap)):
                r = evaluate(ctx, tb, alt_dls_seeds)
                gr[key].append(dict(row, ok=bool(r["ok"]), step=r.get("step"), n_cand=r["n_cand"]))
        ctx.set_base((0.0, 0.0, 0))
        res["grid"] = gr
        res["t_grid_s"] = time.time() - t2
    # ---- stage 3: re-solve the best passing cell through the planner path
    if 3 in stages and "grid" in res:
        best = None
        for key, sp in (("base_grid", None), ("swap_grid", dict(side="swap", roll_deg=None, pitch_deg=0.0))):
            for r in res["grid"][key]:
                if r["ok"] and (best is None or r["base_clear_m"] > best[0]):
                    best = (r["base_clear_m"], key, sp, r["off"])
        if best is not None:
            _, key, sp, off = best
            rep = NH.hold_report(w, grasp=sp, base_pose=tuple(off))
            res["stage3"] = dict(grid=key, cell=off, grasp=sp, base_clear_m=best[0], agree=bool(rep["ok"]), clear_min_m=rep["clear_min_m"], evidence=rep.get("evidence"))
            if rep["ok"]:
                res["stage3"]["cup_clear"] = cup_clear(w, rep["q"], grasp=sp, base_pose=tuple(off))
        else:
            res["stage3"] = None
    res["verdict"] = verdict(res)
    res["verdict_full"] = verdict_full(res)
    res["unreachable_reason"] = unreachable_reason(res)
    res["t_s"] = time.time() - t0
    return res


def _write_atomic(path, text):
    path = pathlib.Path(path)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def _one(args):
    i, task, out, kw = args
    f = pathlib.Path(out) / f"w{i:02d}.json"
    if f.exists():
        return i, "exists"
    import traceback
    try:
        r = run_world(i, task, **kw)
    except Exception:
        r = dict(world=i, task=task, error=traceback.format_exc())
    _write_atomic(f, json.dumps(r, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    return i, r.get("verdict_full", "error")


def parse_worlds(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


# ------------------------------------------------------------------------------------------------------------------------------ summary
def summarize(out_dir):
    import collections
    rows = [json.load(open(f)) for f in sorted(pathlib.Path(out_dir).glob("w[0-9][0-9].json"))]
    ok_rows = [r for r in rows if "default_ok" in r]
    err = [r for r in rows if "error" in r]
    L = []
    P = L.append
    reach = [r for r in ok_rows if r["default_ok"]]
    ref = [r for r in ok_rows if not r["default_ok"]]
    mism = [r["world"] for r in ok_rows if r.get("repro_match") is False]
    cpus = sorted({r.get("cpu_tag") for r in rows})
    P(f"worlds read: {len(rows)}; default-reachable: {len(reach)}; refusing: {len(ref)}; errors: {len(err)}; repro mismatches vs nyu_hold.solve: {mism or 'none'}; cpu: {cpus}\n")
    P("| world | yaw deg | dx cm | dy cm | obj LxWxH cm | cups | dz cm | step | detail | reason | best hold clr mm | box-comparable | full | cup clr mm (claw) |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    f = lambda x, n=1, k=1.0: "-" if x is None else f"{x*k:.{n}f}"
    cnt_box, cnt_full, cnt_step, cnt_reason, cnt_joint = (collections.Counter() for _ in range(5))
    for r in ref:
        d = r["default"]
        det = ""
        if d.get("step") == "IK (joint limit)":
            js = []
            for s in SIDES:
                u = r.get("ik_unlimited", {}).get(s, {})
                js += [f"{s[0].upper()}:{j}(+{v:.2f})" for j, v in u.get("joints_exceeding", {}).items()] or ([f"{s[0].upper()}:unreachable"] if u and not u.get("reachable") else [])
            det = ",".join(js)
            for j in js:
                cnt_joint[j.split("(")[0]] += 1
        else:
            det = f"{d.get('best_hold_pair') or d.get('best_lift_pair')}"
        cc = None
        for sec in (r.get("stage3") or {}).get("cup_clear"), *[(x.get("cup_clear")) for x in r.get("stage1", {}).get("specs", []) if x["ok"]]:
            if sec:
                cc = sec["claw_min_m"] if cc is None else min(cc, sec["claw_min_m"])
        sz = "x".join(f"{x*100:.0f}" for x in r["crate_size"])
        vb, vf = r.get("verdict", "(alternatives not run)"), r.get("verdict_full", "-")
        P(f"| {r['world']} | {r['obj_yaw_deg']:.1f} | {f(r['obj_dx'],1,100)} | {f(r['obj_dy'],1,100)} | {sz} | {r.get('n_cups', 0)} | {f(r['counter_dz'],1,100)} | {d.get('step')} | {det} | {r.get('unreachable_reason', '-')} | "
          f"{f(d.get('best_hold_clear_m'),1,1e3)} | {vb} | {vf} | {f(cc,1,1e3)} |")
        cnt_box["B" if vb.startswith("B") else "A" if vb.startswith("A") else vb] += 1
        cnt_full[vf.split(" (")[0] if vf.startswith(("reachable", "base_move", "unreachable")) else vf] += 1
        cnt_step[d.get("step")] += 1
        cnt_reason[r.get("unreachable_reason", "-")] += 1
    P("")
    nA = cnt_box.get("A", 0)
    nB = cnt_box.get("B", 0)
    P(f"box-comparable counts (stage 1 ignored): reachable (default) {len(reach)} / base-move (B) {nB} / unreachable (A) {nA}")
    P(f"full counts (stage 1 included): reachable (default) {len(reach)}; refusing worlds -> {dict(cnt_full)}")
    P(f"failing step at the default choice: {dict(cnt_step)}")
    P(f"unreachable-reason histogram (all refusing worlds, default grasp): {dict(cnt_reason)}")
    P(f"joints over the limit at the default (side:joint): {dict(cnt_joint)}")
    s3 = [r["stage3"] for r in ok_rows if r.get("stage3")]
    P(f"stage 3 (planner-path re-solve of the best cell): n={len(s3)}, agree {sum(1 for s in s3 if s['agree'])}, disagree {sum(1 for s in s3 if not s['agree'])}")
    cl = [x["claw_min_m"] for r in ok_rows for x in ([r.get("cup_clear")] + [r.get("stage3", {}) and r["stage3"].get("cup_clear")] + [y.get("cup_clear") for y in r.get("stage1", {}).get("specs", []) if y["ok"]]) if x]
    if cl:
        P(f"claw-vs-mug min distance over passing hold/lift poses (stages 0, 1, 3): n={len(cl)}, min {min(cl)*1e3:.1f} mm, p50 {float(np.median(cl))*1e3:.1f} mm (information; the 5 mm row is in clearance.report)")
    t = [r["t_s"] for r in rows if "t_s" in r]
    if t:
        P(f"runtime per world: min {min(t):.0f} s, mean {sum(t)/len(t):.0f} s, max {max(t):.0f} s")
    P("\nASSUMED: base grid dx,dy in -0.20..0.20 m step 0.05, dyaw -15..15 deg step 5 (11-20); PITCH_LIST_DEG (-10, -5, 0, 5, 10) (step 12). Guarantee type: sampled (grid / spec list); a refusal is over the tried set only.")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=TASKS, required=True)
    ap.add_argument("--worlds", default="0-49")
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--stages", default="0,1,2,3")
    ap.add_argument("--alt-dls-seeds", type=int, default=0, help="DLS seeds per arm in base-grid cells (0 = SRS exact only)")
    ap.add_argument("--no-grid", action="store_true")
    ap.add_argument("--no-assert", action="store_true")
    ap.add_argument("--max-cells", type=int, default=0, help="smoke only: evaluate a spread-out subset of the base grid")
    ap.add_argument("--summary", action="store_true", help="print the table of the per-world JSONs in --out and exit")
    ap.add_argument("--md", default=None)
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out)
    if a.summary:
        txt = summarize(out)
        print(txt)
        if a.md:
            pathlib.Path(a.md).write_text(txt)
        return
    out.mkdir(parents=True, exist_ok=True)
    kw = dict(stages=tuple(int(x) for x in a.stages.split(",")), alt_dls_seeds=a.alt_dls_seeds, grid=not a.no_grid, assert_repro=not a.no_assert, max_cells=a.max_cells)
    jobs = [(i, a.task, str(out), kw) for i in parse_worlds(a.worlds)]
    if a.procs > 1:
        import multiprocessing as mp
        with mp.Pool(a.procs, maxtasksperchild=3) as p:
            for i, v in p.imap_unordered(_one, jobs):
                print(i, v, flush=True)
    else:
        for j in jobs:
            print(*_one(j), flush=True)


if __name__ == "__main__":
    main()
