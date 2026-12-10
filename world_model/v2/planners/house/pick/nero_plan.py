"""pick/nero_plan.py -- the pick session's planning step for arms=nero.  SIMULATION ONLY, worker thread (no stepping, no hardware).

    plan_proposal(model, data, base_pose, prop, mass_kg) -> NeroWaypoints | PickRefusal

`prop` = one session proposal (robot frame: centroid (x, y, z), extent (a, b, h), yaw = direction of the `a` axis, top_z, base_z).  It becomes a `PickTarget`
(world frame: base pose applied; half extents (a/2, b/2, h/2) along (yaw, yaw + 90 deg)) for `planners.pick_grasp.plan_pick`, which runs on `data` (the session's COPY of the
sim state; `plan_pick` never writes it).  The result carries the planner's legs plus a TRANSIT leg (current arm pose -> pre-grasp, joint-space straight line, sampled with the
same clearance backend as the planner; a via pose above the pre-grasp when the straight line collides) so the whole motion the skill executes has been clearance-checked.
A refusal keeps the planner's code (UNREACHABLE | COLLISION | NO_GRASP_FIT | PAYLOAD) and its one-line reason.

mass range of the target: the object's mass estimate `mass_kg` is the session's planner decision (`checks.house.pick.assign.est_mass`: DENSITY_PRIOR 100 kg/m3 ASSUMED
x OBB volume, or the VLM mass when larger); the range is the point (mass_kg, mass_kg).  No margin is added: the payload gate is as sharp as that estimate.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from world_model.v2.backends.pick_clearance import PickClearance
from world_model.v2.planners.pick_grasp import GraspPlan, PickCfg, PickRefusal, PickTarget, plan_pick, tool_rotation   # noqa: F401
from world_model.v2.robots.nero_arm.srs_ik import IKSolution, SRSArm, solve_pose

TRANSIT_STEP_RAD = 0.05          # ASSUMED: max joint change between two clearance samples of the transit leg (= PickCfg.leg_step_rad, the planner's own step)
RRT_ITERS = 4000                 # ASSUMED: RRT-Connect iteration cap of the transit search (joint space, the planner's clearance backend as the collision test)
RRT_TIME_S = 25.0                # ASSUMED: wall-time cap of that search [s]
RRT_STEP_RAD = 0.25              # ASSUMED: RRT extension step (inf-norm) and edge-check resolution is TRANSIT_STEP_RAD
RRT_SEED = 0                     # fixed: the same snapshot gives the same path
VIA_RAISE_M = (0.10, 0.18)       # ASSUMED: heights above the pre-grasp tried for a via pose when the straight transit collides


@dataclass
class NeroWaypoints:
    """what the skill executes (arms=nero): joint-space polylines per arm, all lock-step (same number of samples for both arms of a squeeze)."""
    mode: str                                   # "single" | "bimanual" (two-arm squeeze)
    arms: tuple
    plan: GraspPlan
    transit: dict                               # arm -> [q (7,), ...]  current pose -> (via ->) pre-grasp
    approach: dict                              # arm -> [q, ...]       pre-grasp -> grasp
    q_grasp: dict
    lift: dict                                  # arm -> [q, ...]       grasp -> lift
    width: float                                # closing width of the grasp [m]
    squeeze: bool = False
    ik: dict = field(default_factory=dict)
    note: str = ""


def target_from_proposal(prop, base_pose, mass_kg):
    """PickTarget (world frame) of a session proposal (robot frame).  `name` = the proposal's instance-segment body (`_gt`, the PRIVILEGED instance partition of propose.py, the same
    stand-in the proposals already use): plan_pick drops that body's geoms from the obstacles and checks against the ESTIMATED box instead; no object is taken from the model."""
    a, b, h = (float(v) for v in prop["extent"])
    c = np.asarray(prop["centroid"], float)
    cy, sy = math.cos(base_pose[2]), math.sin(base_pose[2])
    cx_w = base_pose[0] + cy * c[0] - sy * c[1]
    cy_w = base_pose[1] + sy * c[0] + cy * c[1]
    zc = 0.5 * (float(prop["top_z"]) + float(prop["base_z"]))
    return PickTarget(center=(float(cx_w), float(cy_w), zc), half_extents=(a / 2, b / 2, h / 2), yaw=float(prop["yaw"]) + float(base_pose[2]),
                      mass_kg=(float(mass_kg), float(mass_kg)), name=str(prop.get("_gt") or ""))


def _leg(plan, name, arm):
    for n, a, wps in plan.legs:
        if n == name and a == arm:
            return [np.asarray(q, float) for q in wps]
    raise KeyError((name, arm))


def _line(q0, q1, step):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    n = max(1, int(math.ceil(float(np.max(np.abs(q1 - q0))) / step)))
    return [q0 + (q1 - q0) * i / n for i in range(n + 1)]


def _line_through(qs, step):
    """polyline through the joint vectors qs, resampled at most `step` apart (inf-norm)."""
    out = [np.asarray(qs[0], float)]
    for a, b in zip(qs[:-1], qs[1:]):
        out += _line(a, b, step)[1:]
    return out


def _rrt_connect(pc, arms, q0, qg, cmin, model):
    """joint-space RRT-Connect over the active arms (their joint vectors concatenated) from q0 to qg; every sample and edge point has clearance >= cmin (jaws open, everything but the
    target).  -> [ {arm: q} ... ] waypoints (shortcut-smoothed) or None."""
    import time as _t
    rng = np.random.default_rng(RRT_SEED)
    arms = tuple(arms)
    lo = np.concatenate([np.array([model.joint(f"{s}_arm_joint{i}").range[0] for i in range(1, 8)]) for s in arms]) + 0.02
    hi = np.concatenate([np.array([model.joint(f"{s}_arm_joint{i}").range[1] for i in range(1, 8)]) for s in arms]) - 0.02
    cat = lambda qs: np.concatenate([qs[s] for s in arms])
    split = lambda v: {s: v[7 * k:7 * k + 7] for k, s in enumerate(arms)}
    free = lambda v: pc.measure(split(v), target="all", depth=False)[0] >= cmin

    def edge_ok(a, b):
        n = max(1, int(math.ceil(float(np.max(np.abs(b - a))) / TRANSIT_STEP_RAD)))
        return all(free(a + (b - a) * i / n) for i in range(1, n + 1))

    def extend(tree, target, greedy):
        """grow `tree` (list of (q, parent)) toward `target`; greedy = keep stepping until blocked.  -> (status, index of the last added node)"""
        ni = int(np.argmin([np.max(np.abs(q - target)) for q, _ in tree]))
        last = ni
        while True:
            q = tree[last][0]
            d = target - q
            n = float(np.max(np.abs(d)))
            if n <= RRT_STEP_RAD:
                new = target.copy()
            else:
                new = q + d * (RRT_STEP_RAD / n)
            if not edge_ok(q, new):
                return ("blocked" if last != ni or not greedy else "blocked"), last
            tree.append((new, last))
            last = len(tree) - 1
            if np.max(np.abs(new - target)) < 1e-9:
                return "reached", last
            if not greedy:
                return "advanced", last

    a0, g0 = cat(q0), cat(qg)
    if not (free(a0) and free(g0)):
        return None
    ta, tb = [(a0, -1)], [(g0, -1)]
    t_end = _t.time() + RRT_TIME_S
    swap = False
    for _ in range(RRT_ITERS):
        if _t.time() > t_end:
            break
        xr = rng.uniform(lo, hi) if rng.random() > 0.1 else (tb if not swap else ta)[0][0]
        grow, other = (ta, tb) if not swap else (tb, ta)
        st, i = extend(grow, xr, greedy=False)
        if st != "blocked":
            st2, j = extend(other, grow[i][0], greedy=True)
            if st2 == "reached":
                pa, pb = (grow, other) if not swap else (other, grow)
                ia, ib = (i, j) if not swap else (j, i)
                fwd, k = [], ia
                while k != -1:
                    fwd.append(pa[k][0]); k = pa[k][1]
                fwd.reverse()
                k = ib
                while k != -1:
                    fwd.append(pb[k][0]); k = pb[k][1]
                path = fwd
                for _s in range(40):                         # shortcut smoothing
                    if len(path) < 3:
                        break
                    i1, i2 = sorted(rng.integers(0, len(path), 2))
                    if i2 - i1 > 1 and edge_ok(path[i1], path[i2]):
                        path = path[:i1 + 1] + path[i2:]
                return [split(v) for v in path]
        swap = not swap
    return None


def _transit_leg(model, data, plan, target, cfg):
    """-> (transit dict arm -> [q...], None) or (None, why).  Straight joint-space line from the snapshot pose of each arm to its pre-grasp (lock-step), else via the
    pre-grasp raised by VIA_RAISE_M.  Samples are checked with the planner's clearance backend (everything except the target; the jaws stay open)."""
    pc = PickClearance(model, data, plan.arms, target.name, (tuple(target.center), tuple(target.half_extents), float(target.yaw)), cfg.target_match_tol_m, cfg.dmax_m, cfg.support_tol_m)
    cmin = cfg.clearance_min_m
    q0 = {s: pc.q0[s].copy() for s in plan.arms}
    qp = {s: np.asarray(plan.q[s]["pregrasp"], float) for s in plan.arms}

    def lock(paths):
        n = max(len(p) for p in paths.values())
        return {s: [p[min(i, len(p) - 1)] for i in range(n)] for s, p in paths.items()}

    def ok(paths):
        worst = cfg.dmax_m
        for i in range(len(next(iter(paths.values())))):
            v, pair = pc.measure({s: paths[s][i] for s in plan.arms}, target="all")
            if v < cmin:
                return False, (v, pair)
            worst = min(worst, v)
        return True, (worst, None)

    direct = lock({s: _line(q0[s], qp[s], TRANSIT_STEP_RAD) for s in plan.arms})
    good, info = ok(direct)
    if good:
        return direct, None
    last = info
    for dz in VIA_RAISE_M:
        via = {}
        for s in plan.arms:
            T = np.asarray(plan.grasp["ee_pregrasp"][s], float).copy()
            T[2, 3] += dz
            arm = SRSArm(model, s)
            arm.refresh_base(pc.d)
            sol = solve_pose(arm, T, seed=qp[s], psi_step_deg=cfg.psi_step_deg)
            if not isinstance(sol, IKSolution):
                break
            via[s] = sol.q
        if len(via) != len(plan.arms):
            continue
        path = lock({s: _line(q0[s], via[s], TRANSIT_STEP_RAD) + _line(via[s], qp[s], TRANSIT_STEP_RAD)[1:] for s in plan.arms})
        good, info = ok(path)
        if good:
            return path, None
        last = info
    path = _rrt_connect(pc, plan.arms, q0, qp, cmin, model)
    if path is not None:
        return lock({s: _line_through([p[s] for p in path], TRANSIT_STEP_RAD) for s in plan.arms}), None
    v, pair = last
    return None, (f"transit from the current arm pose collides ({pair[0]}|{pair[1]} {v * 1e3:.1f} mm < {cmin * 1e3:.0f} mm; direct line, via poses {VIA_RAISE_M} m above the pre-grasp "
                  f"and a {RRT_ITERS}-iteration / {RRT_TIME_S:.0f} s RRT-Connect in joint space found no clear path)")


def _planner_state(model, data):
    """a copy of `data` for plan_pick with the lift sliders at their model start value.  WORKAROUND until the pick-grasp-1209 fix lands: SRSArm.fk (the IK verification of
    plan_pick) runs on its own MjData whose lift is the START value (0), while the sim's lift sags ~0.2 mm under gravity; with a tolerance of 1e-6 m every solution is then
    rejected and plan_pick refuses UNREACHABLE ("shortfall inf").  The 0.2 mm is 25 times below the 5 mm clearance.  A base that moved since the model start is NOT handled here."""
    import mujoco
    d = mujoco.MjData(model)
    mujoco.mj_copyData(d, model, data)
    for i in (1, 2):
        try:
            d.qpos[model.jnt_qposadr[model.joint(f"Slider_{i}").id]] = 0.0
        except KeyError:
            pass
    mujoco.mj_forward(model, d)
    return d


def plan_proposal(model, data, base_pose, prop, mass_kg, arms=("left", "right"), cfg: PickCfg = PickCfg()):
    """see the module docstring.  `data` is read only."""
    data = _planner_state(model, data)
    target = target_from_proposal(prop, base_pose, mass_kg)
    plan = plan_pick(model, data, target, arms, cfg)
    if isinstance(plan, PickRefusal):
        return plan
    transit, why = _transit_leg(model, data, plan, target, cfg)
    if transit is None:
        return PickRefusal("COLLISION", why, dict(stage="transit", arms=plan.arms, grasp=plan.grasp.get("label")))
    arms_ = plan.arms
    sq = bool(plan.grasp.get("squeeze"))
    ap = {s: _leg(plan, "approach", s) for s in arms_}
    li = {s: _leg(plan, "lift", s) for s in arms_}
    qg = {s: np.asarray(plan.q[s]["grasp"], float) for s in arms_}
    return NeroWaypoints(mode="bimanual" if sq else "single", arms=arms_, plan=plan, transit=transit, approach=ap, q_grasp=qg, lift=li, width=float(plan.grasp["jaw_width_m"]), squeeze=sq,
                         ik=dict(label=plan.grasp.get("label"), clearance_min_m=plan.clearance_min_m, clearance_pair=plan.clearance_pair, joint_margin_min_rad=plan.joint_margin_min_rad,
                                 n_candidates=plan.n_candidates, n_ik=plan.n_ik),
                         note=f"{plan.grasp.get('label')} arm(s) {'+'.join(arms_)}")
