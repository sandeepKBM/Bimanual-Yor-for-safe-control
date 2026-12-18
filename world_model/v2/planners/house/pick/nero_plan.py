"""pick/nero_plan.py -- the pick session's planning step for arms=nero.  SIMULATION ONLY, worker thread (no stepping, no hardware).

    plan_proposal(model, data, base_pose, prop, mass_kg) -> NeroWaypoints | PickRefusal

`prop` = one session proposal (robot frame: centroid (x, y, z), extent (a, b, h), yaw = direction of the `a` axis, top_z, base_z).  It becomes a `PickTarget`
(world frame: base pose applied; half extents (a/2, b/2, h/2) along (yaw, yaw + 90 deg)) for `planners.pick_grasp.plan_pick`, which runs on `data` (the session's COPY of the
sim state; `plan_pick` never writes it).  HPP (USER 2026-12-09 "HPP only", "Whole body: base + lift + arm"): the grasp-candidate step (plan_pick) chooses WHERE to grasp (world-frame claw poses: pre-grasp, grasp, lift); HPP
(planners/hpp_pick.py -> planners/hpp/pick_server.py, backends/hpp_pick_problem.py) plans base x, y, yaw + lift + the active arm to the pre-grasp (idle arm locked), then the approach and
lift legs with base and lift locked.  The grasp-step checks (clearance at the grasp / pre-grasp / lift, jaw vs target, jaw closing, legs) are re-run by pick_clearance on the configuration HPP
chose (`grasp_step_checks`).  There is no fallback planner: what HPP cannot plan is refused by name: grasp_unreachable | hpp_no_path | hpp_error | timeout (planners/hpp_pick.REFUSALS),
hpp_two_arm_not_covered (a squeeze plan: the server is one-arm) and hpp_clearance (the grasp-step checks failed on HPP's configuration).  The old joint-space transit (`_transit_leg`,
RRT-Connect) stays in this file, unused.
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

TRANSIT_STEP_RAD = 0.05          # USER 2026-12-09 ("T3 numbers approved"): max joint change between two clearance samples of the transit leg (= PickCfg.leg_step_rad, the planner's own step)
RRT_ITERS = 4000                 # USER 2026-12-09 ("T3 numbers approved"): RRT-Connect iteration cap of the transit search (joint space, the planner's clearance backend as the collision test)
RRT_TIME_S = 25.0                # USER 2026-12-09 ("T3 numbers approved"): wall-time cap of that search [s]
RRT_STEP_RAD = 0.25              # USER 2026-12-09 ("T3 numbers approved"): RRT extension step (inf-norm) and edge-check resolution is TRANSIT_STEP_RAD
RRT_SEED = 0                     # fixed: the same snapshot gives the same path
VIA_RAISE_M = (0.10, 0.18)       # USER 2026-12-09 ("T3 numbers approved"): heights above the pre-grasp of the via poses (tried in this order, the first one before the direct line, the others after it).  The transit's last
                                 # leg is a descent onto the pre-grasp: the clearance check sees the ESTIMATED object box (one view, thinner than the object), and a descent keeps the
                                 # horizontal distance of the pre-grasp itself, where the direct joint-space line can sweep a jaw through the real object.


@dataclass
class WholeBody:
    """the whole-body transit of an HPP pick: per sample (lock-step with NeroWaypoints.transit[arm]) the base pose (x, y, yaw) [m, m, rad] and the lift height h [m]."""
    base: np.ndarray                            # (n, 3)
    lift: np.ndarray                            # (n,)
    info: dict = field(default_factory=dict)    # plan_s, cached, base_moved_m, lift_range_m, goal index, stats of the HPP parts, grasp-step checks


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
    wb: "WholeBody | None" = None               # HPP whole-body transit (base + lift with the arm); None = the old arm-only transit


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
    """-> (transit dict arm -> [q...], None) or (None, why).  Joint-space line from the snapshot pose of each arm to a via pose VIA_RAISE_M[0] above its pre-grasp, then down onto the pre-grasp (lock-step); else the direct
    line, else the higher via (VIA_RAISE_M[1]), else an RRT-Connect.  Samples are checked with the planner's clearance backend (everything except the target; the jaws stay open)."""
    pc = PickClearance(model, data, plan.arms, target.name, (tuple(target.center), tuple(target.half_extents), float(target.yaw)), cfg.target_match_tol_m, cfg.dmax_m, cfg.support_tol_m, cfg.clearance_min_m, cfg.same_arm_rule)
    cmin = cfg.clearance_min_m
    pc.set_phase("transit")                                           # the transit leg is judged with the TRANSIT e_j of each arm's card
    q0 = {s: pc.q0[s].copy() for s in plan.arms}
    qp = {s: np.asarray(plan.q[s]["pregrasp"], float) for s in plan.arms}

    def rec():
        """the same-arm record of this leg: the rule and cards of pc.same_rec, but the guarantee type is SAMPLED (the leg is checked at samples <= TRANSIT_STEP_RAD apart in joint space, not swept)."""
        r = dict(pc.same_rec)
        r.update(guarantee=f"sampled: the transit leg is checked at samples at most {TRANSIT_STEP_RAD} rad apart per joint (no sweep bound between them); each sample is judged by the rule "
                           "recorded here (proof under the MODEL geometry at that configuration, MEASURED e_j = max over n simulated episodes, not a bound)", leg_check="sampled", sample_step_rad=TRANSIT_STEP_RAD, phase="transit")
        return r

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

    last = None
    for dz in (VIA_RAISE_M[0], None) + tuple(VIA_RAISE_M[1:]):          # dz = None: the direct joint-space line
        if dz is None:
            path = lock({s: _line(q0[s], qp[s], TRANSIT_STEP_RAD) for s in plan.arms})
        else:
            via = {}
            for s in plan.arms:
                T = np.asarray(plan.grasp["ee_pregrasp"][s], float).copy()
                T[2, 3] += dz
                arm = SRSArm(model, s)
                arm.refresh_base(pc.d, sync_fk=True)
                sol = solve_pose(arm, T, seed=qp[s], psi_step_deg=cfg.psi_step_deg)
                if not isinstance(sol, IKSolution):
                    break
                via[s] = sol.q
            if len(via) != len(plan.arms):
                continue
            path = lock({s: _line(q0[s], via[s], TRANSIT_STEP_RAD) + _line(via[s], qp[s], TRANSIT_STEP_RAD)[1:] for s in plan.arms})
        good, info = ok(path)
        if good:
            return path, None, rec()
        last = info
    path = _rrt_connect(pc, plan.arms, q0, qp, cmin, model)
    if path is not None:
        return lock({s: _line_through([p[s] for p in path], TRANSIT_STEP_RAD) for s in plan.arms}), None, rec()
    v, pair = last
    mg = pc.pair_margin(pair[0], pair[1], v)
    what = f"{v * 1e3:.1f} mm < {cmin * 1e3:.0f} mm" if mg is None else f"same-arm hull distance {(v - (cmin - mg)) * 1e3:.1f} mm < margin {mg * 1e3:.1f} mm ({pc.same_rec['rule']})"
    return None, (f"transit from the current arm pose collides ({pair[0]}|{pair[1]} {what}; direct line, via poses {VIA_RAISE_M} m above the pre-grasp "
                  f"and a {RRT_ITERS}-iteration / {RRT_TIME_S:.0f} s RRT-Connect in joint space found no clear path)"), rec()


N_TRANSIT_SPOTS = 8              # ASSUMED: transit waypoints re-measured with pick_clearance (the arm vs everything, incl. the target) after HPP; each one builds a PickClearance (~0.1 s)
CLOSING_SAMPLES = 5              # = pick_grasp._closing: jaw-closing angles sampled between open and the contact angle (0, 1/4, ... 1 of it)


def _qarm(ex, arm, Q):
    """HPP q rows (n, 19) -> the active arm's (n, 7) joint vectors."""
    idx = [ex["q_map"][f"{arm}_arm_joint{i}"] for i in range(1, 8)]
    return np.asarray(Q, float)[:, idx]


def _scratch_at(model, data, ex, q):
    from world_model.v2.backends import hpp_pick_problem as HPR   # noqa: F401  (module import keeps the layering: planners may import backends)
    import mujoco
    s = mujoco.MjData(model)
    mujoco.mj_copyData(s, model, data)
    ex["q_to_state"](np.asarray(q, float), s)
    mujoco.mj_forward(model, s)
    return s


def grasp_step_checks(model, data, ex, plan, target, cfg, arm, q_pre, q_app, q_lift):
    """the grasp-step checks of pick_grasp._verify re-run on the configuration HPP chose (base, lift from `q_pre`: the HPP q at the pre-grasp; the arm legs `q_app`, `q_lift` = (n, 7)).
    Same rules, same backend (PickClearance): grasp pose (arm clearance >= clearance_min with the jaws open, jaws vs the object >= finger_transit_min), pre-grasp (everything incl. the
    object), jaw closing (jaw hulls vs everything but the object, 5 angles up to the plan's contact angle), approach leg samples, lift pose and lift leg samples (jaws closed, the object
    rides on the TCP, vs every static geom but its supports).  Sampled at the legs' own samples (not the planner's certified sweep).  -> (ok, dict(min clearance, pair, stage, per-stage))."""
    from world_model.v2.backends.pick_clearance import PEN_TOL_M, PickClearance
    cmin = cfg.clearance_min_m
    ftmin = cfg.finger_transit_min_m
    ds = _scratch_at(model, data, ex, q_pre)
    pc = PickClearance(model, ds, (arm,), target.name, (tuple(target.center), tuple(target.half_extents), float(target.yaw)), cfg.target_match_tol_m, cfg.dmax_m, cfg.support_tol_m)
    th_c = float(plan.grasp["jaw_close_theta_rad"])
    qg = {arm: np.asarray(q_app[-1], float)}
    qp = {arm: np.asarray(q_app[0], float)}
    per = {}
    worst = [cfg.dmax_m, None, ""]

    def note(stage, v, pair):
        per[stage] = min(per.get(stage, cfg.dmax_m), float(v))
        if v < worst[0]:
            worst[:] = [float(v), pair, stage]
        return v >= cmin

    ok = True
    pc.set_jaw(0.0)
    v, pair = pc.measure(qg, target="no_fingers", target_vs_static=True, depth=False)
    ok &= note("grasp", v, pair)
    fv = pc.finger_target_min(qg, per_finger=True, depth=True)
    if min(fv.values()) < ftmin - PEN_TOL_M:
        ok = False
        worst[:] = [min(fv.values()), ("jaw", "target"), "grasp (jaw)"]
    per["grasp_jaw_target"] = float(min(fv.values()))
    v, pair = pc.measure(qp, target="all", depth=False)
    ok &= note("pregrasp", v, pair)
    for k in range(CLOSING_SAMPLES):
        pc.set_jaw(th_c * k / (CLOSING_SAMPLES - 1))
        v, pair = pc.measure(qg, target="none", fingers_only=True, depth=False)
        ok &= note("closing", v, pair)
    pc.set_jaw(0.0)
    for q in q_app:
        qs = {arm: np.asarray(q, float)}
        v, pair = pc.measure(qs, target="no_fingers", depth=False)
        ok &= note("approach", v, pair)
        f = float(pc.finger_target_min(qs, depth=True))
        if f < ftmin - PEN_TOL_M:
            ok = False
            worst[:] = [f, ("jaw", "target"), "approach (jaw)"]
    pc.set_jaw(th_c)
    p_g = pc.tcp(qg, arm)
    for q in q_lift:
        qs = {arm: np.asarray(q, float)}
        v, pair = pc.measure(qs, target="no_fingers", target_shift=pc.tcp(qs, arm) - p_g, target_vs_static=True, depth=False)
        ok &= note("lift", v, pair)
    return bool(ok), dict(min_clearance_m=float(worst[0]), pair=worst[1], stage=worst[2], per_stage_min_m=per, clearance_min_m=float(cmin), n_approach=len(q_app), n_lift=len(q_lift),
                          guarantee="sampled at the legs' samples (not the planner's certified sweep)")


def transit_spot_checks(model, data, ex, target, cfg, arm, Q, n=N_TRANSIT_SPOTS, box=None):
    """pick_clearance (arm vs everything, the object included) at n evenly spaced transit waypoints, each on its own base / lift pose.  -> (min clearance, pair, index)."""
    from world_model.v2.backends.pick_clearance import PickClearance
    from world_model.v2.backends import hpp_pick_problem as HPR
    idx = sorted(set(np.linspace(0, len(Q) - 1, n).round().astype(int).tolist()))
    best = (cfg.dmax_m, None, -1)
    tc, th, ty = box if box is not None else HPR.transit_target(target.center, target.half_extents, target.yaw, np.asarray(Q[0], float)[:2])     # the transit box the problem used (scanned box + unseen depth + pad, scaled to the start)
    for i in idx:
        ds = _scratch_at(model, data, ex, Q[i])
        pc = PickClearance(model, ds, (arm,), target.name, (tc, th, ty), cfg.target_match_tol_m, cfg.dmax_m, cfg.support_tol_m)
        v, pair = pc.measure({arm: _qarm(ex, arm, Q[i:i + 1])[0]}, target="all", depth=False)
        if v < best[0]:
            best = (float(v), pair, int(i))
    return best


HPP_SEED = 0                    # the HPP planner's random seed (the cross-track card harness varies it to get different paths for the same problem; the plan cache key includes it through problem.json)


def _motion_bound_m(model, data, arm, step, r_corner, reach):
    """MODEL: an upper bound [m] on how far ANY robot point moves between two validation sub-samples.  validate_lines bounds (base translation + r_corner * |dyaw|) <= step, max(|dlift|, |djoint_j| over the 14
    arm joints) <= step.  So: base <= step * max(1, reach / r_corner) (a yaw step moves a point at radius `reach`, the MODEL arm_reach_m, by reach * dyaw), lift <= step, each arm joint j <= step * L_j
    (HPS.arm_joint_levers_m).  Sum of the three."""
    from world_model.v2.backends import hpp_pick_scene as HPS
    levers = HPS.arm_joint_levers_m(model, data, arm)
    return step * (max(1.0, reach / r_corner) + 1.0 + sum(levers))


def _hpp_whole_body(model, data, plan, target, cfg, work_dir=None, tracked=False):
    """-> (NeroWaypoints parts dict) or PickRefusal.  See the module docstring."""
    import tempfile
    import time as _t
    from world_model.v2.backends import hpp_pick_problem as HPR
    from world_model.v2.planners import hpp_pick as HP
    arm = plan.arms[0]
    t0 = _t.time()
    root = work_dir or HP.default_work_dir()
    root.mkdir(parents=True, exist_ok=True)
    out = tempfile.mkdtemp(prefix="q_", dir=str(root))
    try:
        pj, ctx = HPR.build_problem(out, model, data, plan, target, cfg, seed=HPP_SEED, tracked=tracked)
    except HPR.MissingCard as e:
        return PickRefusal("missing_card", str(e)[:300], dict(stage="export", arm=arm))
    except Exception as e:      # noqa: BLE001
        return PickRefusal("hpp_error", f"HPP problem export failed: {type(e).__name__}: {str(e)[:200]}", dict(stage="export", arm=arm))
    t_build = _t.time() - t0
    ep = ctx["problem"]["target_escape"]
    if ep["scale"] == 0.0 and ep["start_clearance_m"] is not None and ep["start_clearance_m"] < cfg.clearance_min_m:
        return PickRefusal("hpp_start_invalid", f"the start configuration is {ep['start_clearance_m'] * 1e3:.1f} mm from the scanned box (< {cfg.clearance_min_m * 1e3:.0f} mm): no box scale makes it valid", dict(stage="start", arm=arm, escape=ep))
    try:
        sol = HP.run(pj, cache_dir=root / "cache")
    except HP.HppPickRefused as e:
        return PickRefusal(e.code, e.reason, dict(stage="hpp", arm=arm, detail=e.detail, build_s=round(t_build, 2), plan_s=round(_t.time() - t0, 2)))
    ex = ctx["ex"]
    parts = sol["parts"]
    Qt = np.array(parts["transit"]["waypoints"], float)
    Qa = np.array(parts["approach"]["waypoints"], float)
    Ql = np.array(parts["lift"]["waypoints"], float)
    q_pre = Qa[0]
    ok, chk = grasp_step_checks(model, data, ex, plan, target, cfg, arm, q_pre, _qarm(ex, arm, Qa), _qarm(ex, arm, Ql))
    info = dict(arm=arm, build_s=round(t_build, 2), plan_s=round(_t.time() - t0, 2), cached=bool(sol["_meta"]["cached"]), hpp_solve_s=sol["_meta"].get("total_s"),
                transit=dict(n=len(Qt), solve_s=parts["transit"].get("solve_s"), nodes=parts["transit"].get("nodes"), stats=parts["transit"].get("stats")),
                approach_stats=parts["approach"].get("stats"), lift_stats=parts["lift"].get("stats"), goal=sol.get("goal"), grasp_step=chk, problem=str(pj),
                env_counts=ctx["env"]["counts"])
    sg = sol.get("goal") or {}
    tpart = parts["transit"]
    info["boxes"] = dict(scanned=dict(center=[float(v) for v in target.center], half=[float(v) for v in target.half_extents], yaw=float(target.yaw)),
                         transit=ctx["problem"]["target_transit"], escape_box=ctx["problem"]["target_escape"], tracked=bool(ctx["problem"]["tracked"]), backoff_m=sg.get("backoff_m"),
                         backoff_max_m=ctx["problem"]["backoff"]["max_m"], escape=tpart.get("escape"),
                         note="transit and approach / back-off legs are validated against the transit box (sized: scanned + unseen depth + pad; the tracked model box when tracked); fingers are not checked against the "
                              "target in the approach (grasp envelope); the start-escape leg uses the start-scaled box, the rest of the transit the full one")
    from world_model.v2.backends import hpp_pick_scene as HPS
    reach = HPS.arm_reach_m(model, data, arm)
    half = HPS.BASE_BOX_HALF_M + reach
    b0 = np.asarray(ctx["q_start"], float)[:2]
    left = [r for r in ctx["env"]["dropped_xy"] if not (r[2] < b0[0] - half or r[0] > b0[0] + half or r[3] < b0[1] - half or r[1] > b0[1] + half)]
    info["crop_check"] = dict(arm_reach_m=round(reach, 3), base_box_half_m=HPS.BASE_BOX_HALF_M, n_dropped=len(ctx["env"]["dropped_xy"]), n_left_out_within_reach=len(left), left_out=left[:5])
    el = tpart.get("executed_lines") or {}
    info["transit_guarantee"] = dict(type="sampled", validation_step=el.get("validation_step"), output_step=el.get("output_step"), sub_samples=el.get("n_substeps"),
                                     margin_m=dict(clearance_min=float(cfg.clearance_min_m), cross_track=ctx["problem"].get("cross_margins_m"), per_leg=ctx["problem"].get("margins_m"),
                                                   tag="MEASURED cross-track card (core.results.HPP_CROSS_TRACK_CARD, max over n transits, sim only)"),
                                     anchored=sol.get("anchored"), base_locked=tpart.get("base_locked"), goal_set=tpart.get("goal_set"), shortcut=tpart.get("shortcut"),
                                     motion_per_step_m_bound=None if el.get("validation_step") is None else round(_motion_bound_m(model, data, arm, float(el["validation_step"]), float(ctx["problem"]["chassis_corner_r_m"]), reach), 4),
                                     note="the straight lines the skill executes between the output waypoints are validated at sub-samples (max-norm of the change <= validation_step); the hand moves at most validation_step x reach "
                                          "(MODEL: arm_reach_m) between two samples; margin: cfg.clearance_min_m on the swept shapes; not a proof")
    if not ok:
        return PickRefusal("hpp_clearance", f"grasp-step check failed on the configuration HPP chose: {chk['stage']} {chk['min_clearance_m'] * 1e3:.1f} mm < {cfg.clearance_min_m * 1e3:.0f} mm "
                           f"({chk['pair'][0]}|{chk['pair'][1]})" if chk["pair"] else f"grasp-step check failed: {chk['stage']}", info)
    tv, tpair, ti = transit_spot_checks(model, data, ex, target, cfg, arm, Qt, box=(tuple(ctx['problem']['target_transit']['center']), tuple(ctx['problem']['target_transit']['half']), float(ctx['problem']['target_transit']['yaw'])))
    info["transit_spot_check"] = dict(min_clearance_m=tv, pair=tpair, index=ti, n=N_TRANSIT_SPOTS, guarantee="sampled")
    if tv < cfg.clearance_min_m:
        return PickRefusal("hpp_clearance", f"transit waypoint {ti}: arm clearance {tv * 1e3:.1f} mm < {cfg.clearance_min_m * 1e3:.0f} mm ({tpair[0]}|{tpair[1]}) after HPP", info)
    yaw = np.unwrap(np.arctan2(Qt[:, 3], Qt[:, 2]))
    base = np.stack([Qt[:, 0], Qt[:, 1], yaw], 1)
    lift = Qt[:, ex["q_map"]["lift"]]
    info["base_moved_m"] = float(np.hypot(base[-1, 0] - base[0, 0], base[-1, 1] - base[0, 1]))
    info["base_path_m"] = float(np.sum(np.hypot(np.diff(base[:, 0]), np.diff(base[:, 1]))))
    info["lift_change_m"] = float(lift[-1] - lift[0])
    return dict(wb=WholeBody(base=base, lift=lift, info=info), transit={arm: [q for q in _qarm(ex, arm, Qt)]}, approach={arm: [q for q in _qarm(ex, arm, Qa)]},
                lift={arm: [q for q in _qarm(ex, arm, Ql)]}, q_grasp={arm: _qarm(ex, arm, Qa)[-1].copy()})


def plan_proposal(model, data, base_pose, prop, mass_kg, arms=("left", "right"), cfg: PickCfg = PickCfg(), path_check=None):
    """see the module docstring.  `data` is read only.  `path_check(base_xy_yaw array) -> None | dict` (optional): the executing shield's validation of the planned base path (backends/hpp_shield_check);
    a dict refuses the plan by name (hpp_shield) instead of letting the shield stop it mid-way."""
    target = target_from_proposal(prop, base_pose, mass_kg)
    plan = plan_pick(model, data, target, arms, cfg)
    if isinstance(plan, PickRefusal):
        return plan
    if len(plan.arms) != 1:
        return PickRefusal("hpp_two_arm_not_covered", "the whole-body HPP pick planner is one-arm: the two-arm squeeze has no HPP plan (HPP only, no fallback planner)", dict(stage="hpp", arms=plan.arms, grasp=plan.grasp.get("label")))
    res = _hpp_whole_body(model, data, plan, target, cfg, tracked=bool(prop.get("_tracked")))
    if isinstance(res, PickRefusal):
        return res
    arm = plan.arms[0]
    wb = res["wb"]
    if path_check is not None:
        bad = path_check(wb.base)
        wb.info["shield_check"] = dict(ok=bad is None, guarantee="sampled", detail=bad)
        if bad is not None:
            why = ("the base starts inside the shield's wall buffer (margin %.0f mm): the shield would force a retreat of %.0f mm/s that the skill does not command" % (bad["h"] * 1e3, 1e3 * (bad.get("forced_retreat_ms") or 0.0))
                   if bad.get("kind") == "start_inside" else
                   "the planned base path would be stopped by the shield: chassis wall margin %.0f mm (start %.0f mm, buffer %.0f mm) at sample %d/%d, pose (%.2f, %.2f, %.2f)"
                   % (bad["h"] * 1e3, bad["h_start"] * 1e3, bad["d_wall"] * 1e3, bad["index"], bad["n"], bad["pose"][0], bad["pose"][1], bad["pose"][2]))
            return PickRefusal("hpp_shield", why, dict(stage="shield", **wb.info))
    return NeroWaypoints(mode="single", arms=plan.arms, plan=plan, transit=res["transit"], approach=res["approach"], q_grasp=res["q_grasp"], lift=res["lift"], width=float(plan.grasp["jaw_width_m"]),
                         squeeze=False, wb=wb,
                         ik=dict(label=plan.grasp.get("label"), clearance_min_m=plan.clearance_min_m, clearance_pair=plan.clearance_pair, joint_margin_min_rad=plan.joint_margin_min_rad,
                                 n_candidates=plan.n_candidates, n_ik=plan.n_ik, hpp=wb.info),
                         note=f"{plan.grasp.get('label')} arm {arm} (HPP whole body: base moved {wb.info['base_moved_m'] * 100:.0f} cm, lift {wb.info['lift_change_m'] * 100:+.0f} cm)")


def plan_proposal_arm_only_rrt(model, data, base_pose, prop, mass_kg, arms=("left", "right"), cfg: PickCfg = PickCfg()):
    """the pre-HPP planning step (plan_pick + the joint-space transit leg, RRT-Connect); unused since USER 2026-12-09 "HPP only", kept for the old-planner inventory."""
    target = target_from_proposal(prop, base_pose, mass_kg)
    plan = plan_pick(model, data, target, arms, cfg)
    if isinstance(plan, PickRefusal):
        return plan
    transit, why, same_rec = _transit_leg(model, data, plan, target, cfg)
    if transit is None:
        return PickRefusal("COLLISION", why, dict(stage="transit", arms=plan.arms, grasp=plan.grasp.get("label"), same_arm=same_rec))
    arms_ = plan.arms
    sq = bool(plan.grasp.get("squeeze"))
    ap = {s: _leg(plan, "approach", s) for s in arms_}
    li = {s: _leg(plan, "lift", s) for s in arms_}
    qg = {s: np.asarray(plan.q[s]["grasp"], float) for s in arms_}
    return NeroWaypoints(mode="bimanual" if sq else "single", arms=arms_, plan=plan, transit=transit, approach=ap, q_grasp=qg, lift=li, width=float(plan.grasp["jaw_width_m"]), squeeze=sq,
                         ik=dict(label=plan.grasp.get("label"), clearance_min_m=plan.clearance_min_m, clearance_pair=plan.clearance_pair, joint_margin_min_rad=plan.joint_margin_min_rad,
                                 n_candidates=plan.n_candidates, n_ik=plan.n_ik, same_arm=plan.same_arm, transit_same_arm=same_rec),
                         note=f"{plan.grasp.get('label')} arm(s) {'+'.join(arms_)}")
