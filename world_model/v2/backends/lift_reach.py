"""backends/lift_reach.py -- is the lift of the held object reachable by the arms' pose IK?  SIMULATION ONLY.   (2026-12-15, shelf review item 26)

HPP runs (runs/carry/hpp_carry.lift_reach_row) judge the lift that RUNS, HPP's P1 path, with check_path (below); the IK-lift functions are the card's lift.
The card's loaded lift is a TCP move [0, 0, zc] of both claws from the hold pose (the move phase of executor.run_phases -> CarryEpisode._add_path: continuation IK,
60 waypoints, from the last commanded q).  When a waypoint leaves the joint limits the IK reference is parked at the limit, the pose is not what the plan says
(carry.py: path_unreachable, NOT in U) and the claw load can jump (world 9 of box_shelf: margin 0.000 rad, 39 N > F_cap 25 N).

  ik_path(m, side, q0, delta, qpos=None)   the continuation IK of CarryEpisode._add_path as a pure function of the model and q0 (no episode state):
                                           -> dict(err_max [m; rad norm], margin_min [rad], joint 1..7 of the smallest margin, unreachable bool)
  lift_height(world, task)                 the lift zc [m]: max(goal support top, start top) + clear_m - start top + TaskDef.lift_extra_m (MODEL; the planner's zc plus the
                                           task's own extra lift).  clear_m = planners/waypoint_plan.CLEAR_M[kind of the task's object], given by the caller (backends import no planner).
                                           The card (runs/end_error_card.py) uses it for the card's IK lift.
  check(task, world, q_arms, zc)           the IK-lift check of the CARD's lift (tests/sim/test_lift_reach.py): both arms' lift path from the arm configuration q_arms ({side: (7,)}); -> LiftReach (ok, why, side, joint, margin_min, ik_err_max)
                                           ok iff no arm's IK miss exceeds carry.PATH_IK_TOL (the same criterion path_unreachable counts).

  JOINT_MARGIN_MIN                         ASSUMED 0.01 rad (user 2026-12-15 plan, review follow-up): the smallest distance to a joint limit [rad] a planned lift sample may have
  check_path(q_samples)                    the admission row of HPP runs: EVERY sample of HPP's P1 part (the lift that runs, planners/hpp_plan), both arms, against config.URDF_LIMITS (the
                                           one limit source HPP's URDF and the MJCF use); refuses when any joint's margin < JOINT_MARGIN_MIN.  The IK-lift functions above are kept for the card.

Guarantee type: SAMPLED (60 waypoints per arm of the planned lift path), MODEL (carry._add_path's IK; the test tests/sim/test_lift_reach.py compares the numbers with the episode's own).
Bounds: PATH_IK_TOL = carry.PATH_IK_TOL (ASSUMED 11-03).  Not covered: the dynamics of the lift, the arm configuration the probe or the drive really starts from (q_arms is the PLANNED one).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

JOINT_MARGIN_MIN = 0.01         # ASSUMED [rad]: smallest margin to a joint limit of any sample of the planned lift (the HPP P1 part); chosen with the plan of 2026-12-15, to be raised to the user as a new ASSUMED bound
N_WP = 60                       # waypoints of the lift path (= CarryEpisode._add_path)
SIDES = ("left", "right")


@dataclass(frozen=True)
class LiftReach:
    ok: bool
    why: str
    side: str | None = None
    joint: int | None = None
    margin_min: float | None = None          # smallest joint-limit distance [rad] over the path of the worst arm
    ik_err_max: float | None = None          # largest pose-IK miss [m; rad norm] over the waypoints of the worst arm
    zc: float | None = None
    index: int | None = None                 # sample index of the worst margin (check_path)
    guarantee: str = "sampled"               # N_WP waypoints per arm of the planned lift path (check) / every sample of the HPP P1 part (check_path)


def ik_path(m, side, q0, delta, qpos=None, n=N_WP):
    """the continuation IK of CarryEpisode._add_path (same calls, same parameters): TCP target p0 + delta * smoothstep(i / n), orientation held, from q0.
    qpos: the model's qpos the IK's own MjData is set to (the swerve base pose; _add_path does it for base == "swerve"); None = the XML pose."""
    from world_model.v2.backends.democ import kin as K
    pik = K.PoseIK(m, side)
    if qpos is not None:
        pik.ik.d.qpos[:] = qpos
    q = np.asarray(q0, float).copy()
    p0, R0 = pik.ik.pose(q)
    delta = np.asarray(delta, float)
    wp0 = q.copy()
    mg, j = pik.margin(q)
    e_max = 0.0
    for i in range(1, n + 1):
        a = i / n
        q, err = pik.solve(p0 + delta * a * a * (3 - 2 * a), R0, q, q_post=wp0, k_post=0.1, iters=60, tol=1e-9)
        e_max = max(e_max, float(err))
        m_i, j_i = pik.margin(q)
        if m_i < mg:
            mg, j = m_i, j_i
    return dict(err_max=e_max, margin_min=float(mg), joint=int(j), q_end=q)


def lift_height(world, task, clear_m):
    """lift height zc [m] of the carry plan for a point world (MODEL): max(goal support top, start top) + clear_m - start top (truth backend base_sweep.supports), plus the task's own
    TaskDef.lift_extra_m (0 when None).  clear_m = planners/waypoint_plan.CLEAR_M[the task's object kind] (ASSUMED there), passed by the caller.  Not the planner's output: the planner plans the
    whole route, the lift does not depend on it."""
    from world_model.v2.backends import base_sweep as BSW
    from world_model.v2.core import tasks as TK
    td = TK.task(task)
    sup = BSW.supports(world)
    gs = float(sup[td.goal_support]["top"])
    t0 = float(sup[td.start_support]["top"])
    return max(gs, t0) + float(clear_m) - t0 + float(td.lift_extra_m or 0.0)


def check(task, world, q_arms, zc) -> LiftReach:
    """the lift-reachability admission row.  q_arms = {side: (7,)} the arm configuration the lift starts from (the planned grasp: HPP G2 end = P1 start).  Refuses (ok False) when the pose IK of
    either arm misses the lift path by more than carry.PATH_IK_TOL (the criterion of carry's path_unreachable); the text names the arm, the joint and the smallest joint-limit margin."""
    from world_model.v2.backends import base_sweep as BSW
    from world_model.v2.backends.carry import carry as CR
    zc = float(zc)
    ep = BSW._episode(world)                                  # the model of the world's scene (a geometry carrier; the arms' kinematics are the same in every episode)
    qpos = ep.d.qpos                                          # the IK in the scene's own base pose, as _add_path does for the swerve base (tests/sim/test_lift_reach.py: 1e-9 vs the episode; the XML pose differs by 2e-6 m of IK miss at a limit)
    per = {s: ik_path(ep.m, s, q_arms[s], [0.0, 0.0, zc], qpos=qpos) for s in SIDES}
    bad = sorted((s for s in SIDES if per[s]["err_max"] > CR.PATH_IK_TOL), key=lambda s: -per[s]["err_max"])
    w = bad[0] if bad else min(SIDES, key=lambda s: per[s]["margin_min"])
    r = per[w]
    base = dict(side=w, joint=r["joint"], margin_min=r["margin_min"], ik_err_max=max(per[s]["err_max"] for s in SIDES), zc=zc)
    if bad:
        return LiftReach(False, f"lift_unreachable: the {w} arm's lift path (zc {zc:.3f} m, {N_WP} IK waypoints from the planned grasp) misses its pose by {per[w]['err_max']:.4f} m > {CR.PATH_IK_TOL:g}; "
                                f"smallest margin {r['margin_min']:.4f} rad at joint {r['joint']} (MODEL: carry._add_path, sampled)", **base)
    return LiftReach(True, f"lift reachable: smallest joint-limit margin {r['margin_min']:.4f} rad ({w} arm, joint {r['joint']}), IK miss {base['ik_err_max']:.2e} m, zc {zc:.3f} m (sampled, {N_WP} waypoints)", **base)


def check_path(q_samples, margin_min=None) -> LiftReach:
    """the lift-reachability row of an HPP run: q_samples = {side: (n, 7)} the arm joints at EVERY sample of HPP's P1 part (the planned lift).  Margin of a sample = min over joints of the
    distance to the nearest limit of config.URDF_LIMITS [rad] (MODEL: the limits of the HPP URDF = the MJCF ranges; hpp_export asserts it).  Refuses (ok False) when the smallest margin over all
    samples, joints and both arms is below `margin_min` (default JOINT_MARGIN_MIN, ASSUMED); the text names arm, joint, sample index and margin.  Sampled at the HPP samples; the timed spline between
    them and the tracking error are NOT covered (hpp_static.planned_path_rows' joint_limits row judges the timed reference for overshoot)."""
    from world_model.v2.robots.nero_arm import config as C
    mm = JOINT_MARGIN_MIN if margin_min is None else float(margin_min)
    lo, hi = C.URDF_LIMITS[:, 0], C.URDF_LIMITS[:, 1]
    worst = None
    for s in SIDES:
        q = np.asarray(q_samples[s], float)
        if q.ndim != 2 or q.shape[1] != 7 or len(q) == 0 or not np.isfinite(q).all():
            raise ValueError(f"lift_reach.check_path: {s} arm samples have shape {q.shape} (need (n, 7), finite)")
        mar = np.minimum(q - lo, hi - q)
        k, j = np.unravel_index(int(np.argmin(mar)), mar.shape)
        if worst is None or mar[k, j] < worst[0]:
            worst = (float(mar[k, j]), s, int(j) + 1, int(k), len(q))
    m, s, j, k, n = worst
    ok = m >= mm
    why = (f"lift reachable: smallest joint-limit margin {m:.4f} rad ({s} arm, joint {j}, sample {k} of {n}) >= {mm:g} rad (ASSUMED JOINT_MARGIN_MIN), sampled at every sample of the HPP P1 part" if ok else
           f"lift_unreachable: HPP's planned lift (part P1) has the {s} arm's joint {j} {m:.4f} rad from its limit at sample {k} of {n}, below {mm:g} rad (ASSUMED JOINT_MARGIN_MIN); "
           f"sampled at every sample of the P1 part, limits config.URDF_LIMITS")
    return LiftReach(ok, why, side=s, joint=j, margin_min=m, index=k)
