"""backends/hpp_pick_problem.py -- the problem.json of the one-arm whole-body pick (planners/hpp/pick_server.py).  SIMULATION ONLY.  Main env (mujoco, numpy; no pinocchio / HPP import).  H2.

Inputs: the teleop model `m` + a snapshot `d`, the GraspPlan of planners/pick_grasp.plan_pick (the grasp-candidate step: WHERE to grasp, in the world frame), the PickTarget, the PickCfg.
  robot      backends/hpp_pick_export.export (the teleop model, one source): the active arm's claw fully open, the idle arm and its claw at the snapshot state; q = (x, y, cos, sin, lift, 14 arm).
  env        backends/hpp_pick_scene.export_env: every collidable non-robot, non-target geom of the snapshot inside the crop box, swept by margin_m = PickCfg.clearance_min_m (the planner's rule).
  target     the estimated box (PickTarget: centre, half extents, yaw) as an analytic box link (not the model's own geoms), like plan_pick / PickClearance.
  goals      the claw (SRDF gripper = site <side>_arm_ee_grasp) world poses at the candidate's pre-grasp, grasp and lift: the FORWARD KINEMATICS of the plan's own joint solutions
             (plan.q[arm]["pregrasp" | "grasp" | "lift"]) on the snapshot base and lift, so no frame convention is assumed; seed_q = the snapshot configuration with the active arm at the plan's
             pre-grasp solution (a valid whole-body goal at the current base).
Numbers (each is tagged; all go into problem.json "assumptions"):
  margin_m           PickCfg.clearance_min_m (the planner's own clearance rule, robots/nero_arm/clearance.CLEARANCE_MIN, ASSUMED 5 mm there)
  base_box           start xy +- hpp_pick_scene.BASE_BOX_HALF_M (ASSUMED)
  validation_step    0.005, the runbook's DiscretizedCollisionAndJointBound step (docs/runbooks/hpp_env.md), used for the FINAL path
  plan_step          ASSUMED 0.02, the planner's own edge-check step (coarser: 4x fewer collision checks while searching; the final path is re-validated at validation_step)
  output_step        ASSUMED 0.02 (path parameter between two transit waypoints of the solution)
  leg_step_m         ASSUMED 0.01 m between two samples of the approach / lift legs (the planner's leg_step_rad is 0.05 rad; the Cartesian step is a separate number)
  goal_search        ASSUMED: n_goal_guesses 3, perturbation sigmas 0.15 m / 0.20 rad (base), 0.05 m (lift), 0.3 rad (arm), IK cost weights (larger = moves less) 8 / 4 / 2
  budget_s.transit   ASSUMED 60 s (the BiRRT time budget)
"""
from __future__ import annotations

import json
import math
import pathlib

import mujoco
import numpy as np

from world_model.v2.backends import hpp_export as HE
from world_model.v2.backends import hpp_pick_export as PE
from world_model.v2.backends import hpp_pick_scene as PS
from world_model.v2.backends import pick_clearance as PCL

VALIDATION_STEP = 0.005                  # runbook (the final path's step)
BASE_LOCK = dict(xy_m=0.02, cs=0.03, budget_s=60.0)   # ASSUMED: the transit is tried first with the base inside +-xy_m of its start and (cos, sin) inside +-cs (yaw about +-0.03 rad), within budget_s; only then with the whole base box
UNSEEN_PAD_M_SIZED = 0.040               # MEASURED tests/sim/test_hpp_pick_unseen_depth (2026-12-10): max over n = 18 scanned cases (every pickable prop of h5 and office, both scan lifts) with the 0.08 depth: 29.0 mm in xy, 37.9 mm in z per face, rounded up; 18/18 contained at 0.040
UNSEEN_PAD_M = UNSEEN_PAD_M_SIZED         # MEASURED (see above): USED pad on every face of the transit box (the transit ends at a backed-off goal outside it, see BACKOFF_MAX_M)
ESCAPE_MAX_M = 0.15                      # ASSUMED (raised to the user): longest straight retreat of the hand from a start that is inside the sized box [m]
USE_CROSS_CARD = True              # the cross-track card harness (runs/house/pick/hpp_smoke --no-cross-margin) switches it off to measure the card on paths planned at CLEARANCE_MIN only


def chassis_corner_r_m():
    """MODEL: the farthest corner of the shield's wall footprint (CHASSIS) from the base centre [m] (0.586): a yaw step moves it r_c m per rad."""
    from world_model.v2.backends.house.teleop import geom as GM
    pts = GM.boundary_pts(GM.fixed_fp(), step=0.05)
    return float(np.max(np.hypot(pts[:, 0], pts[:, 1])))


class MissingCard(RuntimeError):
    """the cross-track card is absent or unreadable: a pick is refused by name (missing_card), never planned at the bare CLEARANCE_MIN."""


def cross_margins_m():
    """MEASURED cross-track of the executed motion per phase (core.results.HPP_CROSS_TRACK_CARD: channels cart_<phase>.max = the max over n sim transits of the Cartesian deviation of robot hull points from the planned path,
    rounded UP to 1 mm) -> dict(transit, approach, lift).  The extra clearance each leg is validated with (env and target pairs) on top of CLEARANCE_MIN.  USE_CROSS_CARD False (the card harness) -> zeros."""
    if not USE_CROSS_CARD:
        return dict(transit=0.0, approach=0.0, lift=0.0)
    from world_model.v2.core import results as R
    try:
        with open(R.HPP_CROSS_TRACK_CARD) as f:
            ch = json.load(f)["channels"]
        return {k: math.ceil(1e3 * float(ch[f"cart_{k}_m"]["max"])) / 1e3 for k in ("transit", "approach", "lift")}
    except (OSError, KeyError, ValueError) as e:
        raise MissingCard(f"cross-track card unreadable ({R.HPP_CROSS_TRACK_CARD}): {type(e).__name__}: {e}") from e


BACKOFF_MAX_M = 0.25                     # ASSUMED (raised to the user): longest retreat of the transit goal from the pre-grasp along the approach axis [m]; none found within it = refusal no_goal
UNSEEN_DEPTH_M = 0.08                    # ASSUMED (raised to the user): depth of the object behind the scanned face that the transit treats as occupied (sim mug: 4.5 cm unseen; a bottle / mug is under 8 cm)
PLAN_STEP = 0.02                         # ASSUMED: the planner's own edge-check step (the final path is re-validated at VALIDATION_STEP)
OUTPUT_STEP = 0.02                       # ASSUMED
LEG_STEP_M = 0.01                        # ASSUMED
TRANSIT_BUDGET_S = 60.0                  # ASSUMED
GOAL_SEARCH = dict(n_goal_guesses=3, base_xy_sigma_m=0.15, base_yaw_sigma_rad=0.20, lift_sigma_m=0.05, arm_sigma_rad=0.3, w_base_m=8.0, w_base_rad=4.0, w_lift=2.0)   # ASSUMED
ASSUMPTIONS = dict(
    shortcut_loops=dict(value=2, tag="USER 2026-12-10 (\"2 rounds is okay\")"), cross_track_margin=dict(value="cross_margins_m()", tag="MEASURED", src="core.results.HPP_CROSS_TRACK_CARD (max over n transits of cross_m, rounded up to 1 mm)"),
    arm_reach=dict(tag="MODEL", src="backends/hpp_pick_scene.arm_reach_m: link-length sum (upper bound), crop radius"),
    output_step=dict(value=OUTPUT_STEP, tag="ASSUMED"), leg_step_m=dict(value=LEG_STEP_M, tag="ASSUMED"), transit_budget_s=dict(value=TRANSIT_BUDGET_S, tag="ASSUMED"),
    goal_search=dict(value=GOAL_SEARCH, tag="ASSUMED"), validation_step=dict(value=VALIDATION_STEP, tag="runbook docs/runbooks/hpp_env.md"), plan_step=dict(value=PLAN_STEP, tag="ASSUMED"), base_lock=dict(value=BASE_LOCK, tag="ASSUMED"), unseen_depth_m=dict(value=UNSEEN_DEPTH_M, tag="ASSUMED"), unseen_pad_m=dict(value=UNSEEN_PAD_M, tag="MEASURED", src="max over n = 18 in tests/sim/test_hpp_pick_unseen_depth"), backoff_max_m=dict(value=BACKOFF_MAX_M, tag="ASSUMED"), escape_max_m=dict(value=ESCAPE_MAX_M, tag="ASSUMED"),
    base_box_half_m=dict(value=PS.BASE_BOX_HALF_M, tag="ASSUMED"), crop_pad_m=dict(value=PS.CROP_PAD_M, tag="ASSUMED"))

_EXPORT_CACHE: dict = {}


def transit_target(center, half, yaw, base_xy, depth=None, pad=None):
    """the TRANSIT obstacle for the target: the estimated box grown by UNSEEN_PAD_M on every face and by UNSEEN_DEPTH_M more away from the camera (the scan sees one face of the object: the box is a sliver of the visible side and the
    depth behind it is unknown; the sim mug measured 4.5 cm deeper than its estimate).  The growth is the bounding box, in the target's own frame, of the box and the box shifted by `depth`
    along the horizontal ray base -> centre.  The pre-grasp / grasp / legs keep the estimated box (the jaws close on it).  -> (centre, half, yaw)."""
    depth = UNSEEN_DEPTH_M if depth is None else float(depth)
    pad = UNSEEN_PAD_M if pad is None else float(pad)
    c = np.asarray(center, float)
    u = c[:2] - np.asarray(base_xy, float)[:2]
    n = float(np.linalg.norm(u))
    h = np.asarray(half, float).copy() + pad                 # every face: the scan under-measures the width and the height too (tests/sim/test_hpp_pick_unseen_depth)
    c2 = c.copy()
    if n >= 1e-9 and depth > 0.0:
        u = u / n
        cy, sy = math.cos(yaw), math.sin(yaw)
        ul = np.array([cy * u[0] + sy * u[1], -sy * u[0] + cy * u[1]])
        h[:2] += 0.5 * depth * np.abs(ul)
        c2[:2] += 0.5 * depth * u
    return tuple(float(v) for v in c2), tuple(float(v) for v in h), float(yaw)


TRANSIT_SCALES = (1.0, 0.75, 0.5, 0.25, 0.0)        # ASSUMED: the transit box growth is shrunk in these steps until the START configuration is valid against it


def transit_scale(m, d, ex, q_start, target, cfg, base_xy, depth_full=None, pad_full=None):
    """-> (scale, start clearance to the box [m] (capped at cfg.dmax_m when the box is not the binding row)).  The sized transit box (depth + pad) must not contain the start configuration (HPP refuses an invalid start; the teleop READY pose holds the hands close to the
    object): the largest scale in TRANSIT_SCALES whose box the START keeps `cfg.clearance_min_m` from (PickClearance, analytic) is used; recorded in the plan (boxes.transit.scale)."""
    q_arm = {a: np.asarray(q_start, float)[[ex["q_map"][f"{a}_arm_joint{i}"] for i in range(1, 8)]] for a in ("left", "right")}
    best = (0.0, None)
    depth_full = UNSEEN_DEPTH_M if depth_full is None else depth_full
    pad_full = UNSEEN_PAD_M if pad_full is None else pad_full
    for lam in TRANSIT_SCALES:
        tc, th, ty = transit_target(target.center, target.half_extents, target.yaw, base_xy, depth=lam * depth_full, pad=lam * pad_full)
        pc = PCL.PickClearance(m, d, ("left", "right"), target.name, (tc, th, ty), cfg.target_match_tol_m, cfg.dmax_m, cfg.support_tol_m)
        v, _ = pc.measure(q_arm, target="all", depth=False)
        v0, _ = pc.measure(q_arm, target="none", depth=False)                  # the start's clearance to everything but the target: when the target is not the binding row the box is fine
        box_clear = float(v) if v < v0 - 1e-9 else float(cfg.dmax_m)          # the clearance to the BOX: v when the box is the binding row, else at least the cap
        best = (lam, box_clear)
        if v >= cfg.clearance_min_m + 0.0005 or v >= v0 - 1e-9:
            return best
    return best


def _box_urdf(out, half, name="target"):
    link = (f'<link name="tgt"><inertial><mass value="1"/><inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>'
            f'<visual><geometry><box size="{HE._f(2 * np.asarray(half, float))}"/></geometry></visual>'
            f'<collision><geometry><box size="{HE._f(2 * np.asarray(half, float))}"/></geometry></collision></link>')
    (out / f"{name}.urdf").write_text(f'<?xml version="1.0"?>\n<robot name="target">\n{link}\n</robot>\n')
    (out / f"{name}.srdf").write_text('<?xml version="1.0"?>\n<robot name="target">\n</robot>\n')


def site_pose_with_arm(m, d, ex, arm, q_arm, q_full=None):
    """world 4x4 of the claw site <arm>_arm_ee_grasp with the active arm at q_arm, everything else as in `d` (or the HPP q `q_full`)."""
    s = mujoco.MjData(m)
    s.qpos[:] = d.qpos
    if m.nmocap:
        s.mocap_pos[:] = d.mocap_pos
        s.mocap_quat[:] = d.mocap_quat
    if q_full is not None:
        ex["q_to_state"](q_full, s)
    for i, n in enumerate(f"{arm}_arm_joint{k}" for k in range(1, 8)):
        s.qpos[int(m.joint(n).qposadr[0])] = float(q_arm[i])
    for jn in ("gripper_nut", "gripper_joint1", "gripper_joint2"):
        s.qpos[int(m.joint(f"{arm}_arm_{jn}").qposadr[0])] = 0.0
    mujoco.mj_forward(m, s)
    site = m.site(f"{arm}_arm_ee_grasp")
    return HE._T(s.site_xpos[site.id], s.site_xmat[site.id].reshape(3, 3))


def robot_export(out_dir, m, d, arm):
    """the robot export of this model for `arm` active; one per (model, arm, idle jaw state) per process."""
    idle = "right" if arm == "left" else "left"
    jaw = tuple(round(float(d.qpos[int(m.joint(f"{idle}_arm_{jn}").qposadr[0])]), 6) for jn in ("gripper_nut", "gripper_joint1", "gripper_joint2"))
    key = (id(m), arm, jaw)
    if key not in _EXPORT_CACHE:
        _EXPORT_CACHE[key] = PE.export(pathlib.Path(out_dir) / "robot", m, d, open_sides=(arm,))
    return _EXPORT_CACHE[key]


def build_problem(out_dir, m, d, plan, target, cfg, arm=None, seed=0, tracked=False):
    """-> (path of problem.json, ctx dict(ex, pc, env, T_pre, T_grasp, T_lift, q_start)).  `plan` = pick_grasp.GraspPlan with ONE arm (single-arm pick); a squeeze plan raises ValueError."""
    if len(plan.arms) != 1:
        raise ValueError(f"hpp_pick_problem: a one-arm pick plan is required, got arms {plan.arms}")
    arm = arm or plan.arms[0]
    out = pathlib.Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    ex = robot_export(out, m, d, arm)
    pc = PCL.PickClearance(m, d, ("left", "right"), target.name, (tuple(target.center), tuple(target.half_extents), float(target.yaw)), cfg.target_match_tol_m, cfg.dmax_m, cfg.support_tol_m)
    q_start = ex["state_to_q"](d)
    base_xy = q_start[:2]
    reach = max(PS.arm_reach_m(m, d, a) for a in ("left", "right"))                 # MODEL (link-length sum from the MJCF, an upper bound): the crop holds everything the arms can touch from the base box
    crop = PS.crop_rect(base_xy, target.center[:2], reach=reach)
    env = PS.export_env(out / "env", pc, crop, cfg.clearance_min_m)
    _box_urdf(out, target.half_extents)
    dep, pad = (0.0, 0.0) if tracked else (UNSEEN_DEPTH_M, UNSEEN_PAD_M)                 # tracked: the target IS the tracked model box (already grown by the tracker error): no unseen growth
    tc, th, ty = transit_target(target.center, target.half_extents, target.yaw, base_xy, depth=dep, pad=pad)           # the SIZED box: every transit and approach / back-off configuration is validated against it
    _box_urdf(out, th, "target_transit")
    lam, lam_clear = transit_scale(m, d, ex, q_start, target, cfg, base_xy, depth_full=dep, pad_full=pad)               # only the start-escape leg uses a scaled box
    ec, eh, ey = transit_target(target.center, target.half_extents, target.yaw, base_xy, depth=lam * dep, pad=lam * pad)
    _box_urdf(out, eh, "target_escape")
    qa = plan.q[arm]
    T = {k: site_pose_with_arm(m, d, ex, arm, qa[k]) for k in ("pregrasp", "grasp", "lift")}
    for k, key in (("pregrasp", "ee_pregrasp"), ("grasp", "ee_pose"), ("lift", "ee_lift")):          # informational: the plan's own TCP poses vs the FK of its joint solutions
        T[k + "_plan_err_m"] = float(np.abs(T[k][:3, 3] - np.asarray(plan.grasp[key][arm], float)[:3, 3]).max())
    seed_q = q_start.copy()
    for i in range(7):
        seed_q[ex["q_map"][f"{arm}_arm_joint{i + 1}"]] = float(qa["pregrasp"][i])
    bb = PS.BASE_BOX_HALF_M
    P = dict(
        out_dir=str(out), seed=int(seed), active=arm, joints=ex["joints"], q_map={k: int(v) for k, v in ex["q_map"].items() if k not in ("root", "nq")},
        limits={k: [float(a) for a in v] for k, v in ex["limits"].items()}, q_start=[float(v) for v in q_start], base_box=[float(base_xy[0] - bb), float(base_xy[0] + bb), float(base_xy[1] - bb), float(base_xy[1] + bb)],
        files=dict(robot_urdf=ex["urdf"], robot_srdf=ex["srdf"], env_urdf=env["urdf"], env_srdf=env["srdf"], target_urdf=str(out / "target.urdf"), target_srdf=str(out / "target.srdf"),
                   target_transit_urdf=str(out / "target_transit.urdf"), target_transit_srdf=str(out / "target_transit.srdf"),
                   target_escape_urdf=str(out / "target_escape.urdf"), target_escape_srdf=str(out / "target_escape.srdf")),
        swept={f"env/{k}_0": float(v) for k, v in env["swept"].items()}, supports=[f"env/{k}_0" for k in env["supports"]], margin_m=float(cfg.clearance_min_m), margins_m={k: float(cfg.clearance_min_m) + v for k, v in cross_margins_m().items()}, cross_margins_m=cross_margins_m(), joint_margin_rad=float(cfg.joint_margin_min_rad),
        target_transit=dict(center=list(tc), half=list(th), yaw=float(ty), unseen_depth_m=dep, unseen_pad_m=pad, scale=1.0, tracked=bool(tracked)),
        target_escape=dict(center=list(ec), half=list(eh), yaw=float(ey), scale=lam, start_clearance_m=lam_clear),     # the start-escape leg only; start_clearance_m = the START's clearance to this box (capped at dmax when the box is not the binding row)
        tracked=bool(tracked), escape=dict(max_m=ESCAPE_MAX_M),
        target=dict(center=[float(v) for v in target.center], half=[float(v) for v in target.half_extents], yaw=float(target.yaw), name=target.name),
        goal=dict(pregrasp=T["pregrasp"].tolist(), grasp=T["grasp"].tolist(), lift=T["lift"].tolist(), seed_q=[float(v) for v in seed_q], standoff_m=float(np.linalg.norm(T["pregrasp"][:3, 3] - T["grasp"][:3, 3])),
                  lift_m=float(cfg.lift_m), plan_pose_err_m={k: T[k + "_plan_err_m"] for k in ("pregrasp", "grasp", "lift")}),
        backoff=dict(max_m=BACKOFF_MAX_M), validation_step=VALIDATION_STEP, plan_step=PLAN_STEP, base_lock=BASE_LOCK, output_step=OUTPUT_STEP, leg_step_m=LEG_STEP_M, goal_search=GOAL_SEARCH, budget_s=dict(transit=TRANSIT_BUDGET_S),
        env_counts=env["counts"], crop=env["crop"], chassis_corner_r_m=chassis_corner_r_m(), assumptions=ASSUMPTIONS)
    p = out / "problem.json"
    p.write_text(json.dumps(P, indent=1, sort_keys=True))
    return str(p), dict(ex=ex, pc=pc, env=env, T=T, q_start=q_start, arm=arm, problem=P)
