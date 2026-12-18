"""backends/hpp_problem.py -- build the problem.json of the HPP planner (planners/hpp/server.py) for one world.  SIMULATION ONLY (no hardware code).
Main env (mujoco, numpy; no pinocchio / HPP import).  H3 of the HPP plan.

The robot starts HOLDING the crate (the grasp is a rigid weld from t = 0): three parts, all in the single state "both grasped" (closed chain), lift_1
=
lift_2 locked at the start value.
  P1 lift      base LOCKED at its start pose; obstacles grown by m_still = backend.CLEARANCE_MIN.  Start config -> J1.
  P2 carry     base and arms move together; obstacles = the set's GROWN scene (scene_world), grown by m_move = drive_margin_m(backend) = CLEARANCE_MIN + the arm-track travel deviation e_arm, the same terms the tube subtracts (USER 2026-12-15 "Both"; STELA-style:
               "base drive clearance = CLEARANCE_MIN at plan time; drift handled at run time by the base MPC obstacle rows + base_clearance_low stop (arXiv 2504.20009);
               no plan-time drift bound").  The card entry "loaded:<task>/<cmd:g>" is still READ (the command is the caller's, required, no default; a missing entry
               refuses, missing_card) and its path_dev is recorded in the tags (card_margin_m), not added; the route is not known, so card coverage is not judged.  J1 -> J2.
  P3 place     base LOCKED at J2's base pose; margin m_still.  J2 -> G (the crate at the goal pose on the goal support).  J2 and G share one
               base pose drawn in GOAL_BASE_REGION around the route-end pose (USER 2026-11-28).
Truth backend = backends/base_sweep; set backend = backends/geom_world (SET worlds: the obstacles are the grown scene, the crate and the handles come
from the planning POINT world).  Claw fingers / gripper bodies vs the crate are not checked (the weld); every other pair is.

Grasp mode (grasp=True; USER 2026-11-28 "ofc for 2 and 3": HPP plans the grasp): the robot starts with free arms (start_arms, the caller's;
the runs pass robots/nero_arm/travel_pose.TUCKED_Q) and the crate on the counter; parts G0 drive, G1 reach, G2 leg come before P1 (planners/hpp/server.py),
the handles are hpp_scene.tab_handles (no hold solve).  Truth backend only.
The plan's grasp choices (grasp_plan=, 2026-12-15 actor-critic): side / roll_deg pick the claw-to-tab handle assignment and the jaw sign, the pre-grasp route end centres the grasp base guesses
(region_guesses: GRASP_BASE_REGION around it instead of the BASE_GUESS annulus); none given = the problem as above.  The tilt stays solved by HPP.

Base poses at the two ends (base_solve, default "free", USER 2026-11-29 "yes build it, both ends"): the grasp base pose and the J2 / G base pose come
out of a projection that moves the base WITH the arms, started from base_guesses (BASE_GUESS: around the crate, guess 0 = the nominal pose).
base_solve "locked" (USER 2026-11-28): drawn in GRASP_BASE_REGION / GOAL_BASE_REGION around the nominal pose and held while the arms are projected.

Fixed-base tasks (TaskDef.base is None: pot; USER 2026-12-09 "HPP only"): the robot is the same exported swerve robot with the base x, y, yaw LOCKED at the
world's base pose in every part (problem key "fixed_base": true, goal.base_pose = the start pose, no base region, no base guesses, base_solve "locked"; the server anchors
the base).  The scene is hpp_scene.fixed_scene (the task's own supports, no second table); the goal is hpp_scene.fixed_goal_pose (start + goal_dxy on the goal support).  The
carry margin has no base card: m_move = CLEARANCE_MIN + the MEASURED arm-track card's travel-leg deviation (_margins_fixed).  `cmd` is not used (None).

Tags: each number below says its tag (ASSUMED = chosen by us, not approved; USER 2026-11-28 = approved 11-28, ledger row "HPP numbers approved"); each is carried in problem.json "assumptions".
"""
from __future__ import annotations

import json
import pathlib

import mujoco
import numpy as np

from world_model.v2.backends import base_route as BR
from world_model.v2.backends import hpp_export as HE
from world_model.v2.backends import hpp_scene as HS
from world_model.v2.core import base_box as BX
from world_model.v2.core import tasks as TK
from world_model.v2.core.types import PlanRefused

PART_NAMES = ("P1", "P2", "P3")
BUDGET_S = dict(P1=120.0, P2=300.0, P3=120.0, G0=120.0, G1=120.0)   # USER 2026-11-28: planning time cap per part [s] (user cap 300 s per solve)
SHORTCUT_S = 20.0                                   # ASSUMED (USER 2026-11-29): time cap of the random-shortcut pass per part [s]
VALIDATION_STEP_M = 0.005                           # the validation step (runbook: DiscretizedCollisionAndJointBound(device, 0.005))
SAMPLING = dict(                                    # USER 2026-11-28: how the junction configs J1, J2 and the goal G are drawn in the server
    lift_extra_m=(0.005, 0.05),      # the crate of J1 / J2 is raised by (the part margin + a draw from this range) over the start / goal rest height
    arm_noise_rad=0.1,               # std of the Gaussian noise added to the initial arm guess before projection (guess = the start hold arms)
    tries=300,                       # random draws per junction before the part refuses (no_junction)
    random_arm_tries=100,            # of the tries, how many start from uniformly random arm joints (the rest from hold arms + noise)
    project_max_iter=200, project_error=1e-4,        # config projection: iterations, error threshold (inf-norm, m / rad)
    base_draws=30,                   # base poses drawn in GOAL_BASE_REGION for the J2 + G pair (the first = the route-end pose itself)
    tries_per_base=20)               # J2 tries, then G tries, per base draw
# USER 2026-11-28: where the base may stand for J2 and G (USER 2026-11-28 "ofc for 2 and 3": the base may move near the goal):
# offsets in the frame of the route-end pose
GOAL_BASE_REGION = dict(dx_m=(-0.15, 0.15), dy_m=(-0.15, 0.15), dyaw_deg=(-15.0, 15.0))
# USER 2026-11-28: where the base may stand for the grasp (HPP plans the grasp): offsets in the frame of the start pose
CLAW_CRATE_CLEAR_M = 0.005     # ASSUMED (coordinator 2026-12-15): min distance of a closed claw to every crate geom except the tab it grips
STARTS_PER_DRAW = 12      # ASSUMED (claw-tilt 2026-12-15): see the tilt block of the grasp problem
GRASP_BASE_REGION = dict(dx_m=(-0.15, 0.15), dy_m=(-0.15, 0.15), dyaw_deg=(-15.0, 15.0))
# ASSUMED: the base grid of the hold-solver seeds (USER 2026-11-28 "yes to 1": the grasp from our hold solver over a grid of base offsets): the steps of
# the 11-20 grasp-alternatives grid (runs/carry/grasp_search GRID_D 0.05 m, GRID_YAW 5 deg; ASSUMED there), cells inside GRASP_BASE_REGION
GRASP_GRID_STEP = dict(dxy_m=0.05, dyaw_deg=5.0)
LEG_STEP_M = 0.002                  # USER 2026-11-28: Cartesian step of the grasp leg (JP -> JG) [m]
# USER 2026-11-29 "yes build it, both ends" (backward base solve): base guesses within radius_m of the crate, facing it within +-dyaw_deg of the
# nominal pose's bearing, n per end (guess 0 = the nominal pose).  Each guess is the START of a projection that moves the base and both arms.
BASE_GUESS = dict(radius_m=1.0, dyaw_deg=45.0, n=60)
PLAN_GUESS_N = 60   # ASSUMED: base guesses per the plan's grasp base pose (the same count as BASE_GUESS["n"]); guess 0 = the plan's pose, the others uniform in GRASP_BASE_REGION around it
BASE_SOLVES = ("free", "locked")    # free: base and arms solved together from each guess (USER 2026-11-29); locked: the 11-28 behaviour
PLAN_ASSUMPTIONS = dict(
    plan_grasp="the plan's grasp choices enter the problem (2026-12-15, actor-critic): side (same | swap) = which tab handle each claw takes, roll_deg (0 | 180) = the jaw sign of both claws (hpp_scene.tab_handles), "
               "base_pose = the plan's pre-grasp route end: guess 0 of grasp.base_guesses, the others uniform in GRASP_BASE_REGION around it (region_guesses, PLAN_GUESS_N); the wide BASE_GUESS annulus is not used "
               "then.  The tilt stays solved by HPP",
    PLAN_GUESS_N="ASSUMED: base guesses per the plan's grasp base pose (60, as BASE_GUESS n)")
ASSUMPTIONS = dict(
    BUDGET_S="USER 2026-11-28 planning time cap per part [s]", SHORTCUT_S="ASSUMED shortcut time cap per part [s]",
    SAMPLING="USER 2026-11-28 junction sampling numbers (lift_extra_m, arm_noise_rad, tries, random_arm_tries, project_*)",
    G_J2_base="J2 and G share one base pose: the route-end pose base_sweep.required_end_pose(world) (MODEL) moved by an offset drawn in "
              "GOAL_BASE_REGION (USER 2026-11-28); P3 locks it",
    GRASP_BASE_REGION="USER 2026-11-28 region of the grasp base pose around the start pose (dx, dy [m] in its frame, dyaw [deg])",
    GRASP_GRID_STEP="ASSUMED (USER 2026-11-29) base grid of the hold-solver seeds (the 11-20 grid steps, cells inside GRASP_BASE_REGION)",
    LEG_STEP_M="USER 2026-11-28 Cartesian step of the grasp leg [m]",
    BASE_GUESS="USER 2026-11-29 ('yes build it, both ends'): base guesses of the backward solve (radius around the crate [m], yaw window "
               "around the nominal bearing [deg], count per end); per guess sampling.tries_per_base arm starts (USER 2026-11-28)",
    base_solve="free = the base pose comes out of the grasp / goal projection (base + arms, USER 2026-11-29); locked = drawn in the "
               "GRASP / GOAL_BASE_REGION and held during the projection (USER 2026-11-28)",
    pregrasp_m="USER 11-27: hpp_export.CLAW_CLEARANCE_M + hpp_scene.HANDLE_CLEARANCE_M (the HPP pre-grasp offset)",
    own_tab_min_m="ASSUMED (USER 11-03 example): nyu_gripper.GRASP_CLEARANCE_M; the leg needs min(it, the gap at JG) claw vs its own tab "
                  "(planners/approach.py rule)",
    GOAL_BASE_REGION="USER 2026-11-28 region of the J2 / G base pose around the route-end pose (dx, dy [m] in its frame, dyaw [deg])",
    J1_crate="J1: crate pose = start pose raised by (m_move + a draw of lift_extra_m); J2: goal pose "
             "heading and raised the same way (ASSUMED shape of the junction)")


def base_guesses(nominal_pose, crate_xy, rng, n=None, radius_m=None, dyaw_deg=None):
    """the base guesses of the backward solve -> [[x, y, yaw]] (world, the base_pose convention of the export).  Guess 0 = nominal_pose exactly; the
    others uniform over the disc of radius_m around crate_xy (area-uniform), each facing the crate as the nominal pose does (bearing of the crate
    in the nominal pose's frame) +- dyaw_deg (uniform).  No assumption on which base axis the arms face."""
    n = int(BASE_GUESS["n"] if n is None else n)
    R = float(BASE_GUESS["radius_m"] if radius_m is None else radius_m)
    dw = np.deg2rad(float(BASE_GUESS["dyaw_deg"] if dyaw_deg is None else dyaw_deg))
    x0, y0, w0 = (float(v) for v in nominal_pose)
    cx, cy = (float(v) for v in crate_xy[:2])
    bearing0 = np.arctan2(cy - y0, cx - x0) - w0
    out = [[x0, y0, w0]]
    for _ in range(n - 1):
        r, phi = R * np.sqrt(rng.uniform()), rng.uniform(0.0, 2.0 * np.pi)
        px, py = cx + r * np.cos(phi), cy + r * np.sin(phi)
        yaw = np.arctan2(cy - py, cx - px) - bearing0 + rng.uniform(-dw, dw)
        out.append([float(px), float(py), float(np.arctan2(np.sin(yaw), np.cos(yaw)))])
    return out


def region_guesses(centre_pose, rng, n=None, region=None):
    """the base guesses of the backward solve when the PLAN names the grasp base pose -> [[x, y, yaw]] (world).  Guess 0 = centre_pose exactly (the plan's pose); the others uniform in `region`
    (default GRASP_BASE_REGION: dx, dy [m] in the frame of centre_pose, dyaw [deg]) around it, the offsets as planners/hpp/server.offset_pose."""
    n = int(PLAN_GUESS_N if n is None else n)
    R = GRASP_BASE_REGION if region is None else region
    x0, y0, w0 = (float(v) for v in centre_pose)
    c, s_ = np.cos(w0), np.sin(w0)
    out = [[x0, y0, w0]]
    for _ in range(n - 1):
        dx, dy, dw = rng.uniform(*R["dx_m"]), rng.uniform(*R["dy_m"]), np.deg2rad(rng.uniform(*R["dyaw_deg"]))
        out.append([float(x0 + c * dx - s_ * dy), float(y0 + s_ * dx + c * dy), float(w0 + dw)])
    return out


def plan_grasp(grasp_plan):
    """the plan's grasp choices (None | dict(base_pose=[x, y, yaw] world | None, side, roll_deg)) -> None when none is set (HPP behaves as before) else dict(base_pose, side, roll_deg, assign={claw: tab}).
    The tilt (pitch_deg) is not here: HPP solves it (USER 2026-12-14)."""
    if not grasp_plan:
        return None
    bp = grasp_plan.get("base_pose")
    side, roll = grasp_plan.get("side") or "same", grasp_plan.get("roll_deg")
    assign, roll = HS.grasp_choice(dict(side=side, roll_deg=roll))
    if bp is None and side == "same" and roll is None:
        return None
    return dict(base_pose=None if bp is None else [float(v) for v in bp], side=side, roll_deg=roll, assign=assign)


def _grid_cells(region, step):
    """the (dx, dy, dyaw_deg) cells of the grid inside the region, nearest the start first (|dx| + |dy| in steps + |dyaw| in steps)."""
    def axis(lo, hi, st):
        n = int(np.floor(max(-lo, hi) / st + 1e-9))
        return [round(k * st, 6) for k in range(-n, n + 1) if lo - 1e-9 <= k * st <= hi + 1e-9]
    xs, ys = axis(*region["dx_m"], step["dxy_m"]), axis(*region["dy_m"], step["dxy_m"])
    ws = axis(*region["dyaw_deg"], step["dyaw_deg"])
    cells = [(x, y, w) for x in xs for y in ys for w in ws]
    return sorted(cells, key=lambda c: (abs(c[0]) / step["dxy_m"] + abs(c[1]) / step["dxy_m"] + abs(c[2]) / step["dyaw_deg"], c))


def _hold_cell(args):
    """one grid cell: base_sweep.hold_q of the world with base_dpose = the cell (the hold solver; disk-cached per cell) -> (cell, hold or None)."""
    world, cell = args
    from dataclasses import replace
    from world_model.v2.backends import base_sweep as BSW
    from world_model.v2.backends.carry import nyu_hold as NH
    try:
        hq = BSW.hold_q(replace(world, base_dpose=tuple(float(v) for v in cell)))
        return cell, {k: [float(v) for v in hq[k]] for k in ("left", "right")}
    except NH.GraspUnreachable:
        return cell, None


def grasp_cells(world, procs=1):
    """the hold-solver seeds of the grasp: every cell of GRASP_GRID_STEP inside GRASP_BASE_REGION with a hold pose -> (list of (cell, hold), n cells).
    procs > 1: a process pool (threads pinned by the caller's env)."""
    cells = _grid_cells(GRASP_BASE_REGION, GRASP_GRID_STEP)
    jobs = [(world, c) for c in cells]
    if procs > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(procs, maxtasksperchild=3) as pool:
            out = pool.map(_hold_cell, jobs, chunksize=1)
    else:
        out = [_hold_cell(j) for j in jobs]
    return [(c, h) for c, h in out if h is not None], len(cells)


def _crate_tilt_max_deg(task):
    """the task's U limit on obj_tilt_deg (core/tasks; ASSUMED there): the server's tilt check of the carry parts (server.sample_path_checked users)."""
    from world_model.v2.core import tasks as TK
    return float(TK.u_tilt_limit_deg(task))


def drive_margin_m(backend, part="P2"):
    """-> (m_move, clr, e_arm, tag): THE ONE margin of a base-drive part (G0, P2): CLEARANCE_MIN + the MEASURED arm-track TRAVEL deviation e_arm.  HPP grows every obstacle of the grown scene by it
    (env "move"; G0's own env "move_g0" takes the hold value of e_arm: its arms are still, hpp_goal_planner / the tube check it per knot), and the tube (planners/hpp_plan.attach_tube) requires the same terms per pair: r = (d_grown - CLEARANCE_MIN - e_arm_k) / max(|n_h|, H_FLOOR).  G0 and P2 share the one "move" env, so G0 is grown
    by the travel value although its still arms would need only the hold value (the hold value only lowers the tube's requirement: the planned margin is never below the tube's)."""
    from world_model.v2.backends import tube_clearance as TC
    e_arm, tag = TC.arm_deviation()
    if part == "G0":                                                        # USER 2026-12-15 (b): the HOLD value for a part whose arms are still (G0 drives with its arms at the start pose), the travel value otherwise
        e_hold, why = TC.arm_hold("G0")
        if e_hold is not None:
            e_arm, tag = float(e_hold), why
    clr = BR._base_clr(backend)
    return clr + e_arm, clr, e_arm, tag


# USER 2026-12-17 ("go back to s7"): the s7 planning. Crate pairs get g + load margin only: no between-knot allowance, no per-part
# crate-card margin, and P1/P3 get no crate-pair margin.  Git tag s7-mark-2026-12-17.
def pair_class_terms(backend, part="P2", load_margin_m=0.0):
    """-> {"robot": g, "crate": g + load_margin} [m]: the obstacle margin of each pair class of a base-drive part, the same terms the tube subtracts (planners/hpp_plan.attach_tube x = d - load_margin [crate pairs only] - CLEARANCE_MIN
    - e_arm_k).  robot = robot vs scene (drive_margin_m); crate = the carried crate vs scene.  One source for HPP's problem and the test that compares the two."""
    g = drive_margin_m(backend, part)[0]
    return {"robot": g, "crate": g + float(load_margin_m)}


def _margins(backend, task, cmd):
    """-> (m_still, m_move, tags dict, cmd).  Fails closed: PlanRefused(reason='missing_card') when the card has no valid entry."""
    if cmd is None:
        raise ValueError("hpp_problem: the base command cmd is required (no default command)")
    lv = cmd
    m, tag, src = BR.carry_tracking_margin(lv, task, None)           # route not given: the card's family coverage is not judged (reported)
    if m is None:
        raise PlanRefused(f"hpp: {tag}", reason="missing_card", part="P2", detail=str(tag))
    thr, clr, e_arm, e_tag = drive_margin_m(backend)                 # USER 2026-12-15 ("Both"): CLEARANCE_MIN + e_arm, the same terms as the tube; no map-error scalar (the obstacles are the grown scene)
    tags = dict(m_still="ASSUMED backend.CLEARANCE_MIN (robots/nero_arm/clearance.py: 5 mm, the planner's clearance rule)",
                m_move=f"ASSUMED backend.CLEARANCE_MIN (5 mm) + {1e3 * e_arm:.2f} mm {e_tag}; obstacles = the GROWN scene (geom_world.grown_world: contains every member of the measured set), so no map-error scalar; {BR.BASE_DRIVE_RULE}; "
                       f"card path_dev NOT added (recorded in card_margin_m)",
                base_cmd=lv, card_margin_m=float(m), card_src=str(src), e_arm_m=float(e_arm), clr_m=float(clr))
    return clr, float(thr), tags, lv


FIXED_ASSUMPTIONS = dict(
    fixed_base="the base (x, y, yaw) is LOCKED at the world's base pose in every part: the task has no base move (TaskDef.base is None); lift_1 = lift_2 locked as in every task",
    m_move_fixed="USER 2026-12-09 (\"20.45 mm (5 + measured approach error)\"): m_move = CLEARANCE_MIN + the arm-track card's travel-leg max deviation (robots/nero_arm/arm_track_card, max over n), "
                 "which measured the grasp approach; a fixed-base task has no base card, and the carry leg is taken to track no worse than that leg",
    goal_fixed="the goal object pose = start xy + TaskDef.goal_dxy, z = goal support top + the start rest offset, the start orientation (hpp_scene.fixed_goal_pose, MODEL)",
    object_shapes="tray: mugs = their bounding boxes at the start pose, rigid on the tray; pot: bounding square box + lid bounding box rigid on the pot, handles as boxes "
                  "(USER 2026-12-06 Bounding square); non-box static geoms = their oriented bounding boxes (hpp_scene.geom_bbox)")


def _margins_fixed(backend, task):
    """-> (m_still, m_move, tags dict, None) of a fixed-base task: PlanRefused(reason='missing_card') when the arm-track card is not readable."""
    from world_model.v2.robots.nero_arm import arm_track_card as ATC
    clr = float(getattr(backend, "CLEARANCE_MIN", 0.005))
    card, why = ATC.load()
    if card is None:
        raise PlanRefused(f"hpp: {why}", reason="missing_card", part="P2", detail=str(why))
    m = float(ATC.margins(card)["travel"])
    thr, _ = BR.sweep_threshold(backend, m)
    tags = dict(m_still="ASSUMED backend.CLEARANCE_MIN (robots/nero_arm/clearance.py: 5 mm, the planner's clearance rule)",
                m_move="base_route.sweep_threshold = CLEARANCE_MIN + the MEASURED arm-track card travel-leg deviation (max over n; ASSUMED to cover the weld carry: "
                       "the card measured the grasp approach); fixed base: no base card", base_cmd=None, card_margin_m=m, card_src=str(ATC.ARM_TRACK_CARD))
    return clr, float(thr), tags, None


def build_problem(out_dir, world, backend, cmd, seed=0, budget=None, *, task, grow_mode="swept", robot_convex=True,
                  goal_region=True, grasp=False, start_arms=None, seed_arms=None, hold_cells=None, base_solve="free", goal=None, grasp_plan=None, scene_world=None, drift_e_m=0.0, drift_grow="horizontal", load_margin_m=0.0):
    """write the exports and <out_dir>/problem.json -> the path of problem.json.  `backend`: backends/base_sweep (truth: world = a sim world) or
    backends/geom_world (set: world = a GeomWorld).  budget: {part: seconds} overriding BUDGET_S.
    grow_mode "swept" (default; one coal Box per obstacle with swept-sphere radius = the margin) or "exact" (23 pieces per box); both are the
    exact Minkowski sum (hpp_scene.grown_pieces), the swept one is faster.  robot_convex: the server turns the robot's BVH meshes into coal
    Convex (the same vertices; the MuJoCo collision meshes are convex hulls).  goal_region: True = GOAL_BASE_REGION, False = J2 and G at the
    route-end pose (the 11-27 behaviour), or a region dict.  grasp: grasp mode (module doc); start_arms = {side: (7,)} the free arms at the
    start; seed_arms = {side: (7,)} a hold pose used only as the projection guess of JG (None: random and start-arm guesses); hold_cells =
    grasp_cells(world) (the hold-solver seeds: the server tries each cell's base pose with its hold as the guess, before its random draws).
    base_solve "free" (USER 2026-11-29): the grasp and goal base poses come out of the projection from base_guesses (grasp.base_guesses around the
    start crate, nominal = the start pose; goal.base_guesses around the goal crate, nominal = the route-end pose); "locked": the 11-28 draws.
    task: the task name (required, no default); its scene names the start and goal support geoms (hpp_scene.goal_geom_name(model, task)).
    grasp_plan (2026-12-15 actor-critic; None = as before, the problem.json is byte-identical): the plan's grasp choices dict(base_pose [x, y, yaw] world | None, side "same" | "swap", roll_deg None | 0 | 180)
    (plan_grasp): side / roll_deg choose which claw takes which tab handle and its jaw sign (hpp_scene.tab_handles), base_pose centres the grasp base guesses (region_guesses; base_solve "free" only).
    problem["grasp"]["plan"] records them with the draw region.
    scene_world (USER 2026-12-15 "Both"; grasp mode only; None = the scene of `world`): the sim world whose registered episode (base_sweep._EP; geom_world._episode) holds the OBSTACLES the problem grows: the set's GROWN scene
    (geom_world.grown_world(gw)).  The crate, its handles and the robot still come from `world` (the point world).  The drive margin is drive_margin_m (CLEARANCE_MIN + e_arm), the same terms as the tube; there is no map-error scalar.
    drift_e_m (USER 2026-12-15 "Sideways grow, card numbers"; 0 = none, the problem is as before): e [m] of the speed LEVEL `cmd` (tube_clearance.hpp_drift_e: the tube's error model at that level, the MEASURED card envelope by default),
    a float (both parts) or {"G0": e, "P2": e}: each base-drive part has its OWN env, "move_g0" (G0) and "move" (P2), grown by its own e(level), so G0's start (which sits closer to the counter than P2's e allows) is judged with G0's e; the
    "move" env (P2) and "move_g0" (G0) are the grown scene (+) ball(CLEARANCE_MIN + e_arm) (+) HORIZONTAL disc(e): hpp_scene._export_env (hgrow_m) states and proves the sum.  drift_grow 'horizontal' (the user's ruling) | 'isotropic' (every box
    grown by e on all axes: x >= e |n_h| holds by construction at every pair, over-grown vertically).  One margin source with the tube: the tube's r = (d - CLEARANCE_MIN - e_arm_k) / |n_h| >= e(level) is what the problem
    keeps, up to the 'horizontal' tilted-normal case named there.  The e is a HORIZONTAL drift bound |dxy| + RHO |dpsi| (RHO = the card's lever R): it covers every robot point and the crate whose lever is <= RHO (tube_clearance.run_geometry
    measures the run's lever; the plan reports the check), the arms included.
    load_margin_m (USER 2026-12-15 "Both"; geom_world.load_margin(gw), MODEL: the crate pose / size spread of the measured set beyond the grown crate; 0 on a true scene): the tube subtracts it on the pairs with the crate ONLY
    (base_sweep load_margin), so P2's env keeps m_move = CLEARANCE_MIN + e_arm for the robot's pairs and carries a second set of obstacle links "<B>__cx" grown by + load_margin that collide with the crate geoms only
    (hpp_scene._export_env crate_extra_m; planners/hpp/server.Ctx).  Per pair class, one source (`pair_class_terms`): robot-vs-scene = CLEARANCE_MIN + e_arm (+ e), crate-vs-scene = that + load_margin (+ e).  Arm-vs-crate rows:
    UNCHANGED (the crate geoms are not grown).  G0's locked crate (an obstacle there) is grown by it (crate_swept), as before.
    Soundness (MODEL): the tube's row for a crate pair is x = d_grown - load_margin - CLEARANCE_MIN - e_arm_k >= e max(|n_h|, h_floor), i.e. the crate must be >= g + lm from the grown scene with the same drift proof as drift_grow_extents
    at g' = g + lm; the "__cx" link IS that set (swept radius g + lm, drift extents at g + lm), so a crate configuration HPP admits satisfies the row, and every robot pair is as before."""
    gp = plan_grasp(grasp_plan)
    if gp is not None and gp["base_pose"] is not None and base_solve != "free":
        raise ValueError("grasp_plan base_pose: needs base_solve 'free' (the locked draws are centred on the start pose in planners/hpp/server.py)")
    if base_solve not in BASE_SOLVES:
        raise ValueError(f"base_solve must be one of {BASE_SOLVES}")
    out = pathlib.Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    fixed = not TK.task(task).base
    if fixed:
        base_solve, goal_region = "locked", False
        m_still, m_move, mtags, lv = _margins_fixed(backend, task)
    else:
        m_still, m_move, mtags, lv = _margins(backend, task, cmd)
        m_g0 = drive_margin_m(backend, "G0")[0]
        mtags = dict(mtags, load_margin_m=float(load_margin_m), m_move_g0=f"CLEARANCE_MIN + e_arm {'hold (MEASURED, arms still)' if m_g0 < m_move - 1e-9 else 'travel (no hold card)'} = {1e3 * m_g0:.2f} mm")
        e_by = dict(G0=float(drift_e_m.get("G0", 0.0)), P2=float(drift_e_m.get("P2", 0.0))) if isinstance(drift_e_m, dict) else dict(G0=float(drift_e_m), P2=float(drift_e_m))
        drift_e_m = max(e_by.values())
        mtags = dict(mtags, drift_e_by_part=e_by, drift_e_m=float(drift_e_m), drift_grow=str(drift_grow) if drift_e_m else None, drift_level=float(cmd), drift_e_tag="MEASURED card envelope e(level) = lat_max + RHO yaw_max (tube_clearance.hpp_drift_e), horizontal" if drift_e_m else None)
    is_set = hasattr(backend, "point_world")
    if grasp and (is_set or start_arms is None):
        raise ValueError("grasp mode needs the truth backend and start_arms")
    if fixed and not is_set:                   # the fixed-base truth scene: the swerve robot, the task's own supports, no second table
        robot_world, hq = world, (None if grasp else backend.hold_q(world))
        scene, crate_model = HS.fixed_scene(world, task), None
    elif grasp:
        robot_world, hq = world, None
        scene, crate_model = (backend._episode(world).m, None) if scene_world is None else (backend._episode(scene_world).m, backend._episode(world).m)
    elif is_set:
        from world_model.v2.backends import swerve_episode as SM
        pw = backend.point_world(world)
        hq = backend.hold_q(world)
        scene = backend.compose(world)
        # the planning POINT world's scene: the crate and the handles start from the point (H2 finding 6)
        crate_model = SM.make_ep(pw, hold_q=hq).m
        robot_world = pw
    else:
        robot_world, hq = world, backend.hold_q(world)
        scene, crate_model = backend._episode(world).m, None
    ex = HS.export_world(out, scene, robot_world, hq, m_still, grow_mode=grow_mode, crate_model=crate_model, extra_env_grows={"move": m_move, **({"move_g0": m_g0} if not fixed else {})}, extra_env_hgrows={"move": e_by["P2"], "move_g0": e_by["G0"]} if not fixed else None, hgrow_mode=drift_grow, extra_env_crate={"move": float(load_margin_m)} if not fixed else None, task=task,
                         start_arms=start_arms if grasp else None, fixed=fixed, grasp=None if gp is None else dict(side=gp["side"], roll_deg=gp["roll_deg"]))
    qm = ex["robot"]["q_map"]
    ge = ex["goal"]
    if goal is not None:                       # target-state design: goal pose region, goal support and base region from the GoalSpec (backends/hpp_goal.py)
        from world_model.v2.backends import hpp_goal as HG
        ge, goal_region = HG.apply_goal(ge, ex, goal, backend, world, goal_region)
        if fixed:                              # the base does not move: the goal region is the object's; the base stays at the start pose
            ge["base_pose_route_end"], ge["goal"]["heading"], goal_region = list(ex["start"]["base_pose"]), float(ex["start"]["base_pose"][2]), False
    mapping = dict(x=0, y=1, cos=2, sin=3, lift=qm["lift_1"], lift_2=qm["lift_2"],
                   left=[qm[f"left_arm_joint{i + 1}"] for i in range(7)], right=[qm[f"right_arm_joint{i + 1}"] for i in range(7)], nq=int(qm["nq"]))
    if "fingers" in ex["robot"]:                                               # claw tilt: the jaw hinges are joints of the one robot (q indices; the arm rows never use them)
        mapping["fingers"] = {s_: [int(i_) for i_ in v_] for s_, v_ in ex["robot"]["fingers"]["idx"].items()}
    envs = {}
    for k, name in (("main", "still"), ("move", "move"), ("move_g0", "move_g0")):
        if k not in ex["envs"]:
            continue
        e = ex["envs"][k]
        sup = {role: dict(pieces=[f"env/{ln}_0" for ln in e["links"][g]], real=f"env/{e['real_link'][g]}_0" if g in e["real_link"] else None, geom=g)
               for role, g in ex["supports"].items()}
        envs[name] = dict(urdf=e["urdf"], srdf=e["srdf"], grow_m=e["grow_m"], hgrow_m=float(e.get("hgrow_m") or 0.0), hgrow_mode=e.get("hgrow_mode"), supports=sup,
                          grown_pieces=[f"env/{ln}_0" for g, lns in e["links"].items() if g != "floor" for ln in lns] + [f"env/{ln}_0" for ln in e.get("crate_only", [])],
                          crate_only_links=[f"env/{ln}_0" for ln in e.get("crate_only", [])],
                          real_links=[f"env/{ln}_0" for ln in e["real_link"].values()],
                          swept={f"env/{ln}_0": float(r) for ln, r in e.get("swept", {}).items()})
    prob = dict(
        schema=1, task=task, backend="geom_world" if is_set else "base_sweep", seed=int(seed), base_cmd=lv, box=None if fixed else BX.as_dict(BX.box_of(lv)),
        files=dict(robot_urdf=ex["robot"]["urdf"], robot_srdf=ex["robot"]["srdf"], robot_open_urdf=ex["robot_open"]["urdf"], robot_open_srdf=ex["robot_open"]["srdf"], crate_urdf=ex["crate"]["urdf"], crate_srdf=ex["crate"]["srdf"],
                   env_still_urdf=envs["still"]["urdf"], env_still_srdf=envs["still"]["srdf"], env_move_urdf=envs["move"]["urdf"],
                   env_move_srdf=envs["move"]["srdf"], **({"env_move_g0_urdf": envs["move_g0"]["urdf"], "env_move_g0_srdf": envs["move_g0"]["srdf"]} if "move_g0" in envs else {})),
        out_dir=str(out),
        envs={k: {a: b for a, b in v.items() if a not in ("urdf", "srdf")} for k, v in envs.items()},
        q_robot=[float(v) for v in ex["start"]["q_hpp"]], crate_pose=[float(v) for v in ex["start"]["crate_pose"]],
        goal_crate_pose=[float(v) for v in ge["crate_pose"]], goal=dict(base_pose=[float(v) for v in ge["base_pose_route_end"]],
                                                                       heading=float(ge["goal"]["heading"]),
                                                                       goal_xy=[float(v) for v in ge["goal"]["goal_xy"]],
                                                                       base_region=(GOAL_BASE_REGION if goal_region is True
                                                                                    else goal_region or None)),
        start_base_pose=[float(v) for v in ex["start"]["base_pose"]],
        lift_idx=[int(qm["lift_1"]), int(qm["lift_2"])],
        mapping=mapping,
        fast=dict(grow_mode=grow_mode, robot_convex=bool(robot_convex)),
        pairs=dict(claw_geoms=ex["claw_geoms"], crate_geoms=ex["crate_geoms"], remove_claw_crate=True),
        margins=dict(still=m_still, move=m_move, load_margin_m=float(load_margin_m), crate_raise_m=0.0 if fixed else float(load_margin_m) + (HS.drift_grow_extents(e_by['P2'], m_move + float(load_margin_m))[1] if drift_grow == 'horizontal' else e_by['P2']), **({"move_g0": m_g0} if "move_g0" in envs else {}), tags=mtags),
        validation_step_m=VALIDATION_STEP_M,
        budget_s={**BUDGET_S, **{k: float(v) for k, v in (budget or {}).items()}}, shortcut_s=SHORTCUT_S,
        sampling=SAMPLING, assumptions={**ASSUMPTIONS, **FIXED_ASSUMPTIONS} if fixed else ASSUMPTIONS, base_solve=base_solve, base_guess=BASE_GUESS,
        crate_level=True, crate_tilt_max_deg=_crate_tilt_max_deg(task))     # USER 2026-12-10 (carry-path fixes): the server keeps the carried crate level and refuses a path above the task's U tilt
    if fixed:
        prob["fixed_base"] = True
    if gp is not None:
        prob["assumptions"] = {**prob["assumptions"], **PLAN_ASSUMPTIONS}
    if base_solve == "free":
        prob["goal"]["base_guesses"] = base_guesses(prob["goal"]["base_pose"], prob["goal_crate_pose"], np.random.default_rng(int(seed) * 1000 + 12_000))
    if grasp:
        from world_model.v2.backends.carry import nyu_hold as NH
        from world_model.v2.robots.nero_arm import nyu_gripper as NG
        Ro = ex["crate"]["T_obj"][:3, :3]
        assign = HS.grasp_choice(dict(side=gp["side"], roll_deg=gp["roll_deg"]) if gp is not None else None)[0]      # {claw side: the tab side it takes}
        seed_q = None
        if seed_arms is not None:
            seed_q = [float(v) for v in ex["start"]["q_hpp"]]
            for side in ("left", "right"):
                for i in range(7):
                    seed_q[qm[f"{side}_arm_joint{i + 1}"]] = float(seed_arms[side][i])
        sx, sy, syaw = (float(v) for v in ex["start"]["base_pose"])
        seeds = []
        for cell, hq_ in (hold_cells[0] if hold_cells else []):
            q_ = [float(v) for v in ex["start"]["q_hpp"]]
            for side in ("left", "right"):
                for i in range(7):
                    q_[qm[f"{side}_arm_joint{i + 1}"]] = float(hq_[side][i])
            # base_sweep.start_pose of the moved world: the rotation centre + (dx, dy) in the WORLD frame, yaw + dyaw (MODEL, as base_sweep.start_pose)
            seeds.append(dict(offset=[float(v) for v in cell], base_pose=[sx + cell[0], sy + cell[1], syaw + float(np.deg2rad(cell[2]))], seed_q=q_))
        prob["mode"] = "grasp"
        prob["grasp"] = dict(start_arms={k: [float(v) for v in start_arms[k]] for k in ("left", "right")}, seed_q=seed_q,
                             base_region=None if fixed else GRASP_BASE_REGION, pregrasp_m=float(HE.CLAW_CLEARANCE_M + HS.HANDLE_CLEARANCE_M),
                             approach={k: [float(v) for v in Ro @ NH.APPROACH[assign[k]]] for k in ("left", "right")},
                             own_tab_min_m=float(NG.GRASP_CLEARANCE_M), leg_step_m=LEG_STEP_M,
                             tabs={k: ex["crate_tabs"][assign[k]] for k in ("left", "right")},
                             hold_seeds=seeds, hold_cells_tried=int(hold_cells[1]) if hold_cells else 0, grid_step=GRASP_GRID_STEP)
        if ex["crate"].get("masks"):                       # claw tilt (2026-12-15): the tab grasp leaves the rotation about the object x axis free; see hpp_scene.TILT_RANGE_DEG
            m_ = ex["robot"]["model"]
            Cl = {}
            for side in ("left", "right"):
                C9 = np.zeros(9)
                mujoco.mju_quat2Mat(C9, m_.site_quat[m_.site(f"{side}_arm_ee_grasp").id])
                Cl[side] = [float(v) for v in C9.reshape(3, 3).T @ np.array([0.0, 0.0, 1.0])]      # MODEL: the approach = the gripper_base z axis, in the gripper (site) frame
            prob["grasp"]["tilt"] = dict(range_deg=[float(v) for v in HS.TILT_RANGE_DEG], range_tag="ASSUMED (USER 2026-12-14): + = claw tips down, up to 30 deg; - = up, up to 10 deg",
                                         sign={k: float(HS.TILT_SIGN[assign[k]]) for k in ("left", "right")},
                                         free_axis={n: int(list(mk[3:]).index(False)) for n, mk in ex["crate"]["masks"].items()}, axis_sign={n: float(sg) for n, (_, sg) in HS.tilt_axes(ex["crate"]["handles"]).items()},
                                         axis_crate=[1.0, 0.0, 0.0], approach_local=Cl, pivot_shift_m=float(NH.SHIFT_M), starts_per_draw=STARTS_PER_DRAW, starts_tag="ASSUMED (claw-tilt 2026-12-15): further JG attempts per base draw, each with a tilt START drawn uniformly in range_deg, after the straight start fails",
                                         fingers=dict(joints=ex["robot"]["fingers"]["joints"], idx={k: [int(i_) for i_ in v_] for k, v_ in ex["robot"]["fingers"]["idx"].items()},
                                                       open_theta=float(ex["robot"]["fingers"]["open_theta"]), jaw=NH.jaw_params(), straight_theta=float(NH.hold_theta(0.0)),
                                                       tag="the jaw angle theta of each claw is LOCKED per part: open = open_theta, closed = robots/nero_arm/jaw_opening.theta_hold(jaw, |tilt of that claw|) = nyu_hold.hold_opening(pitch=)['theta'] (MODEL; clearance ASSUMED 2 mm per side, nyu_gripper)"),
                                         claw_crate_clear_m=CLAW_CRATE_CLEAR_M, claw_crate_tag="ASSUMED (coordinator 2026-12-15 '5 mm clearance'): the closed claw vs every crate geom except the tab it grips")
        if base_solve == "free":
            if gp is not None and gp["base_pose"] is not None and not fixed:
                prob["grasp"]["base_guesses"] = region_guesses(gp["base_pose"], np.random.default_rng(int(seed) * 1000 + 11_000))
            else:
                prob["grasp"]["base_guesses"] = base_guesses(prob["start_base_pose"], prob["crate_pose"], np.random.default_rng(int(seed) * 1000 + 11_000))
        if gp is not None:
            prob["grasp"]["plan"] = dict(side=gp["side"], roll_deg=gp["roll_deg"], assign=gp["assign"], base_pose=gp["base_pose"],
                                         base_region=None if gp["base_pose"] is None else GRASP_BASE_REGION, n_guesses=None if gp["base_pose"] is None else PLAN_GUESS_N,
                                         tag="the plan's choice (proposer/compile.build_hpp); the region = GRASP_BASE_REGION (USER 2026-11-28) around base_pose, ASSUMED to be the plan's tolerance")
    p = out / "problem.json"
    p.write_text(json.dumps(prob, indent=1, sort_keys=True))
    return str(p)
