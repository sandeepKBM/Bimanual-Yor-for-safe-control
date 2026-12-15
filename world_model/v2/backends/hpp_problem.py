"""backends/hpp_problem.py -- build the problem.json of the HPP planner (planners/hpp/server.py) for one world.  SIMULATION ONLY (no hardware code).
Main env (mujoco, numpy; no pinocchio / HPP import).  H3 of the HPP plan.

The robot starts HOLDING the crate (the grasp is a rigid weld from t = 0): three parts, all in the single state "both grasped" (closed chain), lift_1
=
lift_2 locked at the start value.
  P1 lift      base LOCKED at its start pose; obstacles grown by m_still = backend.CLEARANCE_MIN.  Start config -> J1.
  P2 carry     base and arms move together; obstacles grown by m_move = base_route.sweep_threshold(backend, card margin) (the ONE whole-route rule:
               CLEARANCE_MIN + the MEASURED tracking margin of the card entry "loaded:<task>/<cmd:g>", the command is the caller's
               (required, no default); the route is not known, so card coverage is not judged).  J1 -> J2.  A missing card entry refuses (missing_card).
  P3 place     base LOCKED at J2's base pose; margin m_still.  J2 -> G (the crate at the goal pose on the goal support).  J2 and G share one
               base pose drawn in GOAL_BASE_REGION around the route-end pose (USER 2026-11-28).
Truth backend = backends/base_sweep; set backend = backends/geom_world (SET worlds: the obstacles are the grown scene, the crate and the handles come
from the planning POINT world).  Claw fingers / gripper bodies vs the crate are not checked (the weld); every other pair is.

Grasp mode (grasp=True; USER 2026-11-28 "ofc for 2 and 3": HPP plans the grasp): the robot starts with free arms (start_arms, the caller's;
the runs pass robots/nero_arm/travel_pose.TUCKED_Q) and the crate on the counter; parts G0 drive, G1 reach, G2 leg come before P1 (planners/hpp/server.py),
the handles are hpp_scene.tab_handles (no hold solve).  Truth backend only.

Base poses at the two ends (base_solve, default "free", USER 2026-11-29 "yes build it, both ends"): the grasp base pose and the J2 / G base pose come
out of a projection that moves the base WITH the arms, started from base_guesses (BASE_GUESS: around the crate, guess 0 = the nominal pose).
base_solve "locked" (USER 2026-11-28): drawn in GRASP_BASE_REGION / GOAL_BASE_REGION around the nominal pose and held while the arms are projected.

Fixed-base tasks (TaskDef.base is None: box, tray2/4/6, pot; USER 2026-12-09 "HPP only"): the robot is the same exported swerve robot with the base x, y, yaw LOCKED at the
world's base pose in every part (problem key "fixed_base": true, goal.base_pose = the start pose, no base region, no base guesses, base_solve "locked"; the server anchors
the base).  The scene is hpp_scene.fixed_scene (the task's own supports, no second table); the goal is hpp_scene.fixed_goal_pose (start + goal_dxy on the goal support).  The
carry margin has no base card: m_move = CLEARANCE_MIN + the MEASURED arm-track card's travel-leg deviation (_margins_fixed).  `cmd` is not used (None).

Tags: each number below says its tag (ASSUMED = chosen by us, not approved; USER 2026-11-28 = approved 11-28, ledger row "HPP numbers approved"); each is carried in problem.json "assumptions".
"""
from __future__ import annotations

import json
import pathlib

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
GRASP_BASE_REGION = dict(dx_m=(-0.15, 0.15), dy_m=(-0.15, 0.15), dyaw_deg=(-15.0, 15.0))
# ASSUMED: the base grid of the hold-solver seeds (USER 2026-11-28 "yes to 1": the grasp from our hold solver over a grid of base offsets): the steps of
# the 11-20 grasp-alternatives grid (runs/carry/grasp_search GRID_D 0.05 m, GRID_YAW 5 deg; ASSUMED there), cells inside GRASP_BASE_REGION
GRASP_GRID_STEP = dict(dxy_m=0.05, dyaw_deg=5.0)
LEG_STEP_M = 0.002                  # USER 2026-11-28: Cartesian step of the grasp leg (JP -> JG) [m]
# USER 2026-11-29 "yes build it, both ends" (backward base solve): base guesses within radius_m of the crate, facing it within +-dyaw_deg of the
# nominal pose's bearing, n per end (guess 0 = the nominal pose).  Each guess is the START of a projection that moves the base and both arms.
BASE_GUESS = dict(radius_m=1.0, dyaw_deg=45.0, n=60)
BASE_SOLVES = ("free", "locked")    # free: base and arms solved together from each guess (USER 2026-11-29); locked: the 11-28 behaviour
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


def _margins(backend, task, cmd):
    """-> (m_still, m_move, tags dict, cmd).  Fails closed: PlanRefused(reason='missing_card') when the card has no valid entry."""
    clr = float(getattr(backend, "CLEARANCE_MIN", 0.005))
    if cmd is None:
        raise ValueError("hpp_problem: the base command cmd is required (no default command)")
    lv = cmd
    m, tag, src = BR.carry_tracking_margin(lv, task, None)           # route not given: the card's family coverage is not judged (reported)
    if m is None:
        raise PlanRefused(f"hpp: {tag}", reason="missing_card", part="P2", detail=str(tag))
    thr, _ = BR.sweep_threshold(backend, m)
    tags = dict(m_still="ASSUMED backend.CLEARANCE_MIN (robots/nero_arm/clearance.py: 5 mm, the planner's clearance rule)",
                m_move=f"base_route.sweep_threshold = CLEARANCE_MIN + card margin; {tag}; the route is not judged against the card family",
                base_cmd=lv, card_margin_m=float(m), card_src=str(src))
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
                  goal_region=True, grasp=False, start_arms=None, seed_arms=None, hold_cells=None, base_solve="free", goal=None):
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
    task: the task name (required, no default); its scene names the start and goal support geoms (hpp_scene.goal_geom_name(model, task))."""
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
    is_set = hasattr(backend, "point_world")
    if grasp and (is_set or start_arms is None):
        raise ValueError("grasp mode needs the truth backend and start_arms")
    if fixed and not is_set:                   # the fixed-base truth scene: the swerve robot, the task's own supports, no second table
        robot_world, hq = world, (None if grasp else backend.hold_q(world))
        scene, crate_model = HS.fixed_scene(world, task), None
    elif grasp:
        robot_world, hq = world, None
        scene, crate_model = backend._episode(world).m, None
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
    ex = HS.export_world(out, scene, robot_world, hq, m_still, grow_mode=grow_mode, crate_model=crate_model, extra_env_grows={"move": m_move}, task=task,
                         start_arms=start_arms if grasp else None, fixed=fixed)
    qm = ex["robot"]["q_map"]
    ge = ex["goal"]
    if goal is not None:                       # target-state design: goal pose region, goal support and base region from the GoalSpec (backends/hpp_goal.py)
        from world_model.v2.backends import hpp_goal as HG
        ge, goal_region = HG.apply_goal(ge, ex, goal, backend, world, goal_region)
        if fixed:                              # the base does not move: the goal region is the object's; the base stays at the start pose
            ge["base_pose_route_end"], ge["goal"]["heading"], goal_region = list(ex["start"]["base_pose"]), float(ex["start"]["base_pose"][2]), False
    mapping = dict(x=0, y=1, cos=2, sin=3, lift=qm["lift_1"], lift_2=qm["lift_2"],
                   left=[qm[f"left_arm_joint{i + 1}"] for i in range(7)], right=[qm[f"right_arm_joint{i + 1}"] for i in range(7)], nq=int(qm["nq"]))
    envs = {}
    for k, name in (("main", "still"), ("move", "move")):
        e = ex["envs"][k]
        sup = {role: dict(pieces=[f"env/{ln}_0" for ln in e["links"][g]], real=f"env/{e['real_link'][g]}_0" if g in e["real_link"] else None, geom=g)
               for role, g in ex["supports"].items()}
        envs[name] = dict(urdf=e["urdf"], srdf=e["srdf"], grow_m=e["grow_m"], supports=sup,
                          grown_pieces=[f"env/{ln}_0" for g, lns in e["links"].items() if g != "floor" for ln in lns],
                          real_links=[f"env/{ln}_0" for ln in e["real_link"].values()],
                          swept={f"env/{ln}_0": float(r) for ln, r in e.get("swept", {}).items()})
    prob = dict(
        schema=1, task=task, backend="geom_world" if is_set else "base_sweep", seed=int(seed), base_cmd=lv, box=None if fixed else BX.as_dict(BX.box_of(lv)),
        files=dict(robot_urdf=ex["robot"]["urdf"], robot_srdf=ex["robot"]["srdf"], robot_open_urdf=ex["robot_open"]["urdf"], robot_open_srdf=ex["robot_open"]["srdf"], crate_urdf=ex["crate"]["urdf"], crate_srdf=ex["crate"]["srdf"],
                   env_still_urdf=envs["still"]["urdf"], env_still_srdf=envs["still"]["srdf"], env_move_urdf=envs["move"]["urdf"],
                   env_move_srdf=envs["move"]["srdf"]),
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
        margins=dict(still=m_still, move=m_move, tags=mtags),
        validation_step_m=VALIDATION_STEP_M,
        budget_s={**BUDGET_S, **{k: float(v) for k, v in (budget or {}).items()}}, shortcut_s=SHORTCUT_S,
        sampling=SAMPLING, assumptions={**ASSUMPTIONS, **FIXED_ASSUMPTIONS} if fixed else ASSUMPTIONS, base_solve=base_solve, base_guess=BASE_GUESS,
        crate_level=True, crate_tilt_max_deg=_crate_tilt_max_deg(task))     # USER 2026-12-10 (carry-path fixes): the server keeps the carried crate level and refuses a path above the task's U tilt
    if fixed:
        prob["fixed_base"] = True
    if base_solve == "free":
        prob["goal"]["base_guesses"] = base_guesses(prob["goal"]["base_pose"], prob["goal_crate_pose"], np.random.default_rng(int(seed) * 1000 + 12_000))
    if grasp:
        from world_model.v2.backends.carry import nyu_hold as NH
        from world_model.v2.robots.nero_arm import nyu_gripper as NG
        Ro = ex["crate"]["T_obj"][:3, :3]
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
                             approach={k: [float(v) for v in Ro @ NH.APPROACH[k]] for k in ("left", "right")},
                             own_tab_min_m=float(NG.GRASP_CLEARANCE_M), leg_step_m=LEG_STEP_M,
                             tabs={k: ex["crate_tabs"][k] for k in ("left", "right")},
                             hold_seeds=seeds, hold_cells_tried=int(hold_cells[1]) if hold_cells else 0, grid_step=GRASP_GRID_STEP)
        if base_solve == "free":
            prob["grasp"]["base_guesses"] = base_guesses(prob["start_base_pose"], prob["crate_pose"], np.random.default_rng(int(seed) * 1000 + 11_000))
    p = out / "problem.json"
    p.write_text(json.dumps(prob, indent=1, sort_keys=True))
    return str(p)
