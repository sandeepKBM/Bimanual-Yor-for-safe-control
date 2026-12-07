"""Gate of the pre-grasp base_move + grasp plan step (11-20 plan series B3).  SIMULATION ONLY, CPU, no network.

  test_start_pose_follows            after a pre-grasp move the planning world's start pose = the commanded end pose
  test_goal_heading_fixed            the goal heading is the scene's, independent of a pre-grasp turn
  test_sweep_load_static             sweep(load_rides=False): the crate stays on the counter and counts as an obstacle
  test_plan_key_has_grasp_and_pre_base
  test_B_world_compiles_with_pregrasp  world 6 of box_bookcase (grasp unreachable at the nominal base, reachable at the base offset found in
                                       /common/users/ss5772/downloads/bimanual/2026-11-20_grasp_alternatives) compiles with a pre-grasp base_move
  test_tucked_pose_clear_at_start    TUCKED_Q: claws inside the wheel-module footprint, >= CLEARANCE_MIN from every world geom at the start pose (worlds 0..N_TUCK-1 here; 0..49 by the owner)
"""
import dataclasses
import math

import numpy as np
import pytest

from world_model.v2.backends import base_sweep as BSW
from world_model.v2.envs.table_behind import worlds as SM
from world_model.v2.backends.scenes import contents as SC
from world_model.v2.planners import approach as AP
from world_model.v2.backends import base_route as BR
from world_model.v2.planners import closed_chain as CCP

TASK = "box_bookcase"
ROUTE = (("line", 0.05),)                # base offset (0.05, 0, 0): used by the pose / key tests
CELL = (0.05, -0.05, 0.0)               # base offset (dx m, dy m, dyaw deg): a passing cell of world 6 in the grasp-alternatives grid (ok: true, joint margin 0.044, clearance 20 mm) whose default carry route also exists (the (.05,-.05,10) cell does not)
ROUTE_TURN = (("turn", 10.0), ("line", 0.05), ("turn", -10.0))
N_TUCK = 6                               # worlds checked in the test (owner: all 50)


@pytest.fixture(scope="module")
def w6():
    return SM.behind_world(TASK, 6)[1]


def test_start_pose_follows(w6):
    p0 = BSW.start_pose(w6)
    wp = dataclasses.replace(CCP.WaypointPlan(("s0_lift",), ((0, 0, 0.03),), ("hold",)), grasp=(("same", None, 0.0),), pre_base=((ROUTE_TURN, 0.25, "tucked"),))
    wpl = CCP.planning_world(w6, wp)
    end = BR.route_end(p0, ROUTE_TURN)
    got = BSW.start_pose(wpl)
    assert np.allclose(got[:2], end[:2], atol=1e-6) and abs(math.remainder(got[2] - end[2], 2 * math.pi)) < 1e-6, (got, end)
    assert wpl.base_dpose != (0.0, 0.0, 0.0) and w6.base_dpose == (0.0, 0.0, 0.0)
    assert CCP.planning_world(w6, None) is w6
    # the compiled model carries the move: spec edit == nyu_hold base_pose edit
    from world_model.v2.backends.carry import nyu_hold as NH
    m1, _ = NH._model(w6, wpl.base_dpose)
    m2, _ = NH._model(wpl)
    b1, b2 = m1.body("base").id, m2.body("base").id
    assert np.allclose(m1.body_pos[b1], m2.body_pos[b2]) and np.allclose(m1.body_quat[b1], m2.body_quat[b2])


def test_goal_heading_fixed(w6):
    g0 = BSW.goal(w6)
    for route in (ROUTE, ROUTE_TURN, (("turn", 90.0),)):
        wpl = CCP.planning_world_route(w6, route)
        g = BSW.goal(wpl)
        assert abs(g["heading"] - g0["heading"]) < 1e-9 and np.allclose(g["goal_xy"], g0["goal_xy"]) and np.allclose(g["pre_xy"], g0["pre_xy"])


def test_sweep_load_static(w6):
    p0 = BSW.start_pose(w6)
    q = {s: np.asarray(AP.TUCKED_Q[s], float) for s in ("left", "right")}
    ride = BSW.sweep(w6, [(0, *p0)], q_hold=q, obj_off=(0.0, 0.0, 0.2), claw_frac=1.0)
    static = BSW.sweep(w6, [(0, *p0)], q_hold=q, obj_off=(0.0, 0.0, 0.2), claw_frac=1.0, load_rides=False)
    # drive the base forward INTO the crate: the riding load is not an obstacle, the static one is
    ob = BSW.object_box(w6)
    d = ob["xy"][0] - p0[0] - ob["half"][0]                            # x distance from the base centre to the crate near face (robot faces +x)
    poses = [(0, *p0), (1, p0[0] + d + 0.1, p0[1], p0[2])]
    r_static = BSW.sweep(w6, poses, q_hold=q, claw_frac=1.0, load_rides=False)
    assert r_static["min_dist"] < 0.005 and r_static["worst"]["group"] == "robot", r_static["worst"]
    ep = BSW._episode(w6)
    import mujoco
    load_geoms = {ep.m.geom(g).name or (ep.m.body(ep.m.geom_bodyid[g]).name + "/geom") for g in range(ep.m.ngeom) if ep.m.body(ep.m.geom_bodyid[g]).name in ("obj", "contents")}
    assert r_static["worst"]["pair"][1] in load_geoms or any(n in load_geoms for n in r_static["worst"]["pair"]), (r_static["worst"], sorted(load_geoms)[:5])


def test_plan_key_has_grasp_and_pre_base(w6):
    base = CCP.WaypointPlan(("s0_lift", "s1_place"), ((0, 0, 0.03), (0, 0, -0.03)), ("set_down", "hold"), True, ((1, (("line", -0.5), ("turn", 180.0), ("line", 1.25)), 0.25),))
    assert "grasp" not in base.key_data() and "pre_base" not in base.key_data()
    g = dataclasses.replace(base, grasp=(("same", None, 0.0),))
    p = dataclasses.replace(g, pre_base=((ROUTE, 0.25, "pregrasp"),))
    p2 = dataclasses.replace(p, pre_base=((ROUTE, 0.25, "tucked"),))
    keys = {json_key(x) for x in (base, g, p, p2)}
    assert len(keys) == 4
    assert g.key_data()["grasp"] == [["same", None, 0.0]] and p.key_data()["pre_base"] == [[[["line", 0.05]], "pregrasp"]]
    assert p.key_data(level=True)["pre_base"][0][-1] == 0.25
    assert CCP.WaypointPlan.from_data(p.key_data(level=True)) == p
    with pytest.raises(ValueError):
        dataclasses.replace(base, pre_base=((ROUTE, 0.25, "tucked"),))                     # a pre-grasp move needs the grasp
    # PlanInputs.key also moves with the planning world (base_dpose) and the hold pose
    wpl = CCP.planning_world_route(w6, ROUTE)
    assert wpl.base_dpose[0] == pytest.approx(0.05) and abs(wpl.base_dpose[2]) < 1e-6


def json_key(wp):
    import json
    return json.dumps(wp.key_data(), sort_keys=True)


def _plan_dict(w, pre_route, arms="pregrasp"):
    """the proposer's plan for world `w`: pre-grasp base_move(pre_route, arms) -> grasp -> lift -> base_move (the planner's own route for the base at the pre-route end) -> insert -> place -> release."""
    from world_model.v2.proposer import mock as MK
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
    return dict(failure_modes=MK.fixture_plan_v3(TASK)["failure_modes"], probes=[dict(skill="weigh")], steps=steps,
                recoveries={str(i): [dict(skill="hold", args={})] for i in range(6 if pre_route is not None else 5)}, fallback=[dict(skill="let_go", args={})])


def _compile(w, pre_route, arms="pregrasp", build=True):
    from world_model.v2.proposer import schema as S
    from world_model.v2.proposer import compile as PC
    tp = S.validate(_plan_dict(w, pre_route, arms), TASK, ("counter", "bookcase_l1"))
    return PC.compile_plan(tp, TASK, world=w, cmd=0.25, cmd_pre=0.25, build=build)


NET_ZERO = (("line", -0.05), ("line", 0.05))        # the mock `pregrasp` variant's route: the base ends where it started


def _plan_segments(w, wp):
    from world_model.v2.core.types import SkillCall
    inp = CCP.inputs_for_world(TASK, w, wp)
    return inp, CCP.ClosedChainPlanner().plan(None, SkillCall("plan", {"task": TASK, "a_plan": 0.5}), inputs=inp)


def test_B_world_compiles_with_pregrasp():
    """world 2 of box_bookcase (default grasp reachable) compiles a grasp-step plan with the approach clearance check ON: (1) without a pre-grasp base_move, (2) with a pre-grasp base_move
    that nets to zero (arms tucked), and the planner emits approach -> grasp -> carry segments.  The approach found by the planner (approach.py): axis yaw+15, claw opening 0.6, travel by RRT-Connect
    (the straight joint line goes through the counter, -45 mm; the via route has no chain from the tucked pose).  arms=pregrasp also compiles (base_route.check_pre takes the approach's claw opening).
    The base-move worlds: none of the cells scanned compiles (test_B_world6_pregrasp_refused_with_reason asserts the refusal and its evidence)."""
    from world_model.v2.proposer import schema as S
    w2 = SM.behind_world(TASK, 2)[1]
    cp0 = _compile(w2, None)                                                            # build=True: the planner runs the approach check (geometry_for)
    assert cp0.wp.grasp == (("same", None, 0.0),) and not cp0.wp.pre_base and cp0.steps[0]["name"].endswith("grasp")
    cp = _compile(w2, NET_ZERO, "tucked")
    assert cp.wp.grasp == (("same", None, 0.0),) and cp.wp.pre_base[0][2] == "tucked" and cp.wp.pre_base[0][1] == 0.25
    assert [s["name"] for s in cp.steps][:2] == ["s0_pre_base_move", "s1_grasp"]
    inp, plan = _plan_segments(w2, cp.wp)
    modes = [s.mode for s in plan.segments]
    assert modes[:2] == ["approach", "grasp"] and modes[2].endswith("lift") and len(modes) > 3
    assert [p[0] for p in plan.segments[0].meta["phases"]] == ["base_move"]                       # arms=tucked: the arms stay at TUCKED_Q during the drive
    ph = [p[0] for p in plan.segments[1].meta["phases"]]
    assert ph[-3:] == ["claw", "weld", "hold"] and set(ph[:-3]) == {"jpath"} and len(ph) in (4, 5), ph   # travel -> pre-grasp, pre-grasp -> hold, close, weld
    t = [(s.t0, s.t1) for s in plan.segments]
    assert all(abs(t[i][1] - t[i + 1][0]) < 1e-9 for i in range(len(t) - 1))
    ap = AP.approach_for(inp)
    assert plan.segments[1].meta["q_pre"] is ap.q_pre and ap.info["clearance"]["final"]["ok"]
    # arms=pregrasp: base_route.check_pre now sweeps with the approach's claw opening (0.6; with the old 1.0 the lower jaw was in the counter, -16 mm, base_sweep_pre)
    cpp = _compile(w2, NET_ZERO, "pregrasp")
    inp2, plan2 = _plan_segments(w2, cpp.wp)
    assert [p[0] for p in plan2.segments[0].meta["phases"]][:1] == ["jpath"] and plan2.segments[0].meta["claw_open"] == ap.claw_open == plan2.segments[1].meta["claw_open"]
    assert CCP.geometry_for(inp2).info["pre_base"]["claw_frac"] == ap.claw_open


def test_B_world6_pregrasp_refused_with_reason(w6):
    """world 6 (default grasp unreachable), base moved to a passing grid cell of the grasp-alternatives table: the grasp is solvable there but the approach planner finds no clear approach (every axis
    candidate either has no in-limit 0.05 m chain or touches the tab / counter in the final leg, see the scan table) -> PlanRejected (planner, reason approach_*), with the refusal evidence, not a crash.
    FINDING: none of the 15 base-move worlds compiled at the smallest passing cell of the table (scan in the report); this refusal is the asserted outcome."""
    from world_model.v2.proposer import schema as S
    p0 = BSW.start_pose(w6)
    route = BR.continuation_route(p0, (p0[0] + CELL[0], p0[1] + CELL[1], p0[2] + math.radians(CELL[2])))
    with pytest.raises(S.PlanRejected) as e:
        _compile(w6, route)
    assert e.value.stage == "planner" and any(("reason=approach" in r or "reason=base_sweep_pre" in r) for r in e.value.reasons), e.value.reasons   # 11-20 standoff list: the approach may now compile at 0.035/0.02 m and the drive sweep refuses instead
    wpl = CCP.planning_world_route(w6, route)
    wp = dataclasses.replace(CCP.WaypointPlan(("s0_lift",), ((0, 0, 0.03),), ("hold",)), grasp=(("same", None, 0.0),), pre_base=((route, 0.25, "tucked"),))
    inp = CCP.inputs_for_world(TASK, w6, wp)
    with pytest.raises(CCP.PlanRefused) as e2:
        AP.plan_approach(inp, AP.tucked_q(), AP.STANDOFF_M)
    assert e2.value.info["reason"] in ("approach_clearance", "approach_standoff") and e2.value.info["tried"], e2.value.info
    assert all(t["axis"] in AP.AXES for t in e2.value.info["tried"])


def test_tucked_pose_clear_at_start():
    from world_model.v2.robots.nero_arm import clearance as CL
    for i in range(N_TUCK):
        w = SM.behind_world(TASK, i)[1]
        p0 = BSW.start_pose(w)
        r = BSW.sweep(w, [(0, *p0)], q_hold={s: np.asarray(AP.TUCKED_Q[s], float) for s in ("left", "right")}, claw_frac=1.0, load_rides=False)
        assert r["min_dist"] >= CL.CLEARANCE_MIN, (i, r["worst"])
    # claws inside the footprint (MODEL: wheel-module bounding box)
    import mujoco
    from world_model.v2.backends.scenes import base_scene as BS
    m = BS.compose(SM.behind_world(TASK, 0)[1])
    d = mujoco.MjData(m)
    for s in ("left", "right"):
        for j, q in enumerate(AP.TUCKED_Q[s]):
            d.qpos[m.jnt_qposadr[m.joint(f"{s}_arm_joint{j + 1}").id]] = q
    mujoco.mj_kinematics(m, d)
    for b in range(m.nbody):
        nm = m.body(b).name or ""
        if nm.startswith(("left_arm", "right_arm")) and ("gripper" in nm or "finger" in nm):
            x, y = d.xpos[b][:2]
            assert -0.156 <= x <= 0.156 and -0.416 <= y <= -0.003, (nm, x, y)


# ---- approach planner (approach.py): final leg vs the object, RRT determinism, recorded methods -------------------------------------------------
@pytest.fixture(scope="module")
def w2_inp():
    w2 = SM.behind_world(TASK, 2)[1]
    wp = dataclasses.replace(CCP.WaypointPlan(("s0_lift",), ((0, 0, 0.03),), ("hold",)), grasp=(("same", None, 0.0),))
    return w2, CCP.inputs_for_world(TASK, w2, wp)


def test_final_leg_checks_object(w2_inp, monkeypatch):
    """a pre-grasp pose DEEPER than the hold along the approach axis (the final leg then pushes the open jaws through the crate) is refused: the final leg checks robot vs OBJECT (it used to
    exempt every robot-vs-object pair).  The refusal names an object geom."""
    w2, inp = w2_inp
    be = BSW
    ep = be._episode(w2)
    obj_geoms = {ep.m.geom(g).name or (ep.m.body(ep.m.geom_bodyid[g]).name + "/geom") for g in range(ep.m.ngeom) if ep.m.body(ep.m.geom_bodyid[g]).name in ("obj", "contents")}
    real = AP.pre_grasp_q
    depth = 0.03

    def through_crate(inp_, standoff_m=AP.STANDOFF_M, axis="claw_z"):
        qp, ch = {}, {}
        for s in ("left", "right"):
            d = AP.approach_dir(inp_, s, "claw_z")
            n = max(3, int(math.ceil(depth / CCP.DS - 1e-9)))
            offs = np.array([d * depth * f for f in np.linspace(0.0, 1.0, n + 1)])      # +d: deeper than the hold
            psis = CCP._psi_grid(inp_.arms[s], inp_.q0[s])[0]
            c = CCP._dp_chain(inp_.arms[s], inp_.T0[s], offs, inp_.q0[s], psis)
            ch[s] = c["q"][::-1].copy()
            qp[s] = ch[s][0]
        return qp, ch

    monkeypatch.setattr(AP, "AXES", ("claw_z",))
    monkeypatch.setattr(AP, "pre_grasp_q", through_crate)
    with pytest.raises(CCP.PlanRefused) as e:
        AP.plan_approach(inp, AP.tucked_q(), AP.STANDOFF_M)
    assert e.value.info["reason"] == "approach_clearance" and e.value.info["leg"] == "final", e.value.info
    tried = [t for t in e.value.info["tried"] if t["stage"] == "final"]
    assert tried and any(t["pair"] and (t["pair"][1] in obj_geoms or t["pair"][0] in obj_geoms) and t["min_dist_m"] < 0.0 for t in tried), [(t["claw_open"], t["pair"], t["min_dist_m"]) for t in tried]
    assert AP.pre_grasp_q is through_crate and real is not through_crate


def test_rrt_deterministic(w2_inp):
    """the RRT-Connect travel leg: same input -> the same path (fixed seed), and the path is clear.  tucked pose -> the pre-grasp pose the planner chose for world 2 (axis, claw opening of
    approach_for; the straight joint line is -45 mm in the counter, the via route has no chain)."""
    w2, inp = w2_inp
    ap = AP.approach_for(inp)
    qh = {s: np.asarray(ap.q_pre[s], float) for s in ("left", "right")}
    f = ap.claw_open
    paths = []
    for _ in range(2):
        chk = AP._Check(inp, BSW, BSW.CLEARANCE_MIN, AP.tucked_q())
        Q, info = AP._rrt(chk, inp, AP.tucked_q(), qh, f)
        paths.append((Q, info))
    for s in ("left", "right"):
        assert np.array_equal(paths[0][0][s], paths[1][0][s])
    assert paths[0][1]["waypoints"] == paths[1][1]["waypoints"] and paths[0][1]["seed"] == AP.RRT_SEED
    chk = AP._Check(inp, BSW, BSW.CLEARANCE_MIN, AP.tucked_q())
    r = chk.path(paths[0][0], f, "rrt")
    assert r["ok"], r
    lim = {s: (inp.arms[s].lo, inp.arms[s].hi) for s in ("left", "right")}
    assert all((paths[0][0][s] >= lim[s][0] - 1e-9).all() and (paths[0][0][s] <= lim[s][1] + 1e-9).all() for s in ("left", "right"))
    assert np.allclose(paths[0][0]["left"][0], AP.TUCKED_Q["left"]) and np.allclose(paths[0][0]["right"][-1], qh["right"])


def test_methods_recorded(w2_inp):
    """Approach.method / info record the axis, the travel method and the claw opening; the search record (info["tried"]) lists every (axis, opening) final-leg try and every travel try."""
    w2, inp = w2_inp
    ap = AP.approach_for(inp)
    m = ap.method
    assert m["axis"] in AP.AXES and m["travel"] in ("none", "joint_line", "via", "rrt") and (m["claw_open"] in AP.OPEN_FRACS or m["claw_open_label"] == "hold") and ap.claw_open == m["claw_open"]
    assert ap.info["method"] == m and m["standoff_m"] == AP.STANDOFF_M
    tried = ap.info["tried"]
    assert {t["stage"] for t in tried} >= {"ik_chain", "final", "travel"} or {t["stage"] for t in tried} >= {"final", "travel"}
    assert sum(1 for t in tried if t["stage"] == "final") >= len(AP.OPEN_FRACS)                    # at least the first axis was tried at every opening
    assert any(t["stage"] == "travel" and t["ok"] and t["travel"] == m["travel"] for t in tried)
    assert ap.info["clearance"]["final"]["ok"] and ap.info["clearance"]["clearance_min_m"] == BSW.CLEARANCE_MIN
    # check=False: no clearance, the first axis with a chain, a joint line, claws fully open
    ap0 = AP.plan_approach(inp, AP.tucked_q(), AP.STANDOFF_M, check=False)
    assert ap0.method["travel"] == "joint_line" and ap0.method["claw_open"] == AP.CLAW_OPEN and ap0.method["axis"] in AP.AXES and "clearance" not in ap0.info


def test_grasped_tab_uses_grasp_clearance(w2_inp, monkeypatch):
    """final-leg rule (approach._Pairs): the claw of side s vs the tab it grasps needs >= nyu_gripper.GRASP_CLEARANCE_M (2 mm per side, ASSUMED user 11-03); every other pair needs CLEARANCE_MIN
    (5 mm).  Controlled distances (3 mm): claw vs its own tab passes; vs the OTHER tab and vs the crate body refused; 1 mm to its own tab refused."""
    import types
    from world_model.v2.robots.nero_arm import nyu_gripper as ng
    w2, inp = w2_inp
    P = AP._Pairs(inp)
    assert ng.GRASP_CLEARANCE_M < AP_CLR
    Lg = [g for s, g in P.grip if s == "left"][0]
    real = P.CL

    def tm(pair_geoms, dist):
        P.CL = types.SimpleNamespace(_dist=lambda m_, d_, a, b: dist if (a, b) in pair_geoms else real._DMAX)
        try:
            return P.tab_margins(AP_CLR)
        finally:
            P.CL = real
    assert tm({(Lg, P.tabs["tab_left"])}, 0.003)[0] >= 0.0                     # own tab at 3 mm: passes (>= 2 mm)
    assert tm({(Lg, P.tabs["tab_left"])}, 0.001)[0] < 0.0                      # own tab at 1 mm: refused
    assert tm({(Lg, P.tabs["tab_right"])}, 0.003)[0] < 0.0                     # the other tab at 3 mm: refused (5 mm)
    # the crate body: nyu_hold.jaw_body_min (part of the hold certificate) at 3 mm -> refused through path(); 6 mm -> passes
    Q = {s: np.asarray(inp.q0[s], float)[None, :] for s in ("left", "right")}
    P.tab_margins = lambda clr: (1e9, None, None, None)
    monkeypatch.setattr(P.NH, "jaw_body_min", lambda m, d, obj_body="obj": (0.003, ("left_arm_finger2_col4", "box_wall_n")))
    fh = AP.hold_open_frac(inp)                                                   # the hold's jaw state: the certificate itself is clear there
    r = P.path(Q, [0], fh, AP_CLR)
    assert r[0] < 0.0 and r[2] == ["left_arm_finger2_col4", "box_wall_n"]
    monkeypatch.setattr(P.NH, "jaw_body_min", lambda m, d, obj_body="obj": (0.006, ("left_arm_finger2_col4", "box_wall_n")))
    assert P.path(Q, [0], fh, AP_CLR)[0] >= 0.0


AP_CLR = BSW.CLEARANCE_MIN


def test_hold_opening_ends_at_hold_geometry(w2_inp, monkeypatch):
    """the LAST opening candidate is the hold's own jaw state: (1) AP.hold_open_frac gives the same jaw joint state as nyu_hold.set_grip at the hold (nut + both jaws, both sides); (2) with it the
    final leg ends exactly at the solved hold pose q0 (claws in that state), the method is labelled "hold", and the own-tab threshold is the realized hold gap (<= GRASP_CLEARANCE_M)."""
    import mujoco
    from world_model.v2.backends.carry import nyu_hold as NH
    from world_model.v2.robots.nero_arm import nyu_gripper as ng
    from world_model.v2.robots.nero_arm import gripper as G
    w2, inp = w2_inp
    f = AP.hold_open_frac(inp)
    m = inp.m
    d1, d2 = mujoco.MjData(m), mujoco.MjData(m)
    NH.set_grip(m, d1, world=inp.world)
    for s in ("left", "right"):
        G.set_opening(m, d2, s, f)
        for nm in (f"{s}_arm_gripper_nut", f"{s}_arm_gripper_joint1", f"{s}_arm_gripper_joint2"):
            a = m.jnt_qposadr[m.joint(nm).id]
            assert d1.qpos[a] == pytest.approx(d2.qpos[a], abs=1e-9), nm
    assert f == pytest.approx(NH.hold_finger_frac(), abs=0.05) and f < min(AP.OPEN_FRACS)
    monkeypatch.setattr(AP, "OPEN_FRACS", ())
    monkeypatch.setattr(AP, "AXES", ("yaw+15",))
    ap = AP.plan_approach(inp, AP.tucked_q(), AP.STANDOFF_M)
    assert ap.method["claw_open_label"] == "hold" and ap.claw_open == pytest.approx(f)
    for s in ("left", "right"):
        assert np.allclose(ap.final.q[s][-1], inp.q0[s], atol=1e-6) and np.allclose(ap.q_hold[s], inp.q0[s])
    fin = ap.info["clearance"]["final"]
    assert fin["ok"] and fin["threshold_m"] <= ng.GRASP_CLEARANCE_M + 1e-12


def test_sweep_without_pair_fails_closed(w2_inp):
    """a backend sweep that reports a too-small distance WITHOUT a geom pair (worst has no 'pair'; was a KeyError on world 48) is not accepted as clear; a far result without a pair is clear."""
    w2, inp = w2_inp

    class Be:
        CLEARANCE_MIN = 0.005
        d = 0.001

        def start_pose(self, world):
            return (0.0, 0.0, 0.0)

        def sweep(self, world, poses, **kw):
            return dict(min_dist=self.d, worst=dict(dist=self.d), by_segment={}, ok=False)
    be = Be()
    chk = AP._Check(inp, be, 0.005, AP.tucked_q())
    Q = AP._linear_leg(AP.tucked_q(), AP.tucked_q())
    chk._self = type("S", (), {"min_dist": lambda self, *a: (1.0, None)})()
    r = chk.path(Q, 1.0, "x")
    assert not r["ok"] and r["pair"] == ["?", "?"] and "without naming" in r["reason"]
    be.d = 0.1
    r = chk.path(Q, 1.0, "x")
    assert r["ok"] and r["pair"] == ["-", "-"]


@pytest.mark.parametrize("wi", [2, 38])
def test_final_sample_equals_hold_certificate(wi):
    """the final-leg checker and nyu_hold measure ONE geometry: at the last sample of the final leg (the hold pose, the hold's jaw state) the clearance of _Pairs equals nyu_hold._pose_clear on the
    same scene (same min pair, |diff| < 1e-6 m), and it is >= the hold_report clearance (that one is the min over the hold AND the lift pose)."""
    from world_model.v2.backends.carry import nyu_hold as NH
    w = SM.behind_world(TASK, wi)[1]
    wp = dataclasses.replace(CCP.WaypointPlan(("s0_lift",), ((0, 0, 0.03),), ("hold",)), grasp=(("same", None, 0.0),))
    inp = CCP.inputs_for_world(TASK, w, wp)
    P = AP._Pairs(inp)
    f = AP.hold_open_frac(inp)
    Q = {s: np.asarray(inp.q0[s], float)[None, :] for s in ("left", "right")}
    mg, dist, pair, thr = P.path(Q, [0], f, BSW.CLEARANCE_MIN)
    # nyu_hold on its own scene, its own jaw state (set_grip), its own call
    m, d = NH._model(w)
    NH.set_grip(m, d, world=w)
    ik = {s: NH.ArmIK(m, s) for s in ("left", "right")}
    rep = NH._pose_clear(m, d, ik, {s: np.asarray(inp.q0[s], float) for s in ("left", "right")})
    v, cat, pr = NH._min_cat(rep)
    rep2 = P._kin(Q, 0, f)
    v2, cat2, pr2 = NH._min_cat(rep2)
    assert abs(v - v2) < 1e-6 and cat == cat2 and list(pr) == list(pr2), (v, cat, pr, v2, cat2, pr2)
    assert v >= BSW.CLEARANCE_MIN - 1e-9                                       # the certificate itself
    hr = NH.hold_report(w)
    assert hr["ok"] and hr["clear_min_m"] <= v + 1e-6, (hr["clear_min_m"], v)


def _approach_world29(cell):
    w = SM.behind_world(TASK, 29)[1]
    p0 = BSW.start_pose(w)
    route = BR.continuation_route(p0, (p0[0] + cell[0], p0[1] + cell[1], p0[2] + math.radians(cell[2])))
    wp = dataclasses.replace(CCP.WaypointPlan(("s0_lift",), ((0, 0, 0.03),), ("hold",)), grasp=(("same", None, 0.0),), pre_base=((route, 0.25, "tucked"),))
    return CCP.inputs_for_world(TASK, w, wp)


def test_standoff_list_longest_that_clears_world2(w2_inp):
    w2_inp = w2_inp[1]
    """STANDOFF_LIST_M = (0.05, 0.035, 0.02) (ASSUMED, user 11-20); world 2 clears at the first (longest), so the result is the single-standoff result and is recorded."""
    assert AP.STANDOFF_LIST_M == (0.05, 0.035, 0.02) and AP.STANDOFF_M == AP.STANDOFF_LIST_M[0]
    ap = AP.approach_for(w2_inp)
    assert ap.standoff_m == 0.05 and ap.info["standoff_m"] == 0.05 and ap.method["standoff_m"] == 0.05


def test_standoff_list_tried_in_order_world29():
    """world 29, base cell (0, 0.05, -10 deg): 0.05 m is refused, the list falls through and compiles at 0.035 m (scan 11-20; the recorded value).  Cell (0, 0.05, -15): all three are refused and the
    refusal carries the three tries in order, each with its reason / min distance."""
    ap = AP.plan_approach_list(_approach_world29((0.0, 0.05, -10.0)), AP.tucked_q())
    assert ap.standoff_m == 0.035
    inp = _approach_world29((0.0, 0.05, -15.0))
    with pytest.raises(CCP.PlanRefused) as e:
        AP.plan_approach_list(inp, AP.tucked_q())
    tr = e.value.info["standoffs_tried"]
    assert [t["standoff_m"] for t in tr] == [0.05, 0.035, 0.02] and all(t["reason"] == "approach_clearance" for t in tr)
    assert e.value.info["reason"] == "approach_clearance" and "0.05" in str(e.value) and "0.02" in str(e.value)


# 11-21: the carry compile reads the measured `loaded:<task>/<cmd:g>` key of the END card (base_route.carry_tracking_margin); none is measured yet for this task.  SYNTHETIC TEST FIXTURE card
# (stack/tests/synthetic_card.py: margin 0, tagged SYNTHETIC) so this file tests its own logic; it asserts no production card value.  No production fallback.
from world_model.v2.stack.tests.synthetic_card import synthetic_loaded_card_module  # noqa: E402,F401


@pytest.fixture(scope="module", autouse=True)
def _synthetic_loaded_card(synthetic_loaded_card_module):
    return synthetic_loaded_card_module


# 11-21: the MEASURED arm-track card makes world 2's approach refuse (pinned in test_arm_track_margin.py); this file is plumbing, so it runs on a SYNTHETIC TEST FIXTURE arm-track card (margin 0), asserting no production card value.
from world_model.v2.stack.tests.synthetic_card import synthetic_arm_track_card_module  # noqa: E402,F401


@pytest.fixture(scope="module", autouse=True)
def _synthetic_arm_track_card(synthetic_arm_track_card_module):
    return synthetic_arm_track_card_module
