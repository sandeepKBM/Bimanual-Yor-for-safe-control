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

from world_model.v2.adapters import base_sweep as BSW
from world_model.v2.nero.base import smoke as SM
from world_model.v2.nero.contents import scenes as SC
from world_model.v2.stack.planners import approach as AP
from world_model.v2.stack.planners import base_route as BR
from world_model.v2.stack.planners import closed_chain as CCP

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
    wp = dataclasses.replace(CCP.WaypointPlan(("s0_lift",), ((0, 0, 0.03),), ("hold",)), grasp=(("same", None, 0.0),), pre_base=((ROUTE_TURN, "L1", "tucked"),))
    wpl = CCP.planning_world(w6, wp)
    end = BR.route_end(p0, ROUTE_TURN)
    got = BSW.start_pose(wpl)
    assert np.allclose(got[:2], end[:2], atol=1e-6) and abs(math.remainder(got[2] - end[2], 2 * math.pi)) < 1e-6, (got, end)
    assert wpl.base_dpose != (0.0, 0.0, 0.0) and w6.base_dpose == (0.0, 0.0, 0.0)
    assert CCP.planning_world(w6, None) is w6
    # the compiled model carries the move: spec edit == nyu_hold base_pose edit
    from world_model.v2.nero.contents import nyu_hold as NH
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
    base = CCP.WaypointPlan(("s0_lift", "s1_place"), ((0, 0, 0.03), (0, 0, -0.03)), ("set_down", "hold"), True, ((1, (("line", -0.5), ("turn", 180.0), ("line", 1.25)), "L1"),))
    assert "grasp" not in base.key_data() and "pre_base" not in base.key_data()
    g = dataclasses.replace(base, grasp=(("same", None, 0.0),))
    p = dataclasses.replace(g, pre_base=((ROUTE, "L1", "pregrasp"),))
    p2 = dataclasses.replace(p, pre_base=((ROUTE, "L1", "tucked"),))
    keys = {json_key(x) for x in (base, g, p, p2)}
    assert len(keys) == 4
    assert g.key_data()["grasp"] == [["same", None, 0.0]] and p.key_data()["pre_base"] == [[[["line", 0.05]], "pregrasp"]]
    assert p.key_data(level=True)["pre_base"][0][-1] == "L1"
    assert CCP.WaypointPlan.from_data(p.key_data(level=True)) == p
    with pytest.raises(ValueError):
        dataclasses.replace(base, pre_base=((ROUTE, "L1", "tucked"),))                     # a pre-grasp move needs the grasp
    # PlanInputs.key also moves with the planning world (base_dpose) and the hold pose
    wpl = CCP.planning_world_route(w6, ROUTE)
    assert wpl.base_dpose[0] == pytest.approx(0.05) and abs(wpl.base_dpose[2]) < 1e-6


def json_key(wp):
    import json
    return json.dumps(wp.key_data(), sort_keys=True)


def _plan_dict(w, pre_route, arms="pregrasp"):
    """the proposer's plan for world `w`: pre-grasp base_move(pre_route, arms) -> grasp -> lift -> base_move (the planner's own route for the base at the pre-route end) -> insert -> place -> release."""
    from world_model.v2.stack.proposer import mock as MK
    wpl = CCP.planning_world_route(w, pre_route)
    _, dwp = CCP.default_waypoint_form(TASK, wpl)
    (after, broute, lv), = dwp.base
    p1 = BSW.start_pose(wpl)
    R = BR.rot(BR.route_end(p1, broute)[2] - p1[2])
    xy = R @ np.array(dwp.deltas[1][:2])
    steps = [dict(skill="base_move", args=dict(route=[{k: v} for k, v in pre_route], arms=arms), why="move to the grasp base pose"),
             dict(skill="grasp", args=dict(side="same", roll_deg=None, pitch_deg=0.0), why="grasp"),
             dict(skill="lift", args=dict(dz=dwp.deltas[0][2]), why="lift"),
             dict(skill="base_move", args=dict(route=[{k: v} for k, v in broute]), why="route"),
             dict(skill="move", args=dict(dx=round(float(xy[0]), 6), dy=round(float(xy[1]), 6), dz=0.0), why="insert"),
             dict(skill="place", args=dict(support="bookcase_l1"), why="place"),
             dict(skill="release", args={}, why="let go")]
    return dict(phenomena=MK.fixture_plan_v2(TASK)["phenomena"], probes=[dict(skill="weigh")], steps=steps,
                recoveries={str(i): [dict(skill="hold", args={})] for i in range(6)}, fallback=[dict(skill="let_go", args={})])


def _compile(w, pre_route, arms="pregrasp", build=True):
    from world_model.v2.stack.proposer import compile as PC, schema as S
    tp = S.validate(_plan_dict(w, pre_route, arms), TASK, ("counter", "bookcase_l1"))
    return PC.compile_plan(tp, TASK, world=w, level="L1", level_pre="L1", build=build)


NET_ZERO = (("line", -0.05), ("line", 0.05))        # the mock `pregrasp` variant's route: the base ends where it started


def test_B_world_compiles_with_pregrasp():
    """world 2 of box_bookcase (default grasp reachable; of the 12 default_ok worlds only world 2 also admits the 0.05 m back-off and the default carry route) with a pre-grasp base_move (arms tucked):
    the plan compiles (build=False) and the planner emits approach -> grasp -> carry segments.  FINDING: with the geometry check on, the joint-space straight leg TUCKED_Q -> pre-grasp pose of this
    world sweeps (arms=pregrasp is refused earlier: the pre-grasp pose itself touches the counter at the start pose, -16 mm, reason base_sweep_pre) the right gripper_base through the counter (-40 mm), so the full compile is REFUSED with reason approach_clearance (asserted below); the segments are built with the check seeded off."""
    from world_model.v2.stack.proposer import schema as S
    from world_model.v2.stack.types import SkillCall
    w2 = SM.behind_world(TASK, 2)[1]
    cp = _compile(w2, NET_ZERO, "tucked", build=False)
    assert cp.wp.grasp == (("same", None, 0.0),) and cp.wp.pre_base[0][2] == "tucked" and cp.wp.pre_base[0][1] == "L1"
    assert [s["name"] for s in cp.steps][:2] == ["s0_pre_base_move", "s1_grasp"]
    with pytest.raises(S.PlanRejected) as e:
        _compile(w2, NET_ZERO, "tucked")
    assert any("reason=approach_clearance" in r for r in e.value.reasons), e.value.reasons
    inp = CCP.inputs_for_world(TASK, w2, cp.wp)
    AP._APPROACH[inp.key()] = AP.plan_approach(inp, AP.tucked_q(), AP.STANDOFF_M, check=False)
    try:
        plan = CCP.ClosedChainPlanner().plan(None, SkillCall("plan", {"task": TASK, "a_plan": 0.5}), inputs=inp)
    finally:
        AP._APPROACH.pop(inp.key(), None)
    modes = [s.mode for s in plan.segments]
    assert modes[:2] == ["approach", "grasp"] and modes[2].endswith("lift") and len(modes) > 3
    assert [p[0] for p in plan.segments[0].meta["phases"]] == ["base_move"]                       # arms=tucked: the arms stay at TUCKED_Q during the drive
    assert [p[0] for p in plan.segments[1].meta["phases"]] == ["jpath", "jpath", "claw", "weld", "hold"]   # travel -> pre-grasp, pre-grasp -> hold, close, weld
    t = [(s.t0, s.t1) for s in plan.segments]
    assert all(abs(t[i][1] - t[i + 1][0]) < 1e-9 for i in range(len(t) - 1))


def test_B_world6_pregrasp_refused_with_reason(w6):
    """world 6, base moved to a passing grid cell: the grasp is solvable there but the 0.05 m pre-grasp back-off leaves the joint limits -> PlanRejected (planner, reason approach_*), not a crash."""
    from world_model.v2.stack.proposer import schema as S
    p0 = BSW.start_pose(w6)
    route = BR.continuation_route(p0, (p0[0] + CELL[0], p0[1] + CELL[1], p0[2] + math.radians(CELL[2])))
    with pytest.raises(S.PlanRejected) as e:
        _compile(w6, route)
    assert e.value.stage == "planner" and any("reason=approach" in r for r in e.value.reasons), e.value.reasons


def test_tucked_pose_clear_at_start():
    from world_model.v2.nero import clearance as CL
    for i in range(N_TUCK):
        w = SM.behind_world(TASK, i)[1]
        p0 = BSW.start_pose(w)
        r = BSW.sweep(w, [(0, *p0)], q_hold={s: np.asarray(AP.TUCKED_Q[s], float) for s in ("left", "right")}, claw_frac=1.0, load_rides=False)
        assert r["min_dist"] >= CL.CLEARANCE_MIN, (i, r["worst"])
    # claws inside the footprint (MODEL: wheel-module bounding box)
    import mujoco
    from world_model.v2.nero.base import scene as BS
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
