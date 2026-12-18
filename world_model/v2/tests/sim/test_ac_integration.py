"""Actor-critic integration with the simulation (2026-12-15).  CPU only (MUJOCO_GL=osmesa).  SIMULATION ONLY, no network, no model call (the critic is `mock:critic:fixed`).

  test_failure_record_names_resolve_in_the_renders      S1's cleaned pair names (robot link without `robot/` and `_<n>`) resolve to the same model geoms as HPP's raw names in S2's renders
  test_grasp_fields_enter_the_hpp_problem               the plan's grasp choices are in the HPP problem built by proposer/compile.build_hpp: side -> the claw-to-tab handle assignment, roll_deg -> the jaw sign, the pre-grasp route end
                                                        -> the centre of the grasp base draws; pitch_deg and the lift dz are not; the HPP cache key changes with each; a G0..G2 failure names those fields
  test_shelf_seed0_end_to_end                           the saved shelf seed-0 problem: its saved HPP refusal (G1 no_path) -> typed record -> failure renders -> reach map -> mock critic -> validated advice -> the actor's
                                                        re-ask carries both; needs the box_shelf task (commit 88c9471b) and the saved problem + refusal, else skipped
PYTHONPATH=. python -m pytest -q -s world_model/v2/tests/sim/test_ac_integration.py"""
import copy
import importlib
import json
import math
import os
import pathlib
import time
import types

import pytest

from world_model.v2.backends import contents_specs as CS
from world_model.v2.backends import failure_record as FR
from world_model.v2.backends import geom_world as GW
from world_model.v2.backends.scenes import base_scene as BS
from world_model.v2.core.types import PlanRefused
from world_model.v2.perception.carry import failure_views as FV
from world_model.v2.proposer import schema as S

SHELF_PROBLEM = pathlib.Path("/data/local/ss5772/box_stand_work/tilt_gate3/s0/problem.json")
SHELF_REFUSAL = pathlib.Path("/data/local/ss5772/box_stand_work/ac_int/shelf_s0_refusal/solution.json")      # the saved refusal of that problem (see the test)


@pytest.fixture(scope="module")
def gw():
    from world_model.v2.tests.sim.test_hpp_scene import _truth_set
    w = CS.build_world("box_stand")
    m = BS.build_spec(w, **BS.build_kw("box_stand")).compile()
    return GW.GeomWorld(_truth_set(m, w), "box_stand", base_world=w)


def test_failure_record_names_resolve_in_the_renders(gw, tmp_path):
    raw = [["robot/left_arm_link5_0", "env/counter_part3_0", -0.003], ["robot/right_arm_gripper_base_0", "env/counter_part1_0", 0.002]]
    cleaned = FR._pairs(raw)
    assert cleaned == [["left_arm_link5", "env/counter_part3", -0.003], ["right_arm_gripper_base", "env/counter_part1", 0.002]]
    plan = dict(steps=[])
    a_raw = FV.analyse_failure("box_stand", gw, dict(evidence=dict(colliding_pairs=dict(value=raw, unit="m", tag="MODEL"))), plan)
    a_clean = FV.analyse_failure("box_stand", gw, dict(evidence=dict(colliding_pairs=dict(value=cleaned, unit="m", tag="MODEL"))), plan)
    assert a_raw["unresolved"] == [] and a_clean["unresolved"] == []
    assert a_raw["hit"] == a_clean["hit"] and a_clean["hit"]["red"]


def _capture_problem(gw, reply, tmp_path, tag):
    """compile `reply` through proposer/compile.build_hpp with the HPP solve replaced by a stop: -> (the problem.json dict, its path, the opts proposer/compile handed to planners/select.plan_with without the world,
    repr of the goal).  The problem is the real one (hpp_problem.build_problem on the plan's grasp choices); only the solve is cut."""
    from world_model.v2.backends import base_route as BR
    from world_model.v2.core import base_box as BX
    from world_model.v2.planners import hpp_planner as HPL
    from world_model.v2.planners import select as SEL
    from world_model.v2.proposer import compile as PC
    cap, seen = [], []
    real_plan_with = SEL.plan_with

    def spy(task, goals, opts=None, **k):
        seen.append((repr(goals[0]), {kk: v for kk, v in opts.items() if kk not in ("world", "out_dir")}))
        return real_plan_with(task, goals, opts=opts, **k)

    def stop(pj, *a, **k):
        cap.append(pj)
        raise PlanRefused("stop", reason="hpp_error")
    orig_run, orig_pw = HPL.run, SEL.plan_with
    HPL.run, SEL.plan_with = stop, spy
    try:
        d = S.validate_reply(json.dumps(reply), "box_stand", ("counter", "counter2")).to_dict()
        d.update(task="box_stand", plan_id=S.plan_id(d))
        with BR.use_backend(importlib.import_module("world_model.v2.backends.geom_world")):
            try:
                PC.compile_plan(d, "box_stand", world=gw, cmd=BX.ROUTE_CMD, cmd_pre=BX.ROUTE_CMD, hpp=dict(out_dir=str(tmp_path / tag)))
            except S.PlanRejected as e:
                if not cap:
                    raise AssertionError(f"the plan was rejected before the HPP problem was built: {e}")
    finally:
        HPL.run, SEL.plan_with = orig_run, orig_pw
    assert len(cap) == 1 and len(seen) == 1
    return json.loads(pathlib.Path(cap[0]).read_text()), cap[0], seen[0][1], seen[0][0]


def test_grasp_fields_enter_the_hpp_problem(gw, tmp_path):
    """the plan's grasp choices are in the HPP problem (actor-critic 2026-12-15): side -> which claw takes which tab handle, roll_deg -> the jaw sign, the pre-grasp route end -> the centre of the grasp base draws
    (the region = hpp_problem.GRASP_BASE_REGION around it, recorded).  The tilt is not a plan field (the schema refuses pitch_deg) and the lift dz stays outside it.  A plan that states none of them gives the problem as before."""
    from world_model.v2.planners import hpp_planner as HPL
    from world_model.v2.proposer import mock as MK
    reply = MK.fixture_plan_v3("box_stand", "fixture", "counter2")
    P0, pj0, o0, g0 = _capture_problem(gw, reply, tmp_path, "base")
    assert "plan" not in P0["grasp"] and "grasp_plan" not in o0 and P0["grasp"]["tabs"] == {"left": "crate/obj_6", "right": "crate/obj_7"}
    # pitch is not a plan field (the tilt is solved by HPP): the schema refuses it; the lift dz is a carry step, not in the problem
    from world_model.v2.proposer.schema import PlanRejected
    v = copy.deepcopy(reply)
    v["steps"][0]["args"].update(pitch_deg=10.0)
    with pytest.raises(PlanRejected, match="pitch_deg"):
        _capture_problem(gw, v, tmp_path, "pitch")
    v = copy.deepcopy(reply)
    v["steps"][1]["args"]["dz"] = 0.08
    P1, pj1, o1, g1 = _capture_problem(gw, v, tmp_path, "dz")
    assert (o1, g1) == (o0, g0) and HPL.content_key(pj1) == HPL.content_key(pj0)
    # side: a different handle assignment (the plan differs ONLY in side)
    v = copy.deepcopy(reply)
    v["steps"][0]["args"].update(side="swap")
    P2, pj2, o2, g2 = _capture_problem(gw, v, tmp_path, "swap")
    assert o2["grasp_plan"] == dict(base_pose=None, side="swap", roll_deg=None) and g2 == g0
    assert P2["grasp"]["tabs"] == {"left": "crate/obj_7", "right": "crate/obj_6"} != P0["grasp"]["tabs"] and P2["grasp"]["plan"]["assign"] == {"left": "right", "right": "left"}
    assert HPL.content_key(pj2) != HPL.content_key(pj0)
    # roll: the jaw sign (a different handle frame, the same tab)
    v = copy.deepcopy(reply)
    v["steps"][0]["args"].update(roll_deg=0)
    P3, pj3, o3, g3 = _capture_problem(gw, v, tmp_path, "roll")
    assert o3["grasp_plan"]["roll_deg"] == 0 and P3["grasp"]["tabs"] == P0["grasp"]["tabs"] and P3["grasp"]["plan"]["roll_deg"] == 0 and HPL.content_key(pj3) not in (HPL.content_key(pj0), HPL.content_key(pj2))
    # base pose: the pre-grasp route end is the centre of the draws (the plan differs ONLY in that route)
    ends = []
    for tag, line in (("pre_a", 0.01), ("pre_b", -0.01)):
        v = MK.fixture_plan_v3("box_stand", "pregrasp", "counter2")
        v["steps"][0]["args"].update(route=[dict(line=line)], arms="tucked")
        P, pj, o, g = _capture_problem(gw, v, tmp_path, tag)
        bp = o["grasp_plan"]["base_pose"]
        assert P["grasp"]["plan"]["base_pose"] == bp and P["grasp"]["base_guesses"][0] == bp and len(P["grasp"]["base_guesses"]) == 60 and P["grasp"]["plan"]["base_region"]["dx_m"] == [-0.15, 0.15]
        assert abs(bp[0] - P0["start_base_pose"][0]) > 0.005 and P["grasp"]["base_guesses"] != P0["grasp"]["base_guesses"]
        ends.append((bp, HPL.content_key(pj)))
    assert ends[0][0] != ends[1][0] and ends[0][1] != ends[1][1]
    rec = FR.record_from(dict(stage="planner", reasons=["hpp: no_path in G1: time out", "reason=hpp_no_path", "part=G1"]), reply, gw, "box_stand")
    assert rec["part"] == "G1" and rec["plan_field"] == ["steps[0].args.side", "steps[0].args.roll_deg"]


def shelf_gw():
    """a GeomWorld standing in for the measured set of the shelf scene (S0 is not built): the truth boxes with a 2 mm error, EXCEPT the start support: the scene's `counter` geom is the whole shelving unit
    (top 1.29 m: a point world on it puts the crate 0.83 m above the board it rests on, which no arm reaches), so its reading is the BOARD the crate stands on (the base world's counter box, top 0.465 m,
    the crate pose of the saved HPP problem).  MODEL stand-in; the live set measures the board itself."""
    import mujoco
    from world_model.v2.core import geometry as G
    from world_model.v2.perception.carry import geom_probe as GP
    w = CS.build_world("box_shelf")
    m = BS.build_spec(w, **BS.build_kw("box_shelf")).compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    gs = G.GeometrySet()

    def add(name, kind, roles, vals):
        gs.add_entity(name, kind, roles)
        for f, v in vals.items():
            gs.add_reading(name, f, G.Reading("measure_box", float(v), 0.002 if f != "yaw" else 0.0, "sampled", "test fixture from the truth boxes", 10))
    for nm in GP.entity_names("box_shelf"):
        if nm == "crate":
            continue
        v = dict(GP.true_box(m, d, nm))
        if nm == "counter":
            cc, ch = w.counter_centre, w.counter_half
            v.update(cx=cc[0], cy=cc[1], cz=cc[2], sx=2 * ch[0], sy=2 * ch[1], sz=2 * ch[2])
        add(nm, "support", ("start_support",) if nm == "counter" else ("goal_support",), v)
    bo = w.box_outer
    add("crate", "object", ("carried",), dict(cx=w.obj_xy[0], cy=w.obj_xy[1], cz=w.counter_centre[2] + w.counter_half[2] + bo[2] / 2, sx=bo[0], sy=bo[1], sz=bo[2], yaw=w.obj_yaw))
    return GW.GeomWorld(gs, "box_shelf", base_world=w)


class _OneMember:
    """the module geom_world as a backend whose answer holds for the planning point only (the 11 members of the set take minutes each in a test)."""
    def __getattr__(self, k):
        return getattr(GW, k)

    @staticmethod
    def members(world):
        return [GW.point_world(world)]


def _need_box_shelf():
    from world_model.v2.core import tasks as TK
    try:
        TK.task("box_shelf")
    except Exception:
        pytest.skip("the box_shelf task is not registered (needs commit 88c9471b from box-shelf-1214)")


def test_the_shelf_stand_in_has_the_crate_of_the_saved_hpp_problem():
    """the stand-in set is not why the tools found no hold: its point world has the crate where the saved HPP problem has it."""
    if not SHELF_PROBLEM.exists():
        pytest.skip("the saved shelf problem is not on this machine")
    _need_box_shelf()
    P = json.loads(SHELF_PROBLEM.read_text())
    gw_ = shelf_gw()
    pw = GW.point_world(gw_)
    from world_model.v2.backends.carry import nyu_hold as NH
    import mujoco
    m, d = NH._model(pw)
    z = float(d.xpos[m.body("obj").id][2])
    assert abs(pw.obj_xy[0] - P["crate_pose"][0]) < 1e-3 and abs(pw.obj_xy[1] - P["crate_pose"][1]) < 1e-3, (pw.obj_xy, P["crate_pose"])
    assert abs(z - P["crate_pose"][2]) < 0.005, (z, P["crate_pose"][2])


@pytest.mark.time_limit(300)       # ASSUMED (2026-12-15): a hung hold search fails the test instead of running for hours
@pytest.mark.usefixtures("time_limit")
def test_the_hold_tools_judge_the_shelf_hold_with_the_tilt_hpp_found():
    """HPP found the grasp junction at the start base with the tilts left +18.65 / right -8.40 deg.  The what-if / reach tools must not refute it: the claw tilt is free per claw in -10..+30 deg (nyu_hold
    pitch_deg "free"); both claws at tilt 0 (the tools' old model) have no hold there."""
    sol_f = SHELF_PROBLEM.parent / "solution.json"
    if not sol_f.exists():
        pytest.skip("the saved shelf solution is not on this machine")
    _need_box_shelf()
    from world_model.v2.backends.carry import nyu_hold as NH
    from world_model.v2.backends import model_query as MQ
    sol = json.loads(sol_f.read_text())
    P = json.loads(SHELF_PROBLEM.read_text())
    tl = sol["tilt"]["tilt_deg"]
    q = sol["junction_q"]["J1"]
    mp = P["mapping"]
    x, y, yaw = q[mp["x"]], q[mp["y"]], math.atan2(q[mp["sin"]], q[mp["cos"]])
    sp = GW.start_pose(shelf_gw())
    cell = (x - sp[0], y - sp[1], math.degrees(yaw - sp[2]))                  # the plan cell: the base HPP's junction stands at, from the start base (dx m, dy m, dyaw deg)
    pw = GW.point_world(shelf_gw())
    hold = lambda pitch: NH.hold_report(pw, grasp=dict(side="same", roll_deg=None, pitch_deg=pitch), base_pose=cell)
    r0 = hold(0.0)
    assert not r0["ok"] and r0["evidence"]["step"] == "ik_joint_limit"          # the old model: both claws at tilt 0 -> no closed-form IK
    rh = hold(dict(left=tl["left"], right=tl["right"]))
    assert rh["ok"] and rh["tilt_deg"] == dict(left=tl["left"], right=tl["right"]) and rh["clear_min_m"] >= NH.CL.CLEARANCE_MIN
    rf = hold(NH.FREE)
    lo, hi = NH.TILT_RANGE_DEG
    assert rf["ok"] and all(lo <= rf["tilt_deg"][s] <= hi for s in ("left", "right")), rf
    a = MQ.answer(dict(query="base_shift", dx=cell[0], dy=cell[1], dyaw=cell[2]), "box_shelf", _OneMember(), shelf_gw())
    assert a["status"] == "ok" and a["verdict"] is True, a


@pytest.mark.time_limit(300)
@pytest.mark.usefixtures("time_limit")
def test_the_hold_tools_hold_the_box_stand_start():
    """the fixed box_stand scene: the plan cell (the start base) holds under the free-tilt model; the tilt found is inside HPP's range."""
    from world_model.v2.backends.carry import nyu_hold as NH
    from world_model.v2.backends import model_query as MQ
    w = CS.build_world("box_stand")
    m = BS.build_spec(w, **BS.build_kw("box_stand")).compile()
    from world_model.v2.tests.sim.test_hpp_scene import _truth_set
    g = GW.GeomWorld(_truth_set(m, w), "box_stand", base_world=w)
    r = NH.hold_report(GW.point_world(g), grasp=dict(side="same", roll_deg=None, pitch_deg=NH.FREE), base_pose=(0.0, 0.0, 0.0))
    lo, hi = NH.TILT_RANGE_DEG
    assert r["ok"] and all(lo <= r["tilt_deg"][s] <= hi for s in ("left", "right")), r
    a = MQ.answer(dict(query="lead_arm", arm="left"), "box_stand", _OneMember(), g)
    assert a["status"] == "ok" and a["evidence"]["n_ok"] == 1 and "claw_tilt_deg" in a["evidence"], a


@pytest.mark.skipif(not (SHELF_PROBLEM.exists() and SHELF_REFUSAL.exists()), reason="the saved shelf seed-0 problem and its saved refusal are not on this host")
@pytest.mark.time_limit(900)       # ASSUMED (2026-12-15); the what-if cap (60 s each) and the reach cap (300 s) bound the parts
@pytest.mark.usefixtures("time_limit")
def test_shelf_seed0_end_to_end(monkeypatch, tmp_path):
    from world_model.v2.core import tasks as TK
    try:
        TK.task("box_shelf")
    except Exception:
        pytest.skip("the box_shelf task is not registered (needs commit 88c9471b from box-shelf-1214)")
    from world_model.v2.planners import hpp_planner as HPL
    from world_model.v2.backends import contents_specs as CS
    from world_model.v2.backends import reach_map as RM
    from world_model.v2.proposer import critic as CR
    from world_model.v2.runs.carry import geom_loop as GL
    from world_model.v2.tests.fast import test_critic_loop as TL
    # 1. the refusal of the saved seed-0 problem.  The saved problem.json is of the schema before the exact-finger claw tilt (5741178d): the current server cannot read it (KeyError 'fingers'), and a fresh
    #    box_shelf problem needs the shelf base cards (not merged).  So the refusal is the saved solution of the OLD server (ac-typed-1215 server on that problem, G1 / G2 budgets 15 s: the same G1 no_path
    #    as the 120 s and 600 s runs, sooner; the solution carries S1's straight-line probe and config).
    P = json.loads(SHELF_PROBLEM.read_text())
    sol = json.loads(SHELF_REFUSAL.read_text())
    assert sol["refused"] == "no_path" and sol["part"] == "G1" and "refused_info" in sol
    ri = HPL._with_config18(sol["refused_info"], P["mapping"])
    ref = PlanRefused("hpp: no_path in G1", reason="hpp_no_path", part="G1", detail=sol["detail"], server_reason="no_path", workers=[dict(seed=0)], refused_info=ri)
    rej = S.PlanRejected("planner", [str(ref), "reason=hpp_no_path", "part=G1"])
    rej.__cause__ = ref
    # 2. the loop on the shelf scene (the nominal scene stands in for the measured set: S0 is not built): record -> renders -> reach map -> mock critic -> validated advice
    # the GeomWorld of the shelf's truth boxes (a 2 mm set standing in for the measured set: S0 is not built).  The what-if tools need a GeomWorld (the set backend); a PointScene is refused by them.
    from world_model.v2.backends import geom_world as GW
    from world_model.v2.backends.scenes import base_scene as BS
    from world_model.v2.tests.sim.test_hpp_scene import _truth_set
    scene = shelf_gw()
    calls = dict(reach=0)
    orig_reach = RM.reach_map

    def reach_one_cell(task, gw, plan=None, grid=None, procs=1, out_dir=None, use_cache=True):
        calls["reach"] += 1
        return orig_reach(task, gw, plan, grid=dict(grid, dx_m=(0.0, 0.0), dy_m=(0.0, 0.0)), procs=1, out_dir=tmp_path / "reach", use_cache=False)
    monkeypatch.setattr(RM, "reach_map", reach_one_cell)
    TL.TASK = "box_shelf"
    spec = os.environ.get("AC_CRITIC_SPEC", "mock:critic:whatif")                       # the OWNER's live call: AC_CRITIC_SPEC=claude:claude-sonnet-5-5:high BIMANUAL_NO_NETWORK=0 (the actor stays scripted)
    live = not spec.startswith("mock:")
    out = pathlib.Path(os.environ.get("AC_OUT", tmp_path))
    out.mkdir(parents=True, exist_ok=True)
    from world_model.v2.proposer import propose as PP
    real_make = PP.make_backend
    run, actor, first = TL._run(monkeypatch, tmp_path, [TL._reply(-0.45)], [], critic=spec)
    monkeypatch.setattr(PP, "make_backend", lambda sp, cache_dir, offline=False, timeout_s=None: actor if sp == "mock:actor" else real_make(sp, cache_dir, offline, timeout_s))   # only the actor is scripted
    run.task, run.gw = "box_shelf", scene
    run.g.out_dir = out
    run.g.cache_dir = out / "llm_cache"
    script = [rej]
    run.geo_check = lambda plan: (_ for _ in ()).throw(script.pop(0)) if script else types.SimpleNamespace(plan_id=plan.get("plan_id"))
    t0 = time.time()
    pd, cp, facts = run.plan_phase(first, "FIRST PROMPT")
    wall = time.time() - t0
    ent = run.rec["critic"]["attempts"][0]
    print(f"\nshelf seed 0 end to end: {wall:.1f} s; record {ent['record_kind']}; images {[pathlib.Path(p).name for p in ent['images']]}; critic {ent['end']}; extras errors {ent.get('extras_errors')}")
    (out / "critic_attempt.json").write_text(json.dumps(ent, indent=1, default=str))
    (out / "actor_reask_prompt.txt").write_text(actor.prompts[0] if actor.prompts else "")
    print(f"critic {spec}: end {ent['end']}, requests {ent['requests']}, validation {ent['validation']}\nadvice {json.dumps(ent['advice'], indent=1)[:1500]}\nwritten to {out}")
    assert ent["record_kind"] in ("no_path_blocked", "no_path_timeout")
    if live:
        assert ent["end"] in ("advice", "invalid", "parse", "budget", "error")                  # a live critic may be wrong or invalid: that is a result (the loop must not crash)
        return
    assert ent["end"] == "advice" and ent["validation"]["ok"] and ent["requests"] == 2
    wi = ent["what_ifs"]
    assert wi and wi[0]["query"] == "base_shift" and wi[0]["status"] in ("ok", "unknown"), wi
    assert (wi[0]["verdict"] in (True, False) and wi[0]["guarantee"] in ("sampled", "refuted")) if wi[0]["status"] == "ok" else (wi[0]["verdict"] is None and wi[0]["guarantee"] == "none"), wi    # an answer of the set backend, or `unknown (time cap)`: WHAT_IF_CAP_S
    labels = {pathlib.Path(p).name.split("_")[0] for p in ent["images"]}
    assert {"top", "front"} <= labels and any(p.endswith(".png") for p in ent["images"])
    p = actor.prompts[0]
    assert "FAILURE RECORD OF YOUR LAST PLAN" in p and '"part": "G1"' in p and '"colliding_pairs"' in p and "CRITIC ADVICE" in p
    assert calls["reach"] == 1 and run.critic_bud.used == 2 and run.plan_bud.used == 1 and cp is not None
