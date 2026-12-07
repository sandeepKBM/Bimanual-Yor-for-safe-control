"""D1 (table-behind, 11-09): base_move skill (schema / compile / prompt / mock) and stack/planners/base_route.py.  SIMULATION ONLY.
Pure tests first; the MuJoCo ones (adapters/base_sweep) build the two-table swerve scene (a few seconds each)."""
import copy
import math

import numpy as np
import pytest

from world_model.v2.backends import base_route as BR
from world_model.v2.core import base_box as BX
from world_model.v2.stack.tests.synthetic_card import synthetic_loaded_card_module  # noqa: F401  (SYNTHETIC TEST FIXTURE card: loaded keys of box_behind)
from world_model.v2.planners import closed_chain as CCP
from world_model.v2.proposer import compile as CP
from world_model.v2.proposer import mock as MK
from world_model.v2.proposer import prompt as PR
from world_model.v2.proposer import schema as S

R1 = (("line", -0.5), ("turn", 180.0), ("line", 0.5))


# ---- pure ---------------------------------------------------------------------------------------------------------------------------
def test_route_pure():
    assert BR.normalize_route([{"line": -0.5}, ["turn", 180], ("line", 0.5)]) == R1
    with pytest.raises(ValueError):
        BR.normalize_route([{"line": 1, "turn": 2}])
    with pytest.raises(ValueError):
        BR.normalize_route([{"spin": 1}])
    x, y, yaw = BR.route_end((0.0, -0.2, 0.0), R1)
    assert abs(x + 1.0) < 1e-12 and abs(y + 0.2) < 1e-12 and abs(yaw - math.pi) < 1e-12           # R1: net 1.0 m backwards, facing -x
    ps = BR.route_poses((0.0, -0.2, 0.0), R1)
    assert ps[0] == (0, 0.0, -0.2, 0.0) and len(ps) == 1 + 50 + 90 + 50
    assert np.allclose(ps[-1][1:], BR.route_end((0.0, -0.2, 0.0), R1))
    assert [p[0] for p in ps] == sorted(p[0] for p in ps)
    assert BR.check_ranges(R1) == []
    assert len(BR.check_ranges((("line", 1.5),))) == 1 and len(BR.check_ranges((("turn", 181.0),))) == 1
    assert BR.check_ranges((("line", 0.1),) * 5) == [] and len(BR.check_ranges(())) == 1            # no segment cap (USER 11-24)


def test_trap_duration():
    assert abs(BX.trap(1.0, 0.25, 0.25)[0] - (0.25 / 0.25 + 1.0 / 0.25)) < 1e-12                       # trapezoid
    assert abs(BX.trap(0.1, 0.25, 0.25)[0] - 2 * math.sqrt(0.1 / 0.25)) < 1e-12                        # triangle
    box = BX.box_of(0.25)
    iv, ia = BX.INSCRIBED * 0.25, BX.INSCRIBED * 0.25                                                  # the line reference runs at INSCRIBED v, a
    T = BR.route_horizon(R1, box)
    assert abs(T - (BX.trap(0.5, iv, ia)[0] * 2 + BX.trap(math.pi, box.w, box.alpha)[0] + 3 * BR.GAP_S + 3 * BR.SEG_TIMEOUT_S + 2 * BR.PRE_STEER_MAX_S)) < 1e-9      # + the pre-steer rest of the 2 lines; 11-22: an upper bound (every segment may run to its wall cap)
    assert abs(BX.route_duration([("line", -0.5), ("turn", math.pi), ("line", 0.5)], box, BR.GAP_S) - (T - 3 * BR.SEG_TIMEOUT_S - 2 * BR.PRE_STEER_MAX_S)) < 1e-9      # the nominal timeline = the horizon without the wall caps
    shift = (("shift", 0.1),)
    assert abs(BR.route_horizon(shift, box) - (BX.segment_time("shift", 0.1, box) + BR.GAP_S + BR.SEG_TIMEOUT_S + BR.PRE_STEER_MAX_S)) < 1e-9


# ---- schema / prompt / mock ----------------------------------------------------------------------------------------------------------------
def _valid(task="tray6_behind"):
    d = MK.fixture_plan_v3(task)
    return d, S.validate(d, task, ("counter", "counter2"))


def test_schema_accepts_fixture_and_rejects_bad_routes():
    d, tp = _valid()
    assert [s.call.skill for s in tp.steps] == ["lift", "base_move", "place", "release"]
    assert tp.steps[1].call.args == {"route": [{"line": -0.5}, {"turn": 180.0}, {"line": 0.5}]}
    for bad, frag in (([{"line": 1.5}], "outside"), ([{"turn": 200}], "outside"), ([], "non-empty"),
                      ([{"line": 1, "turn": 2}], "exactly one key"), ([{"line": "x"}], "finite"), ("R1", "non-empty")):
        d2 = copy.deepcopy(d)
        d2["steps"][1]["args"]["route"] = bad
        with pytest.raises(S.PlanRejected) as e:
            S.validate(d2, "tray6_behind", ("counter", "counter2"))
        assert frag in " ".join(e.value.reasons), (bad, e.value.reasons)
    d2 = copy.deepcopy(d)                                              # a second base_move
    d2["steps"].insert(2, copy.deepcopy(d2["steps"][1]))
    d2["recoveries"] = {str(i): [dict(skill="hold", args={})] for i in range(4)}
    with pytest.raises(S.PlanRejected) as e:
        S.validate(d2, "tray6_behind", ("counter", "counter2"))
    assert "at most one base_move" in " ".join(e.value.reasons)
    d2 = copy.deepcopy(d)                                              # let_go is accepted by the schema (the checker refuses it)
    d2["recoveries"]["1"] = [dict(skill="let_go", args={})]
    S.validate(d2, "tray6_behind", ("counter", "counter2"))
    d2["recoveries"].pop("1")                                          # base_move is a motion step: it needs a recovery
    with pytest.raises(S.PlanRejected) as e:
        S.validate(d2, "tray6_behind", ("counter", "counter2"))
    assert "needs at least one recovery" in " ".join(e.value.reasons)


def test_fixed_base_schema_unchanged():
    assert "base_move" not in S.vocabulary()["steps"] and "base_move" not in S.vocabulary(("counter", "shelf"), base=False)["steps"]
    r = S.vocabulary(("counter", "counter2"), base=True)["steps"]["base_move"]["route"]          # USER 11-17: the real format (one key line | turn), 1..4 segments
    assert "1 to 4" in r["format"] and set(r) == {"format", "line", "turn"} and "line_m" not in str(r)
    for t in ("tray6", "box", "pot"):
        d = MK.fixture_plan_v3(t)
        S.validate(d, t, ("counter", "shelf"))
        d2 = copy.deepcopy(d)
        d2["steps"].insert(1, dict(skill="base_move", args=dict(route=[dict(line=-0.5)]), why="x"))
        with pytest.raises(S.PlanRejected) as e:
            S.validate(d2, t, ("counter", "shelf"))
        assert "unknown skill 'base_move'" in " ".join(e.value.reasons)
    assert S.step_skills("tray6") == S.STEP_SKILLS and "base_move" in S.step_skills("box_behind")


def test_prompt_behind():
    sp = PR.task_spec("tray6_behind")
    assert set(sp["supports"]) == {"counter", "counter2"} and sp["goal_support"] == "counter2"
    assert abs(sp["goal_xy"][0] + 1.38) < 1e-3 and abs(sp["goal_xy"][1] + 0.1991) < 1e-3
    t = sp["instruction"]
    assert "counter 2" in t                                            # 11-20 (A3): the instruction is the goal only; what base_move does is the base_move card, the frame fact is in scene_facts["frame"]
    for frag in ("base_move", "recovery", "the arms hold still"):
        assert frag not in t, frag
    for frag in ("Known-good route R1", "Turning in place at the pick pose hits counter 1"):      # USER 11-17: no route hints (cheats)
        assert frag not in t, frag
    f = PR.scene_facts("tray6_behind")
    assert "+x axis is the world +x axis at the start and turns with the base" in f["frame"] and "base_move" in [c["id"] for c in f["skill_cards"]]
    assert "base_move" in f["vocabulary"]["steps"] and "hidden_parameters" not in f and f["phenomena"] and "routes_known_good" not in str(f)
    assert "prior" not in str(f).lower().replace("prior box", "") and "sanity" not in str(f).lower()
    f6 = PR.scene_facts("tray6")                                       # fixed task: no base block, no base_move, no ranges either
    assert "base" not in f6["task"] and "hidden_parameters" not in f6 and "base_move" not in f6["vocabulary"]["steps"] and "base_move" not in [c["id"] for c in f6["skill_cards"]]
    assert PR.task_spec("box_behind")["object"]["name"] == "closed crate"


# ---- compile (no geometry build) --------------------------------------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def _loaded_card(synthetic_loaded_card_module):                       # the goal check reads the loaded card entry of the task (USER 11-24); the production card has none for tray6_behind
    return synthetic_loaded_card_module


def _compile(d, task="tray6_behind", cmd=0.25, build=False):
    tp = S.validate(d, task, ("counter", "counter2"))
    return CP.compile_plan(tp, task, build=build, cmd=cmd)


def test_compile_behind_ok_and_rules():
    d = MK.fixture_plan_v3("tray6_behind")
    cp = _compile(d)
    assert cp.wp.names == ("s0_lift", "s2_place") and cp.wp.base == ((1, R1, 0.25),)
    assert cp.wp.deltas[1] == (0.0, 0.0, -0.05)                        # base-frame offsets: the object keeps its base-frame position across the base move
    assert cp.goal["miss_m"] < 1e-6 and cp.goal["end_support"] == "counter2" and abs(cp.goal["base_end_pose"][2] - math.pi) < 1e-6
    assert CP.CompiledPlan.from_json(cp.to_json()).wp == cp.wp         # the command survives the JSON round trip
    with pytest.raises(S.PlanRejected) as e:                           # cmd None -> no command passes the tip row
        _compile(d, cmd=None)
    assert e.value.stage == "planner" and "no base command passes the tip row" in " ".join(e.value.reasons)
    d2 = copy.deepcopy(d)                                              # route that ends elsewhere: goal miss
    d2["steps"][1]["args"]["route"] = [dict(line=-0.5), dict(turn=180.0), dict(line=0.3)]
    with pytest.raises(S.PlanRejected) as e:
        _compile(d2)
    assert "from the goal" in " ".join(e.value.reasons) or "not over the support" in " ".join(e.value.reasons)
    d2 = copy.deepcopy(d)                                              # object not lifted at base_move start
    d2["steps"][0]["args"]["dz"] = 0.02
    with pytest.raises(S.PlanRejected) as e:                           # 2 cm < CLEAR_M["box"]: compile applies the planner's CLEAR_M (USER 11-24 "CLEAR_M everywhere")
        _compile(d2)
    assert "CLEAR_M" in " ".join(e.value.reasons)
    d2 = copy.deepcopy(d)                                              # no base_move: the goal is behind the robot
    d2["steps"].pop(1)
    d2["recoveries"] = {"0": [dict(skill="set_down", args={})], "1": [dict(skill="hold", args={})]}
    with pytest.raises(S.PlanRejected) as e:
        _compile(d2)
    assert "no base_move" in " ".join(e.value.reasons)
    d2 = copy.deepcopy(d)                                              # place on counter 1
    d2["steps"][2]["args"]["support"] = "counter"
    with pytest.raises(S.PlanRejected):
        _compile(d2)


def test_fixed_base_compile_unchanged():
    d = MK.fixture_plan_v3("tray6")
    tp = S.validate(d, "tray6", ("counter", "shelf"))
    cp = CP.compile_plan(tp, "tray6", build=False)
    assert cp.wp.base == () and cp.wp.names == ("s0_lift", "s1_move", "s2_place")
    assert "base" not in cp.wp.key_data() and "base" not in cp.to_json()["wp"]


# ---- MuJoCo: sweep + planner ----------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tray_inp(synthetic_loaded_card_module):                         # name kept; 11-21: box_behind (the nominal tray default hold refuses, claw-vs-mug 5 mm; pinned in test_tray_default_refuses.py)
    return CCP._nominal_inputs("box_behind")


def test_default_plan_is_r1_and_sweeps_clear(tray_inp):
    wp = tray_inp.wp
    assert wp.names == ("s0_lift", "s2_place") and wp.base[0][1] == R1
    g = CCP.geometry_for(tray_inp)
    b = g.info["base"]
    assert b["sweep_min_dist_m"] >= b["clearance_min_m"] and b["n_poses"] == 191
    assert b["z_under_counter2_m"] >= CCP.CLEAR_M["box"] - 1e-9 and b["table2_margin_min"] > 0
    assert min(b["sweep_by_segment"].values()) == b["sweep_min_dist_m"]
    pl = CCP.ClosedChainPlanner().plan(None, CCP.SkillCall("plan", {"task": "box_behind", "a_plan": 0.5}), inputs=tray_inp)
    modes = [s.mode for s in pl.segments]
    assert modes == ["s0_lift", "carry", "s2_place", "release"]
    sb = pl.segments[1]
    assert sb.meta["phases"] == [("base_move", sb.meta["base_ref"])] and sb.meta["base_ref"]["base_cmd"] == 0.25 and sb.meta["backup_phases"] == [("base_stop", 4.0), ("hold", 0.5)]
    assert sb.meta["accel"] == dict(source="base_card", base_cmd=0.25) and sb.t1 - sb.t0 > 5.0
    assert all(pl.segments[i].t1 <= pl.segments[i + 1].t0 + 1e-9 for i in range(3))
    xo = pl.segments[2].x_obj(0.0)                                     # after the base move: the object sits over the counter-2 goal in the WORLD frame
    assert abs(xo[0] + 1.38) < 5e-3 and abs(xo[1] + 0.1991) < 5e-3 and abs(xo[2] - CCP.CLEAR_M["box"]) < 1e-6


def test_turn_in_place_at_pick_pose_refused(tray_inp):
    w = tray_inp.wp
    wp = CCP.WaypointPlan(w.names, w.deltas, w.backups, True, ((1, (("turn", 180.0),), 0.25),))
    inp = CCP.PlanInputs(tray_inp.m, tray_inp.world, tray_inp.q0, "box_behind", wp=wp)
    with pytest.raises(CCP.PlanRefused) as e:
        CCP.geometry_for(inp)
    assert e.value.info["reason"] == "base_sweep" and e.value.info["segment"] == 0 and e.value.info["dist_m"] < BR.default_backend().CLEARANCE_MIN
    assert "base_move segment 0 (turn 180 deg) collides" in str(e.value) and len(e.value.info["pair"]) == 2


def test_height_over_counter2_refused(tray_inp):
    w = tray_inp.wp
    lz = CCP.CLEAR_M["box"] - 0.015                                      # 11-21: lifted 15 mm less than the clearance (the tray test used 0.03 < CLEAR_M["tray"] = 0.05)
    wp = CCP.WaypointPlan(w.names, ((0.0, 0.0, lz), (0.0, 0.0, -lz)), w.backups, True, w.base)
    inp = CCP.PlanInputs(tray_inp.m, tray_inp.world, tray_inp.q0, "box_behind", wp=wp)
    with pytest.raises(CCP.PlanRefused) as e:
        CCP.geometry_for(inp)
    assert e.value.info["reason"] == "base_height"


def test_goal_tol_5cm_includes_base_end_error(monkeypatch):
    """USER 11-24 "5 cm incl. base error": GOAL_TOL_M = 0.05; for a base task the MEASURED loaded end-pose error box of the final route is added to the miss; no card entry -> refused (missing_card)."""
    assert PR.GOAL_TOL_M == 0.05
    d = MK.fixture_plan_v3("tray6_behind")
    cp = _compile(d)
    assert cp.goal["base_end_error_m"] == 0.0 and "SYNTHETIC" in cp.goal["base_end_error_src"] or cp.goal["base_end_error_m"] == 0.0
    monkeypatch.setattr(BR, "carry_end_error", lambda cmd, task, route, card_path=None: (0.051, "MEASURED test", "test"))
    with pytest.raises(S.PlanRejected) as e:
        _compile(d)
    assert "MEASURED base end-error" in " ".join(e.value.reasons)
    monkeypatch.setattr(BR, "carry_end_error", lambda cmd, task, route, card_path=None: (0.049, "MEASURED test", "test"))
    cp = _compile(d)
    assert cp.goal["base_end_error_m"] == 0.049 and cp.goal["base_end_error_tag"] == "MEASURED test" and cp.goal["miss_worst_m"] == pytest.approx(cp.goal["miss_m"] + 0.049)
    monkeypatch.setattr(BR, "carry_end_error", lambda cmd, task, route, card_path=None: (None, "missing_card: no entry", "test"))
    with pytest.raises(S.PlanRejected) as e:
        _compile(d)
    assert "reason=missing_card" in e.value.reasons and "missing_card: no entry" in " ".join(e.value.reasons)


def test_carry_end_error_worst_corner(tmp_path):
    import json
    cov = dict(n_segments_max=4, line_m_max=1.0, turn_deg_max=180.0)
    ent = dict(valid=True, covered=cov, n=7, box=dict(dx_m=[-0.03, 0.01], dy_m=[-0.02, 0.04], dyaw_deg=[-1.0, 1.0]), path_dev=dict(dev_max_m=0.01, n=7))
    p = tmp_path / "C.json"
    p.write_text(json.dumps({"per": {"loaded:box_bookcase/0.25": ent}}))
    err, tag, src = BR.carry_end_error(0.25, "box_bookcase", R1, str(p))
    assert err == pytest.approx(math.hypot(0.03, 0.04)) and tag.startswith("MEASURED ") and src == str(p)
    assert BR.carry_end_error(0.5, "box_bookcase", R1, str(p))[0] is None
    assert BR.carry_end_error(0.25, "box_bookcase", (("line", 1.5),), str(p))[0] is None            # outside the card's line range


from world_model.v2.stack.tests.synthetic_card import default_plan_cmd_module  # noqa: E402,F401


@pytest.fixture(scope="module", autouse=True)
def _default_plan_cmd(default_plan_cmd_module):
    """step 5: the default plan carries no base command; stand-in command 0.25 (test data, see stack/tests/synthetic_card.py)."""
    return default_plan_cmd_module
