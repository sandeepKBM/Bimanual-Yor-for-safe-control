"""S2 observability (12-15), the parts that need no simulation: config layouts, route poses, the what-if query arguments and answers (hold solver replaced by a table), the digest and reach-map text.

  test_parse_config_layouts       18 / 20 / 27 vectors -> base, arms, crate; other lengths refuse
  test_route_poses_and_plan_bases the plan's route integrated from a start pose (line along the heading, turn in place)
  test_whatif_schema              geo_schema accepts / refuses the four what-if skills; the four old skills still parse as before
  test_whatif_answers             model_query answers the four what-if queries on a synthetic backend (contract keys, status, verdict, guarantee)
  test_whatif_invalid_and_refused bad arguments -> invalid; a backend without a start pose -> refused; the old four queries keep their keys
  test_digest_and_reach_lines     the text of a synthetic digest / reach map carries every number with its tag
  test_resolve_names              HPP names ("robot/<body>_<n>", "env/<geom>_<n>") are reduced to model names
"""
import math

import numpy as np
import pytest

from world_model.v2.backends import config_pose as CP
from world_model.v2.backends import model_query as MQ
from world_model.v2.backends import reach_map as RM
from world_model.v2.backends import scene_digest as SD
from world_model.v2.proposer import geo_schema as GS


def test_parse_config_layouts():
    q = np.arange(14, dtype=float)
    c18 = np.r_[0.1, -0.2, 0.3, 0.05, q]
    p = CP.parse_config(c18)
    assert p["base"] == (0.1, -0.2, 0.3) and p["lift"] == 0.05 and list(p["left"]) == list(q[:7]) and list(p["right"]) == list(q[7:]) and p["crate"] is None
    c20 = np.r_[0.1, -0.2, math.cos(0.3), math.sin(0.3), 0.05, 0.05, q]
    p = CP.parse_config(c20)
    assert p["base"][:2] == (0.1, -0.2) and abs(p["base"][2] - 0.3) < 1e-12 and list(p["right"]) == list(q[7:])
    p = CP.parse_config(np.r_[c20, np.arange(7.0)])
    assert list(p["crate"]) == list(range(7))
    with pytest.raises(ValueError, match="expected 18"):
        CP.parse_config([0.0] * 17)
    with pytest.raises(ValueError, match="non-finite"):
        CP.parse_config([float("nan")] + [0.0] * 17)


def test_route_poses_and_plan_bases():
    pts = CP.route_poses((0.0, 0.0, 0.0), [{"line": -0.5}, {"turn": 90}, {"line": 0.5}, {"bad": 1}])
    assert np.allclose(pts, [(-0.5, 0.0, 0.0), (-0.5, 0.0, math.pi / 2), (-0.5, 0.5, math.pi / 2)])
    plan = dict(steps=[dict(skill="base_move", args=dict(route=[dict(line=-0.1)], arms="pregrasp")), dict(skill="grasp", args=dict(side="same")),
                       dict(skill="base_move", args=dict(route=[dict(line=-0.5), dict(turn=180)]))])
    pb = CP.planned_bases(plan, (1.0, 2.0, 0.0))
    assert np.allclose(pb["grasp"], (0.9, 2.0, 0.0)) and np.allclose(pb["travel"], (0.4, 2.0, math.pi))
    assert CP.planned_bases(dict(steps=[]), (1.0, 2.0, 0.0)) == dict(grasp=(1.0, 2.0, 0.0), travel=None)


# ------------------------------------------------------------------------------------------------------------------------------ queries
def _q(skill, **args):
    return {"skill": skill, "args": args}


def test_whatif_schema():
    gs_check = lambda q: GS._check_query(0, q, allowed=GS.QUERY_SKILLS)      # the critic side: what-if skills allowed
    assert gs_check(_q("base_shift", dx=0.1))["skill"] == "base_shift"
    assert gs_check(_q("roll_flip"))["args"] == {}
    assert gs_check(_q("lead_arm", arm="left"))["args"] == {"arm": "left"}
    assert gs_check({"query": "approach_from", "dir": "back"})["args"] == {"dir": "back"}
    for bad, frag in [(_q("base_shift"), "at least one"), (_q("base_shift", dx="far"), "finite number"), (_q("base_shift", dz=1.0), "unknown arguments"),
                      (_q("roll_flip", roll=0), "unknown arguments"), (_q("lead_arm"), "missing arguments"), (_q("lead_arm", arm="both"), "arm"),
                      (_q("approach_from", dir="up"), "dir"), (_q("approach_from"), "missing arguments")]:
        with pytest.raises(ValueError, match=frag):
            gs_check(bad)
    assert GS.QUERY_SKILLS[:4] == ("arm_room", "reach_room", "grasp_room", "path_clear") == GS.ACTOR_QUERY_SKILLS
    assert set(GS.QUERY_SKILLS) - set(GS.ACTOR_QUERY_SKILLS) == set(MQ.WHAT_IF)
    # the old skills parse exactly as before
    assert gs_check(_q("arm_room", object_pose={"x": 0.3, "y": -0.2, "yaw": 0.0}))["skill"] == "arm_room"
    with pytest.raises(ValueError, match="missing arguments"):
        gs_check(_q("arm_room"))
    assert MQ.QUERIES == ("arm_room", "reach_room", "grasp_room", "path_clear")


class _Backend:
    """duck-typed backend: a start pose, an object box; kind 'set' so answers are sampled."""
    kind = "set"

    def start_pose(self, world):
        return (1.0, 0.0, 0.0)

    def object_box(self, world):
        return dict(xy=(2.0, 0.0), yaw=0.0, half=(0.1, 0.1, 0.1))

    def point_world(self, world):
        return world

    CLEARANCE_MIN = 0.005


def _rep(ok, margin=0.4, left=None, right=None, clear=0.02, step=None):
    if ok:
        mb = dict(left=[left if left is not None else margin] * 7, right=[right if right is not None else margin] * 7)
        return dict(ok=True, q=None, margin_by_joint=mb, clear_min_m=clear, pair=dict(category="world", geoms=["a", "b"], at="hold"), evidence=None)
    ev = dict(step=step or "clearance_hold", clear_best_m=-0.01, clear_min_required_m=0.005, category="world", pair=["a", "b"])
    return dict(ok=False, q=None, margin_by_joint=None, clear_min_m=-0.01, pair=["a", "b"], evidence=ev)


@pytest.fixture
def table(monkeypatch):
    """replace the hold solver by a table keyed on (base_pose offset, grasp roll); records the calls."""
    calls = []

    def one(NH, w, obj_pose, off, grasp, deadline=None):
        calls.append((off, grasp))
        roll = None if grasp is None else grasp.get("roll_deg")
        if roll == 180:
            return _rep(False, step="ik_joint_limit")
        if off is not None and abs(off[0]) > 0.5:
            return _rep(False)
        return _rep(True, left=0.5, right=0.3)
    monkeypatch.setattr(MQ, "_hold_one", one)
    return calls


def _ans(q):
    return MQ.answer(q, "box_stand", _Backend(), object())


def test_whatif_answers(table):
    a = _ans(_q("base_shift", dx=0.1, dyaw=5))
    assert set(a) >= {"query", "status", "verdict", "evidence", "guarantee"} and a["status"] == "ok" and a["verdict"] is True and a["guarantee"] == "sampled"
    assert a["evidence"]["shift"] == dict(dx_m=0.1, dy_m=0.0, dyaw_deg=5.0) and a["evidence"]["base_offset"] == [0.1, 0.0, 5.0] and abs(a["evidence"]["clear_min_m"] - 0.02) < 1e-12
    a = _ans(_q("base_shift", dx=0.8))
    assert a["status"] == "ok" and a["verdict"] is False and a["guarantee"] == "refuted" and "clearance_hold" in a["evidence"]["why"]
    a = _ans(_q("roll_flip"))
    assert a["status"] == "ok" and a["verdict"] is True and a["evidence"]["rolls_that_hold"] == ["roll_0"] and a["evidence"]["roll_180"]["holds"] is False
    a = _ans(_q("lead_arm", arm="left"))
    assert a["verdict"] is True and a["evidence"]["margin_by_arm"] == dict(left=0.5, right=0.3)
    assert _ans(_q("lead_arm", arm="right"))["verdict"] is False
    a = _ans(_q("approach_from", dir="back"))
    # object at x=2, base at x=1 facing +x: the far side is x=3, turned 180 deg (the table refuses |dx| > 0.5)
    assert a["verdict"] is False and a["guarantee"] == "refuted" and np.allclose(a["evidence"]["base_pose"], [3.0, 0.0, math.pi]) and np.allclose(a["evidence"]["base_offset"], [2.0, 0.0, 180.0])
    assert _ans(_q("approach_from", dir="front"))["verdict"] is True and np.allclose(_ans(_q("approach_from", dir="front"))["evidence"]["base_offset"], [0.0, 0.0, 0.0])
    # the robot faces +x, its left is +y: the base goes to (2, +1) and turns to face -y
    assert np.allclose(_ans(_q("approach_from", dir="left"))["evidence"]["base_pose"], [2.0, 1.0, -math.pi / 2])
    assert np.allclose(_ans(_q("approach_from", dir="right"))["evidence"]["base_pose"], [2.0, -1.0, math.pi / 2])


def test_whatif_invalid_and_refused(table):
    for q, frag in [(_q("base_shift"), "at least one"), (_q("base_shift", dx=5.0), "out of range"), (_q("base_shift", dyaw=270), "out of range"),
                    (_q("lead_arm", arm="up"), "left"), (_q("approach_from", dir="x"), "dir"), (_q("roll_flip", roll=1), "unknown arguments")]:
        a = _ans(q)
        assert a["status"] == "invalid" and a["verdict"] is None and a["guarantee"] is None and frag in a["why"], (q, a)

    class NoStart(_Backend):
        def start_pose(self, world):
            raise NotImplementedError("fixed base")
    a = MQ.answer(_q("approach_from", dir="back"), "box_stand", NoStart(), object())
    assert a["status"] == "refused" and a["verdict"] is None
    class Truth:                         # not a set backend: blocked in geometry mode
        pass
    assert MQ.answer(_q("roll_flip"), "box_stand", Truth(), object(), geometry_mode=True)["status"] == "refused"
    # the old queries keep their answer keys and invalid handling
    old = MQ.answer({"skill": "grasp_room", "args": {"side": "same"}}, "box_stand", _Backend(), object())
    assert set(old) == {"query", "status", "guarantee", "set_guarantee", "why", "n_members", "n_checked", "n_ok", "base_offset", "margin_by_joint", "min_margin", "clear_min_m", "pair"} and old["status"] == "ok"
    assert MQ.answer({"skill": "teleport"}, "box_stand", _Backend(), object())["status"] == "invalid"
    blk = GS.query_answers_block([_ans(_q("lead_arm", arm="left"))])
    assert "verdict=True" in blk and "evidence:" in blk


def _digest():
    n = lambda v, u, t: dict(value=v, unit=u, tag=t)
    sup = dict(name="counter", roles=["start_support"], centre_xy=n([[0.3, 0.31], [0.0, 0.01]], "m", "MEASURED x"), size=n([[0.3, 0.31]] * 3, "m", "MEASURED x"), yaw=n([0, 0], "rad", "MEASURED x"),
               top_z=n([0.7, 0.71], "m", "MODEL y"))
    obj = dict(name="crate", centre_xy=sup["centre_xy"], size=sup["size"], yaw=sup["yaw"], model_box=n(dict(lo=[0, 0, 0], hi=[1, 1, 1]), "m", "MODEL z"))
    return dict(task="t", set_key="k", legend="L", supports=[sup], object=obj, slots=[dict(ceiling="shelf_top", gap_above_object=n(0.12, "m", "MODEL s"), height_clear_of_object_top=n(1.1, "m", "MODEL s"),
                lateral_free=dict(**{"+x": n(None, "m", "MODEL a")}))], base=dict(start_pose=n([0, 0, 0], "m", "MODEL b"), free_space={"+x": n(0.07, "m", "MODEL c")}, fixed_base=False),
                cards=dict(clearance_min=n(0.005, "m", "ASSUMED q"), base_card=dict(missing="no card")))


def test_digest_and_reach_lines():
    L = SD.digest_lines(_digest())
    txt = "\n".join(L)
    assert "slot under shelf_top: gap above the object top 0.12 m [MODEL]" in txt and "base free space +x: 0.07 m [MODEL]" in txt and "free +x no obstacle within 3.0 m [MODEL]" in txt and "[ASSUMED]" in txt and "missing" in txt
    cells = [dict(dx=0.0, dy=0.0, dyaw_deg=0.0, x=0, y=0, yaw=0, ok=True, left_ik=True, right_ik=True, margin_min=0.2, margin_left=0.3, margin_right=0.2, clear_min_m=0.03, binding=None, solve_s=1.0),
             dict(dx=0.1, dy=0.0, dyaw_deg=0.0, x=0, y=0, yaw=0, ok=False, left_ik=False, right_ik=True, margin_min=None, margin_left=None, margin_right=None, clear_min_m=None, binding="ik_joint_limit", solve_s=1.0)]
    rm = dict(n=2, n_feasible=1, per_arm=dict(left_ik=1, right_ik=2), best=RM._best(cells, None), plan_cell=dict(cells[1]))
    t = "\n".join(RM.reach_lines(rm))
    assert "SAMPLED, n=2" in t and "min joint margin 0.200" in t and "no hold (ik_joint_limit; left IK False, right IK True)" in t
    assert len(RM.cells_of(None)) == 75 and (0.0, 0.0, 0.0) == RM.cells_of(None)[0]


def test_resolve_names():
    from world_model.v2.perception.carry import failure_views as FV
    assert FV._strip("robot/left_arm_link5_0") == "left_arm_link5" and FV._strip("env/counter_part3_0") == "counter_part3" and FV._strip("counter") == "counter"
