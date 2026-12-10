"""pick_reach: phrase matcher, answer rules, planner-source fallbacks, live data untouched.  STUB planner (the T2 planners/pick_grasp is not merged).
python -m pytest -q world_model/v2/tests/fast/test_pick_reach.py"""
import sys
import time
import types
from dataclasses import dataclass, field

import mujoco
import numpy as np
import pytest

from world_model.v2.backends.house.teleop.web import reach_query as RQ
from world_model.v2.planners.house.pick import reach_planner as RP
from world_model.v2.proposer.house.lang import pick_reach as PRM

PG_NAME = "world_model.v2.planners.pick_grasp"


# ---- stand-ins with the FROZEN pick_grasp field names ------------------------------------------------------------------------------
@dataclass(frozen=True)
class PickTarget:
    center: tuple
    half_extents: tuple
    yaw: float
    mass_kg: tuple
    name: str = ""


@dataclass
class GraspPlan:
    arms: tuple
    grasp: dict
    q: dict
    legs: list
    clearance_min_m: float
    clearance_pair: tuple
    joint_margin_min_rad: float
    n_candidates: int
    n_ik: int


@dataclass
class PickRefusal:
    code: str
    why: str
    evidence: dict = field(default_factory=dict)


TARGET = dict(center=(1.0, 0.2, 0.8), half_extents=(0.04, 0.03, 0.05), yaw=0.3, mass_kg=(0.4, 0.4), name="mug")
PLAN = GraspPlan(("left",), dict(kind="pinch", width_m=0.06), {}, [], 0.021, ("left_link5", "mug"), 0.17, 12, 5)


def _xml(nero):
    j = "".join(f'<body name="{s}_b{i}"><joint name="{s}_arm_joint{i}" type="hinge"/><geom size=".01"/></body>' for s in ("left", "right") for i in range(1, 8)) if nero else ""
    return f'<mujoco><worldbody><body name="free" pos="0 0 1"><freejoint/><geom size=".05"/></body>{j}</worldbody></mujoco>'


class Sim:
    def __init__(self, nero=False):
        self.m = mujoco.MjModel.from_xml_string(_xml(nero))
        self.d = mujoco.MjData(self.m)
        self.d.qpos[:] = np.arange(self.m.nq) * 0.01
        mujoco.mj_forward(self.m, self.d)


def _ask(planner, sim=None, timeout=5.0):
    sim = sim or Sim()
    rq = RQ.ReachQuery(planner)
    rq.submit(sim, dict(req=7, text="can I pick the mug", chosen_id=3, label="mug", rule="exact", stale=False, target=TARGET))
    t0 = time.time()
    while time.time() - t0 < timeout:
        out = rq.take()
        if out:
            rq.close()
            return out[0], sim
        time.sleep(0.01)
    raise AssertionError("no reach answer")


# ---- matcher -----------------------------------------------------------------------------------------------------------------------
def P(i, label, x=100.0):
    return dict(id=i, label=label, box2d=[x - 20, 100, x + 20, 160], feasible=True)


SCAN = [P(1, "bottle", 100), P(2, "mug", 200), P(3, "box", 450)]


@pytest.mark.parametrize("text", ["can I pick the mug from here?", "Can you pick up the mug from here", "reach the mug", "is the mug reachable?",
                                  "is it possible to reach the mug", "could I reach the mug from there"])
def test_query_words_dropped_then_pick_query_matches(text):
    r = PRM.match(text, SCAN)
    assert r["status"] == "CHOSEN" and r["chosen_id"] == 2


def test_query_words_do_not_change_matching_rules():
    assert PRM.match("can I pick the left one from here", SCAN)["status"] == "AMBIGUOUS"      # two objects left of the image centre: still a tie
    assert PRM.match("can I reach the left bottle", SCAN)["chosen_id"] == 1
    assert PRM.match("can I pick the spoon from here", SCAN)["status"] == "NO_MATCH"
    assert PRM.match("", [])["status"] == "NO_SCAN"
    assert PRM.strip_query_words("reach the Mug here") == "the mug"


# ---- answers -----------------------------------------------------------------------------------------------------------------------
def test_yes_with_plan():
    r, _ = _ask(lambda m, d, t: PLAN)
    assert r["type"] == "pick_reach_result" and r["answer"] == "YES" and r["status"] == "CHOSEN" and r["chosen_id"] == 3 and r["req"] == 7
    assert r["arms"] == ["left"] and r["grasp"]["kind"] == "pinch" and r["clearance_min_m"] == 0.021 and r["joint_margin_min_rad"] == 0.17
    assert "refusal" not in r


@pytest.mark.parametrize("code", ["UNREACHABLE", "COLLISION", "NO_GRASP_FIT", "PAYLOAD"])
def test_no_for_each_refusal_code(code):
    ref = PickRefusal(code, f"{code} because", dict(slack_m=-0.12, note="x"))
    r, _ = _ask(lambda m, d, t: ref)
    assert r["answer"] == "NO" and r["refusal"]["code"] == code and r["refusal"]["why"] == f"{code} because"
    assert r["refusal"]["binding"] == dict(name="slack_m", value=-0.12)         # first numeric evidence item
    assert r["why"] == f"{code} because" and "arms" not in r


def test_binding_key_in_evidence_wins():
    r, _ = _ask(lambda m, d, t: PickRefusal("PAYLOAD", "heavy", dict(other=1.0, binding=dict(name="mass_kg", value=2.4))))
    assert r["refusal"]["binding"] == dict(name="mass_kg", value=2.4)


def test_planner_unavailable_and_errors_are_unknown_never_yes():
    def unavailable(m, d, t):
        raise RQ.PlannerUnavailable("pick planner needs NERO arms")

    def boom(m, d, t):
        raise RuntimeError("ik crashed")
    for f, frag in ((unavailable, "NERO arms"), (boom, "ik crashed"), (lambda m, d, t: None, "neither a plan nor a refusal"),
                    (lambda m, d, t: PickRefusal("WHATEVER_NEW", "?", {}), None)):
        r, _ = _ask(f)
        if frag is None:                                   # an unknown refusal code is still a refusal: NO with its code
            assert r["answer"] == "NO" and r["refusal"]["code"] == "WHATEVER_NEW"
        else:
            assert r["answer"] == "UNKNOWN" and frag in r["why"] and "arms" not in r


# ---- the planner SOURCE ------------------------------------------------------------------------------------------------------------
def test_reach_planner_unknown_without_nero_joints(monkeypatch):
    monkeypatch.setitem(sys.modules, PG_NAME, types.SimpleNamespace(PickTarget=PickTarget, plan_pick=lambda *a, **k: PLAN))   # even with the module present
    r, _ = _ask(RP.reach_planner, Sim(nero=False))
    assert r["answer"] == "UNKNOWN" and "pick planner needs NERO arms" in r["why"]


def test_reach_planner_unknown_when_module_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, PG_NAME, None)        # `import` of a None entry raises ImportError, merged or not
    r, _ = _ask(RP.reach_planner, Sim(nero=True))
    assert r["answer"] == "UNKNOWN" and "pick planner needs NERO arms" in r["why"] and "not available" in r["why"]


def test_reach_planner_calls_plan_pick_with_a_pick_target(monkeypatch):
    seen = {}

    def plan_pick(model, data, target, arms=("left", "right"), cfg=None):
        seen.update(model=model, data=data, target=target)
        return PLAN
    monkeypatch.setitem(sys.modules, PG_NAME, types.SimpleNamespace(PickTarget=PickTarget, plan_pick=plan_pick))
    r, sim = _ask(RP.reach_planner, Sim(nero=True))
    assert r["answer"] == "YES"
    t = seen["target"]
    assert isinstance(t, PickTarget) and t.center == (1.0, 0.2, 0.8) and t.half_extents == (0.04, 0.03, 0.05) and t.mass_kg == (0.4, 0.4) and t.name == "mug"
    assert seen["data"] is not sim.d and seen["model"] is not sim.m


# ---- read-only on the live sim -----------------------------------------------------------------------------------------------------
def test_live_data_not_mutated():
    sim = Sim(nero=True)
    q0, v0, t0, ctrl0 = sim.d.qpos.copy(), sim.d.qvel.copy(), sim.d.time, sim.d.ctrl.copy()
    seen = {}

    def vandal(m, d, t):
        seen["d"] = d
        d.qpos[:] = 99.0
        d.qvel[:] = 5.0
        d.time = 123.0
        mujoco.mj_step(m, d)
        return PLAN
    r, _ = _ask(vandal, sim)
    assert r["answer"] == "YES" and seen["d"] is not sim.d
    assert np.array_equal(sim.d.qpos, q0) and np.array_equal(sim.d.qvel, v0) and sim.d.time == t0 and np.array_equal(sim.d.ctrl, ctrl0)


def test_planner_runs_off_the_calling_thread():
    import threading
    seen = {}
    _ask(lambda m, d, t: seen.setdefault("th", threading.current_thread().name) and PLAN)
    assert seen["th"].startswith("reachwork") and threading.current_thread().name != seen["th"]
