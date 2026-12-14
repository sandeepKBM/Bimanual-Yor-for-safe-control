"""pick_reach protocol: the handler matches, the sim thread snapshots a copy, a worker plans (STUB planner), the final answer comes back; nothing is selected.
No server, no VLM, no pick planner module: stubs behind the real PickLink + ReachQuery."""
import math

from world_model.v2.backends.house.teleop.web import box_error as BE
import time
import types
from dataclasses import dataclass, field

import mujoco

from world_model.v2.backends.house.teleop.web import pick_link as PLK
from world_model.v2.backends.house.teleop.web import reach_query as RQ
from world_model.v2.runs.house.teleop.web import pick_reach as PRC
from world_model.v2.tests.sim.test_pick_query_protocol import Sim as _Sim
from world_model.v2.tests.sim.test_pick_query_protocol import StubSession as _Stub
from world_model.v2.tests.sim.test_pick_query_protocol import _props

POSE = (1.0, 2.0, 0.3)
SNAP = (1.0, 2.0, 0.3, 0.0)


@dataclass
class Plan:
    arms: tuple = ("left",)
    grasp: dict = field(default_factory=lambda: dict(kind="pinch"))
    clearance_min_m: float = 0.03
    joint_margin_min_rad: float = 0.2


@dataclass
class Refusal:
    code: str
    why: str
    evidence: dict


class Session(_Stub):
    def proposals_raw(self):
        return [dict(id=p["id"], label=p["label"], centroid=[0.5, 0.1, 0.8], extent=(0.08, 0.06, 0.10), yaw=0.2, mass_est=0.4) for p in self.props]


class Sim(_Sim):
    def __init__(self, pose=POSE):
        super().__init__(pose)
        self.m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body pos="0 0 1"><freejoint/><geom size=".05"/></body></worldbody></mujoco>')
        self.d = mujoco.MjData(self.m)


def _worker(props, planner, snap=SNAP, pose=POSE):
    link = PLK.PickLink(Session(props, snap), reach=None if planner is None else RQ.ReachQuery(planner))
    w = types.SimpleNamespace(pick=link, sim=Sim(pose))
    w.telemetry = dict(pick=link.telemetry(pose, 0.0, None, True))
    return w


def _final(w, timeout=5.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        out = PRC.final_replies(w)
        if out:
            return out[0]
        time.sleep(0.01)
    raise AssertionError("no final pick_reach_result")


def _nothing_selected(w):
    assert w.pick.ps.requested == [] and w.pick.q.qsize() == 0 and w.pick.status == "idle" and w.pick.last_reject == ""


def test_yes_flow_interim_then_final_and_nothing_selected():
    seen = {}

    def planner(m, d, t):
        seen["t"] = t
        return Plan()
    w = _worker(_props(), planner)
    r = PRC.handle(w, dict(type="pick_reach", text="can I pick the mug from here?", req=5))
    assert r["type"] == "pick_reach_result" and r["status"] == "PLANNING" and r["answer"] is None and r["chosen_id"] == 1 and r["req"] == 5
    w.pick.pre_tick(w.sim, True, ep_state=None, ready=True)               # sim thread: drains the queue, snapshots, submits
    f = _final(w)
    assert f["type"] == "pick_reach_result" and f["status"] == "CHOSEN" and f["answer"] == "YES" and f["chosen_id"] == 1 and f["req"] == 5
    assert f["arms"] == ["left"] and f["grasp"] == dict(kind="pinch") and f["clearance_min_m"] == 0.03 and f["joint_margin_min_rad"] == 0.2
    _nothing_selected(w)
    t, (c, s) = seen["t"], (math.cos(0.3), math.sin(0.3))                  # robot-frame centroid -> world via the SCAN base pose
    assert all(abs(a - b) < 1e-9 for a, b in zip(t["center"], (1.0 + c * 0.5 - s * 0.1, 2.0 + s * 0.5 + c * 0.1, 0.8 + 0.5 * BE.LIFT_ENC_RES_M)))
    gx, gz = BE.POSE_RES_M, BE.LIFT_ENC_RES_M                              # USER 2026-12-09: the box is grown by the pose error since the scan (at rest: the floors)
    assert all(abs(a - b) < 1e-12 for a, b in zip(t["half_extents"], (0.04 + gx, 0.03 + gx, 0.05 + 0.5 * gz))) and abs(t["yaw"] - 0.5) < 1e-9 and t["mass_kg"] == (0.4, 0.4) and t["name"] == "mug"


def test_no_flow_carries_refusal_and_binding():
    w = _worker(_props(), lambda m, d, t: Refusal("UNREACHABLE", "target 0.31 m beyond the reach", dict(shortfall_m=0.31)))
    PRC.handle(w, dict(text="reach the bottle"))
    w.pick.pre_tick(w.sim, True, ep_state=None, ready=True)
    f = _final(w)
    assert f["answer"] == "NO" and f["chosen_id"] == 2 and f["refusal"]["code"] == "UNREACHABLE" and f["refusal"]["binding"] == dict(name="shortfall_m", value=0.31)
    _nothing_selected(w)


def test_unknown_when_planner_missing():
    def planner(m, d, t):
        raise RQ.PlannerUnavailable("pick planner needs NERO arms")
    w = _worker(_props(), planner)
    PRC.handle(w, dict(text="the mug"))
    w.pick.pre_tick(w.sim, True, ep_state=None, ready=True)
    f = _final(w)
    assert f["answer"] == "UNKNOWN" and "NERO arms" in f["why"]


def test_no_final_without_the_sim_thread_snapshot():
    w = _worker(_props(), lambda m, d, t: Plan())
    PRC.handle(w, dict(text="the mug"))
    time.sleep(0.2)
    assert PRC.final_replies(w) == []                                       # queued only: the sim thread has not snapshotted yet


def test_immediate_unknown_for_no_match_ambiguous_no_scan():
    w = _worker(_props(), lambda m, d, t: Plan())
    r = PRC.handle(w, dict(text="can I pick the spoon from here"))
    assert r["status"] == "NO_MATCH" and r["answer"] == "UNKNOWN" and r["chosen_id"] is None and w.pick.q.qsize() == 0
    w2 = _worker(_props() + [dict(id=3, label="mug", box2d=[400, 90, 440, 150], mode="single", arm="right", feasible=True, why="")], lambda m, d, t: Plan())
    r = PRC.handle(w2, dict(text="can I pick the mug"))
    assert r["status"] == "AMBIGUOUS" and r["answer"] == "UNKNOWN" and w2.pick.q.qsize() == 0
    w3 = _worker([], lambda m, d, t: Plan())
    r = PRC.handle(w3, dict(text="the mug"))
    assert r["status"] == "NO_SCAN" and r["answer"] == "UNKNOWN" and w3.pick.q.qsize() == 0
    assert PRC.handle(types.SimpleNamespace(pick=None), dict(text="mug"))["why"] == "not a pick task"


def test_no_reach_planner_wired_a_running_pick_and_a_busy_query():
    w = _worker(_props(), None)
    r = PRC.handle(w, dict(text="the mug"))
    assert r["answer"] == "UNKNOWN" and "no reach planner" in r["why"] and w.pick.q.qsize() == 0
    w = _worker(_props(), lambda m, d, t: Plan())
    w.pick.status = "executing"
    r = PRC.handle(w, dict(text="the mug"))
    assert r["answer"] == "UNKNOWN" and "pick is running" in r["why"] and w.pick.q.qsize() == 0
    import threading
    gate = threading.Event()
    w = _worker(_props(), lambda m, d, t: gate.wait(5) and Plan())
    PRC.handle(w, dict(text="the mug"))
    w.pick.pre_tick(w.sim, True, ep_state=None, ready=True)
    r = PRC.handle(w, dict(text="the mug"))
    assert r["answer"] == "UNKNOWN" and "still running" in r["why"]
    gate.set()
    assert _final(w)["answer"] == "YES"


def test_text_is_clipped():
    w = _worker(_props(), lambda m, d, t: Plan())
    assert len(PRC.handle(w, dict(text="mug " * 500))["text"]) <= PRC.MAX_TEXT
