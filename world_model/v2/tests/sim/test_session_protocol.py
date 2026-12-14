"""PickSession protocol fixes: scan pose / busy, infeasible and vanished targets, reset.  No MuJoCo model (jobs stubbed)."""
import threading
import types
from concurrent.futures import Future

import numpy as np

from world_model.v2.executor.house.pick import session as SE, skill as SK


def _prop(i, feasible=True):
    plan = types.SimpleNamespace(mode="single" if feasible else "infeasible", arm="left", why="too wide", to_json=lambda: {})
    return dict(id=i, extent=(0.05, 0.05, 0.1), centroid=np.zeros(3), yaw=0.0, top_z=0.9, base_z=0.8, feasible=feasible, _plan=plan)


def _session(monkeypatch):
    monkeypatch.setattr(SK, "Scratch", lambda *a, **k: None)
    monkeypatch.setattr(SE, "types_sim", lambda snap: None)
    s = SE.PickSession()
    s.refresh_decisions = lambda: None
    s._snap = {}
    return s


def test_infeasible_proposal_cannot_be_requested(monkeypatch):
    s = _session(monkeypatch)
    s._props = [_prop(1, False)]
    assert s.request(1) is False and s._status == "idle"


def test_propose_while_scan_runs_is_dropped_and_pose_is_kept(monkeypatch):
    s = _session(monkeypatch)
    s._props_pose = (1.0, 2.0, 0.5, 0.3)
    s._fut_prop = Future()                                    # a scan that has not finished
    assert s.propose_busy()
    s._snap = "old"
    s.propose(types.SimpleNamespace(), blocking=False)       # sim is never read: the call is dropped
    assert s._snap == "old" and s.proposals_pose() == (1.0, 2.0, 0.5, 0.3)
    s._fut_prop.set_result(None)
    assert not s.propose_busy()


def test_plan_job_for_a_vanished_object_fails_cleanly(monkeypatch):
    s = _session(monkeypatch)
    s._props = []
    s._status = "planning"
    s._plan_job(_prop(7), {}, s._plan_gen)
    assert s._status == "failed" and s._error.startswith("UNAVAILABLE"), (s._status, s._error)


def test_reset_clears_everything_and_discards_a_running_plan(monkeypatch):
    gate, entered = threading.Event(), threading.Event()

    def plan_single(scr, obj, arm_order, **kw):
        entered.set()
        assert gate.wait(5.0)
        return types.SimpleNamespace(arms=list(arm_order), note="", ik={})

    monkeypatch.setattr(SK, "plan_single", plan_single)
    s = _session(monkeypatch)
    s._props = [_prop(1)]
    s._props_pose = (0, 0, 0, 0)
    s._error = "old"
    assert s.request(1) and entered.wait(5.0)
    s.reset()
    assert s._status == "idle" and s._sel is None and s._error is None and s.proposals() == [] and s.proposals_pose() is None
    gate.set()
    s._plan_fut.result(timeout=5.0)
    assert s._status == "idle" and s._wp is None              # the old plan did not commit
    s.step(types.SimpleNamespace())
    assert s._skill is None


class _FakeSkill:
    """a skill that fails in CLOSE then recovers: states CLOSE, RELEASE, RETREAT, FAILED (fail set from RELEASE on)."""

    def __init__(self, seq):
        self.seq, self.i, self.state, self.fail, self.cancelled = seq, -1, "TRANSIT", None, False
        self.wp = types.SimpleNamespace(mode="single")
        self.arms, self.furniture_contacts, self.timeline = ["left"], 0, []

    @property
    def recovering(self):
        return self.fail is not None and self.state in ("RELEASE", "RETREAT")

    def step(self, sim):
        self.i += 1
        self.state = self.seq[min(self.i, len(self.seq) - 1)]
        if self.state in ("RELEASE", "RETREAT", "FAILED"):
            self.fail = ("NO_GRASP", "close timed out")

    def cancel(self):
        self.cancelled = True

    def phase_info(self):
        return dict(state=self.state, fail=self.fail)


def test_failed_pick_reports_recovering_then_failed_and_a_retry_is_accepted(monkeypatch):
    s = _session(monkeypatch)
    s._skill = _FakeSkill(["CLOSE", "RELEASE", "RELEASE", "RETREAT", "RETREAT", "FAILED"])
    s._sel, s._status = 1, "executing"
    seq = []
    for _ in range(6):
        s.step(None)
        seq.append(s._status)
        if seq[-1] == "recovering":
            assert s._error == "NO_GRASP: close timed out"
    assert seq == ["executing", "recovering", "recovering", "recovering", "recovering", "failed"], seq
    assert s._skill is None and s._error == "NO_GRASP: close timed out"
    s._props = [_prop(1)]
    s._snap = {}
    s._ex.shutdown(wait=False)
    # a retry from `failed` passes the guard of request(): it only needs a feasible proposal and no running skill / plan
    s._ex = types.SimpleNamespace(submit=lambda *a, **k: Future())
    assert s.request(1) is True and s._status == "planning"


def test_cancel_during_recovery_keeps_the_status_and_the_retreat(monkeypatch):
    s = _session(monkeypatch)
    sk = _FakeSkill(["RELEASE", "RELEASE", "RETREAT", "FAILED"])
    s._skill, s._sel, s._status = sk, 1, "executing"
    s.step(None)
    assert s._status == "recovering"
    s.cancel()
    assert sk.cancelled and s._status == "recovering"                    # not "cancelling": the retreat just continues
    for _ in range(3):
        s.step(None)
    assert s._status == "failed" and s._skill is None


def _scan_session(monkeypatch, gate, entered):
    """propose() with the render / geometry stubbed: scan k blocks (scan 1 only) then returns one proposal with id k."""
    monkeypatch.setattr(SE.mujoco, "MjData", lambda m: None)
    monkeypatch.setattr(SE.mujoco, "mj_copyData", lambda *a: None)
    monkeypatch.setattr(SE.PR, "instance_masks", lambda cam, frame: None)
    monkeypatch.setattr(SE.PR, "proposals_from_frame", lambda frame: [])
    s = _session(monkeypatch)
    s.n_fuse = 1
    s._ensure_cam = lambda snap: types.SimpleNamespace(d=None, m=None, render=lambda sn, seed=0: {})
    s._snapshot_pose = lambda snap: None
    scans = []

    def finish(raw, frame, snap):
        scans.append(len(scans) + 1)
        k = scans[-1]
        if k == 1:
            entered.set()
            assert gate.wait(5.0)
        return [dict(id=k, centroid=np.zeros(3), box2d=(0, 0, 1, 1))]

    s._finish = finish
    sim = types.SimpleNamespace(m=None, d=None, pose=lambda: np.zeros(3), lift_actual=lambda: 0.0, t=0.0, robot_geom=[True], ctl=None)
    return s, sim, scans


def test_reset_during_a_scan_drops_that_scans_proposals(monkeypatch):
    gate, entered = threading.Event(), threading.Event()
    s, sim, scans = _scan_session(monkeypatch, gate, entered)
    s.propose(sim, blocking=False)
    assert entered.wait(5.0)                  # scan 1 is in flight
    old = s._fut_prop
    s.reset()
    assert s.proposals() == [] and s.proposals_pose() is None
    gate.set()
    old.result(timeout=5.0)
    assert s.proposals() == [] and s.proposals_pose() is None, s.proposals()     # the pre-reset scan never publishes


def test_propose_after_reset_starts_a_new_scan_and_never_returns_pre_reset_proposals(monkeypatch):
    gate, entered = threading.Event(), threading.Event()
    s, sim, scans = _scan_session(monkeypatch, gate, entered)
    s.propose(sim, blocking=False)
    assert entered.wait(5.0)
    old = s._fut_prop
    s.reset()
    assert not s.propose_busy()               # the discarded scan is not "busy"
    assert s.propose(sim, blocking=False) == []     # a new scan is queued; nothing published yet
    assert s._fut_prop is not old
    gate.set()
    s._fut_prop.result(timeout=5.0)
    old.result(timeout=5.0)
    assert [p["id"] for p in s.proposals()] == [2], s.proposals()
    assert scans == [1, 2]


def test_a_scan_queued_before_reset_does_no_work(monkeypatch):
    gate, entered = threading.Event(), threading.Event()
    s, sim, scans = _scan_session(monkeypatch, gate, entered)
    s.propose(sim, blocking=False)
    assert entered.wait(5.0)
    s.reset()
    s.propose(sim, blocking=False)            # scan 2 (current generation) queued behind scan 1
    s.reset()
    s.propose(sim, blocking=False)            # scan 3 queued; scan 2 is now stale
    last = s._fut_prop
    gate.set()
    last.result(timeout=5.0)
    assert scans == [1, 2], scans             # scan 1 ran (already running), scan 2 skipped, scan 3 ran as the 2nd _finish call
    assert [p["id"] for p in s.proposals()] == [2]
