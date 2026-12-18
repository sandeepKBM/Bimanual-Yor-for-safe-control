"""PickSession.cancel() while the plan job runs: the plan that finishes afterwards must not start the skill.
No MuJoCo model: the planner pieces are stubbed and the plan job is held on an Event."""
import threading
import types

import numpy as np

from world_model.v2.executor.house.pick import session as SE, skill as SK


def _session(monkeypatch, gate, entered):
    def plan_single(scr, obj, arm_order, **kw):
        entered.set()
        assert gate.wait(5.0)
        return types.SimpleNamespace(arms=list(arm_order), note="", ik={})

    monkeypatch.setattr(SK, "plan_single", plan_single)
    monkeypatch.setattr(SK, "Scratch", lambda *a, **k: None)
    monkeypatch.setattr(SE, "types_sim", lambda snap: None)
    s = SE.PickSession()
    s.refresh_decisions = lambda: None
    plan = types.SimpleNamespace(mode="single", arm="left", why="", to_json=lambda: {})
    s._props = [dict(id=1, extent=(0.05, 0.05, 0.1), centroid=np.zeros(3), yaw=0.0, top_z=0.9, base_z=0.8, _plan=plan)]
    s._snap = {}
    return s


def test_cancel_during_planning_discards_the_plan(monkeypatch):
    gate, entered = threading.Event(), threading.Event()
    s = _session(monkeypatch, gate, entered)
    assert s.request(1)
    assert entered.wait(5.0)                 # the plan job is running
    s.cancel()
    assert s._status == "idle"
    gate.set()
    s._plan_fut.result(timeout=5.0)
    assert s._status == "idle", s._status    # not 'ready'
    assert s._wp is None
    s.step(types.SimpleNamespace())          # the sim tick must not start a skill
    assert s._skill is None


def test_plan_without_cancel_becomes_ready(monkeypatch):
    gate, entered = threading.Event(), threading.Event()
    s = _session(monkeypatch, gate, entered)
    gate.set()
    assert s.request(1)
    s._plan_fut.result(timeout=5.0)
    assert s._status == "ready" and s._wp is not None, (s._status, s._error)


def test_new_request_after_cancel_plans_normally(monkeypatch):
    gate, entered = threading.Event(), threading.Event()
    s = _session(monkeypatch, gate, entered)
    assert s.request(1)
    assert entered.wait(5.0)
    s.cancel()
    gate.set()
    s._plan_fut.result(timeout=5.0)
    assert s.request(1)
    s._plan_fut.result(timeout=5.0)
    assert s._status == "ready" and s._wp is not None, (s._status, s._error)


def _counting_session(monkeypatch, gate, entered):
    """plan_single blocks on `gate` in its FIRST call only and tags the plan with its call number."""
    s = _session(monkeypatch, gate, entered)
    calls = []

    def plan_single(scr, obj, arm_order, **kw):
        calls.append(len(calls) + 1)
        n = calls[-1]
        if n == 1:
            entered.set()
            assert gate.wait(5.0)
        return types.SimpleNamespace(arms=[f"call{n}"], note="", ik={})

    monkeypatch.setattr(SK, "plan_single", plan_single)
    return s, calls


def test_request_right_after_cancel_is_accepted_and_only_the_new_plan_commits(monkeypatch):
    gate, entered = threading.Event(), threading.Event()
    s, calls = _counting_session(monkeypatch, gate, entered)
    assert s.request(1)
    assert entered.wait(5.0)                 # plan job 1 is running (blocked)
    old_fut = s._plan_fut
    s.cancel()
    assert s.request(1) is True              # not refused although job 1 has not ended
    assert s._status == "planning" and s._plan_fut is not old_fut
    gate.set()
    s._plan_fut.result(timeout=5.0)
    old_fut.result(timeout=5.0)
    assert s._status == "ready" and s._wp.arms == ["call2"], (s._status, s._wp)
    assert calls == [1, 2]
    assert s._events.count("plan discarded (cancelled)") == 1


def test_repeated_cancel_request_queues_no_extra_planning_work(monkeypatch):
    gate, entered = threading.Event(), threading.Event()
    s, calls = _counting_session(monkeypatch, gate, entered)
    assert s.request(1)
    assert entered.wait(5.0)
    for _ in range(3):                       # cancel / re-select while job 1 still runs: queued jobs go stale
        s.cancel()
        assert s.request(1)
    live = s._plan_fut
    gate.set()
    live.result(timeout=5.0)
    assert calls == [1, 2], calls            # job 1 (discarded) + the last request; the stale queued jobs did no planning
    assert s._status == "ready" and s._wp.arms == ["call2"]


def test_a_live_plan_still_blocks_a_second_request(monkeypatch):
    gate, entered = threading.Event(), threading.Event()
    s, calls = _counting_session(monkeypatch, gate, entered)
    assert s.request(1)
    assert entered.wait(5.0)
    assert s.request(1) is False             # not cancelled: the current plan job is live
    gate.set()
    s._plan_fut.result(timeout=5.0)
    assert calls == [1]
