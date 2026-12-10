"""PickLink with a FAKE PickSession (no MuJoCo): thread rule, interlock, select rules, cancel-on-stop, stale, telemetry."""
import dataclasses
import json
import threading

import numpy as np

from world_model.v2.backends.house.teleop.web import pick_link as PL


@dataclasses.dataclass
class Cmd:
    twist: np.ndarray = dataclasses.field(default_factory=lambda: np.array([0.3, 0.1, 0.2]))
    lift_v: float = 0.05
    jog: np.ndarray = dataclasses.field(default_factory=lambda: np.ones(6))
    grasp: bool = True
    release: bool = False


class FakeSim:
    def __init__(self):
        self.p = [1.0, 2.0, 0.5]
        self.lift = 0.30

    def pose(self):
        return np.array(self.p)

    def lift_actual(self):
        return self.lift


class FakePS:
    def __init__(self):
        self.calls, self.threads = [], set()
        self.status, self.selected, self.error = "idle", None, None
        self.props = []
        self.accept = True
        self.scan_busy = False
        self.pose = None
        self.resets = 0
        self.scan_serial = 0

    def propose_busy(self):
        return self.scan_busy

    def proposals_pose(self):
        return self.pose

    def reset(self):
        self.resets += 1
        self.props, self.pose, self.selected, self.error, self.status = [], None, None, None, "idle"

    def _c(self, name, *a):
        self.calls.append((name,) + a)
        self.threads.add(threading.get_ident())

    def propose(self, sim, blocking=True, timeout=120.0):
        self._c("propose", blocking)
        self.scan_serial += 1
        self.pose = (*[float(v) for v in sim.pose()[:3]], float(sim.lift_actual()))
        self.props = [dict(id=1, box2d=(10, 20, 30, 40), label="mug", mode="single", arm="left", feasible=True, why="", extra=1),
                      dict(id=2, box2d=(50, 20, 80, 40), label="crate", mode="infeasible", arm=None, feasible=False, why="too wide")]
        return self.props

    def proposals(self):
        return list(self.props)

    def request_with_snapshot(self, sim, i):
        self._c("request", i)
        if not self.accept:
            return False
        self.selected, self.status = i, "planning"
        return True

    def cancel(self):
        self._c("cancel")
        self.status = "cancelling" if self.status in ("planning", "ready", "executing") else "idle"

    def step(self, sim):
        self._c("step")

    def state(self):
        return dict(status=self.status, selected=self.selected, error=self.error, backend="mock", planner="rule", skill=None,
                    proposals=[dict(p) for p in self.props])

    def close(self):
        self._c("close")


def make():
    ps, sim = FakePS(), FakeSim()
    return PL.PickLink(ps), ps, sim


def tick(link, sim, enabled=True, **kw):
    link.pre_tick(sim, enabled, ep_state=kw.pop("ep_state", "ACTIVE"), **kw)


def scan(link, sim):
    link.enqueue_propose()
    tick(link, sim)


def test_queue_is_drained_only_by_the_sim_thread():
    link, ps, sim = make()
    t = threading.Thread(target=lambda: (link.enqueue_propose(), link.enqueue_select(1), link.enqueue_cancel()))
    t.start(); t.join()
    assert ps.calls == []                                         # handler threads touched nothing
    me = threading.get_ident()
    tick(link, sim)
    assert [c[0] for c in ps.calls] == ["propose", "cancel"] or ps.calls[0] == ("propose", False)
    assert ps.threads == {me} and ps.calls[0] == ("propose", False)       # non-blocking propose, on this thread


def test_interlock_zeroes_motion_only_while_running_and_does_not_mutate():
    link, ps, sim = make()
    for stt, zero in (("idle", False), ("planning", True), ("ready", True), ("executing", True), ("cancelling", True), ("recovering", True), ("holding", False), ("failed", False), ("done", False)):
        ps.status = stt
        tick(link, sim)
        c = Cmd()
        out = link.interlock(c)
        if zero:
            assert not out.twist.any() and out.lift_v == 0 and not out.jog.any() and out.grasp is True and out.release is False
            assert c.twist.any() and c.lift_v == 0.05 and c.jog.all()          # original untouched
        else:
            assert out is c


def test_select_accept_and_reject_rules():
    link, ps, sim = make()
    link.enqueue_select(1); tick(link, sim)
    assert link.last_reject.startswith("no proposal") and not [c for c in ps.calls if c[0] == "request"]
    scan(link, sim)
    link.enqueue_select(2); tick(link, sim)
    assert link.last_reject == "infeasible: too wide"
    link.enqueue_select(1); tick(link, sim, enabled=False)
    assert link.last_reject == "not armed"
    link.enqueue_select(1); tick(link, sim, ep_state="IDLE")
    assert link.last_reject.startswith("episode not active")
    link.enqueue_select(1); tick(link, sim, ready=False)
    assert link.last_reject == "not ready"
    ps.status = "executing"
    link.enqueue_select(1); tick(link, sim)
    assert link.last_reject == "pick busy (executing)"
    ps.status = "idle"; tick(link, sim)
    assert link._touched                                                  # a pick ran since the scan: stale until the next scan
    link.enqueue_select(1); tick(link, sim)
    assert link.last_reject.startswith("stale")
    scan(link, sim)                                                       # rescan from the same pose: the serial makes it a new scan
    sim.p[0] += 0.05
    link.enqueue_select(1); tick(link, sim)
    assert link.last_reject.startswith("stale") and "mm" in link.last_reject
    assert not [c for c in ps.calls if c[0] == "request"]
    sim.p[0] -= 0.05
    scan(link, sim)                                                       # the path walked is kept (0.1 m): only a new scan is fresh again
    ps.accept = False
    link.enqueue_select(1); tick(link, sim)
    assert link.last_reject.startswith("session refused")
    ps.accept = True
    link.enqueue_select(1); tick(link, sim)
    assert link.last_reject == "" and ("request", 1) in ps.calls and ps.status == "planning"


def test_select_allowed_from_idle_and_failed_and_without_episode():
    for stt in ("idle", "failed"):                                       # a failed pick is not terminal: retry works
        link, ps, sim = make()
        scan(link, sim)
        ps.status = stt
        link.enqueue_select(1); tick(link, sim, ep_state=None)           # --episode off
        assert ("request", 1) in ps.calls, stt


def test_select_refused_while_an_object_is_held():
    for stt in ("holding", "done"):
        link, ps, sim = make()
        scan(link, sim)
        ps.status = stt
        link.enqueue_select(1); tick(link, sim, ep_state=None)
        assert not [c for c in ps.calls if c[0] == "request"], stt
        assert "release" in link.last_reject and link.last_reject.startswith("object held"), link.last_reject


def test_ready_flag_matches_what_select_accepts():
    for stt in ("idle", "failed", "holding", "done", "planning", "ready", "executing", "cancelling"):
        link, ps, sim = make()
        scan(link, sim)
        ps.status = stt
        flag = link.telemetry(sim.pose(), sim.lift, "ACTIVE", True)["ready_to_pick"]
        link.enqueue_select(1); tick(link, sim)
        accepted = ("request", 1) in ps.calls
        assert flag == accepted == (stt in ("idle", "failed")), (stt, flag, accepted)


def test_scan_is_gated_like_select():
    for kw, why in ((dict(enabled=False), "not armed"), (dict(ep_state="IDLE"), "episode not active (IDLE)"), (dict(ep_state="OUTCOME"), "episode not active (OUTCOME)"),
                    (dict(ready=False), "not ready")):
        link, ps, sim = make()
        link.enqueue_propose(); tick(link, sim, **kw)
        assert not [c for c in ps.calls if c[0] == "propose"], kw
        assert link.last_reject == why and link.snap_pose is None
        assert link.telemetry(sim.pose(), sim.lift, "ACTIVE", True)["last_reject"] == why
    link, ps, sim = make()
    link.enqueue_propose(); tick(link, sim, ep_state=None)                # --episode off: allowed
    assert ("propose", False) in ps.calls and link.last_reject == ""


def test_scan_refused_while_a_pick_runs():
    for stt in ("planning", "ready", "executing", "cancelling"):
        link, ps, sim = make()
        ps.status = stt
        link.enqueue_propose(); tick(link, sim)
        assert not [c for c in ps.calls if c[0] == "propose"] and link.last_reject == f"pick busy ({stt})"


def test_dropped_scan_keeps_the_pose_of_the_scan_that_runs():
    link, ps, sim = make()
    scan(link, sim)
    assert link.snap_pose == (1.0, 2.0, 0.5, 0.30)
    ps.scan_busy = True                                                   # second scan request while one runs (base has moved)
    sim.p[0] += 0.5
    scan(link, sim)
    assert [c for c in ps.calls if c[0] == "propose"] == [("propose", False)]
    assert link.last_reject == "scan already running"
    assert link.snap_pose == (1.0, 2.0, 0.5, 0.30)                        # still the pose behind the boxes on screen
    assert link.telemetry(sim.pose(), sim.lift, "ACTIVE", True)["stale"] is True
    assert link.telemetry(sim.pose(), sim.lift, "ACTIVE", True)["scanning"] is True


def test_selected_id_missing_from_a_rescan_is_refused():
    link, ps, sim = make()
    scan(link, sim)
    ps.props = [p for p in ps.props if p["id"] != 1]                      # rescan no longer shows object 1
    link.enqueue_select(1); tick(link, sim)
    assert link.last_reject == "no proposal 1" and not [c for c in ps.calls if c[0] == "request"]


def test_failure_help_for_every_code():
    for code in ("UNREACHABLE", "COLLISION", "NO_GRASP", "SLIP", "TIMEOUT", "CANCELLED", "PLAN_ERROR", "INFEASIBLE", "UNAVAILABLE"):
        h = PL.fail_help(f"{code}: raw text")
        assert h["code"] == code and h["message"] and h["action"] and h["message"] != "The pick failed.", code
    assert PL.fail_help("NO_GRASP: x")["action"] == "Rescan and select again."
    assert PL.fail_help("WEIRD: x")["code"] == "WEIRD" and PL.fail_help(None) is None and PL.fail_help("") is None
    link, ps, sim = make()
    ps.status, ps.error = "failed", "NO_GRASP: fingers closed on nothing (gap 0.1 mm)"
    t = link.telemetry(sim.pose(), sim.lift, "ACTIVE", True)
    assert t["error"].startswith("NO_GRASP") and t["error_help"]["code"] == "NO_GRASP" and "jaws" in t["error_help"]["message"].lower()
    ps.status, ps.error = "idle", None
    assert link.telemetry(sim.pose(), sim.lift, "ACTIVE", True)["error_help"] is None
    json.dumps(t, allow_nan=False)


def test_reset_restores_the_pick_state():
    link, ps, sim = make()
    scan(link, sim)
    link.enqueue_select(1); tick(link, sim)
    assert link.status == "planning" and link.interlock(Cmd()).twist.any() == False
    link.enqueue_select(1)                                                # queued but not yet drained
    link.last_reject = "x"
    link.reset()
    assert ps.resets == 1 and link.q.empty() and link.snap_pose is None and link.last_reject == "" and link.status == "idle"
    c = Cmd()
    assert link.interlock(c) is c                                         # interlock released
    t = link.telemetry(sim.pose(), sim.lift, "ACTIVE", True)
    assert t["proposals"] == [] and t["selected"] is None and t["status"] == "idle" and t["stale"] is False and t["ready_to_pick"] is False


def test_interlock_released_on_every_exit_from_running():
    for end in ("holding", "done", "failed", "idle"):                    # HOLD / done / failed / cancelled-and-retreated
        link, ps, sim = make()
        ps.status = "executing"
        tick(link, sim)
        assert link.interlock(Cmd()).twist.any() == False
        ps.status = end
        link.step(sim)
        c = Cmd()
        assert link.interlock(c) is c, end
    link, ps, sim = make()                                                # cancel during planning: session goes straight to idle
    ps.status = "planning"
    tick(link, sim)
    link.enqueue_cancel(); ps.cancel = lambda: setattr(ps, "status", "idle")
    tick(link, sim)
    c = Cmd()
    assert link.interlock(c) is c


def test_stop_paths_cancel_a_running_pick_with_precedence_over_interlock():
    for kw in (dict(enabled=False), dict(latched=True), dict(watchdog=True)):
        link, ps, sim = make()
        ps.status = "planning"
        tick(link, sim, **kw)
        assert ps.status == "cancelling" and link.interlock(Cmd()).twist.any() == False      # still held at zero while retreating
        link.enqueue_select(1)
        tick(link, sim, **kw)
        assert not [c for c in ps.calls if c[0] == "request"]
    link, ps, sim = make()
    ps.status = "executing"
    tick(link, sim)
    link.on_disconnect()
    assert ps.status == "cancelling"


def test_cancel_request_and_cancel_on_stop_conditions():
    link, ps, sim = make()
    ps.status = "executing"
    link.enqueue_cancel(); tick(link, sim)
    assert ps.calls.count(("cancel",)) == 1
    for kw in (dict(enabled=False), dict(latched=True), dict(watchdog=True)):
        link, ps, sim = make()
        ps.status = "executing"
        tick(link, sim, **kw)
        assert ps.calls.count(("cancel",)) == 1 and ps.status == "cancelling", kw
        tick(link, sim, **kw)                                           # already cancelling: no repeated cancel
        assert ps.calls.count(("cancel",)) == 1
    link, ps, sim = make()
    ps.status = "holding"                                                 # holding is not a running skill: disarm does not drop the object
    tick(link, sim, enabled=False)
    assert ("cancel",) not in ps.calls
    link, ps, sim = make()
    ps.status = "planning"
    tick(link, sim)
    link.on_disconnect()
    assert ps.calls.count(("cancel",)) == 1


def test_stale_is_accumulated_estimate_error_not_fixed_thresholds():
    """USER 2026-12-09 ("everything should"): box_error.py -- growth = max(1 mm, 2 sigma of the relative pose error since the scan), stale when it exceeds CLEARANCE_MIN (5 mm)."""
    from world_model.v2.backends.house.teleop.web import box_error as BE
    link, ps, sim = make()
    scan(link, sim)
    assert not link.is_stale(sim.pose(), sim.lift)
    g0 = link.growth(sim.pose())
    assert g0["xy"] == BE.POSE_RES_M and g0["z"] == BE.LIFT_ENC_RES_M            # at rest: the stated floors, never 0
    assert not link.is_stale([1.0, 2.0, 0.5], 0.30 + 0.25)                      # a lift change (scan lift lowered / returned) is not a reason
    assert not link.is_stale([1.0 + 0.010, 2.0, 0.5], 0.30)                     # 1 cm (the old rule's limit was 2 cm; the new one is 2 sigma of the drift model)
    assert link.is_stale([1.0 + 0.015, 2.0, 0.5], 0.30)
    assert not link.is_stale([1.0, 2.0, 0.5 + np.radians(1.1)], 0.30)           # 1.1 deg rotates the boxes by ~2 mm at 1 m: absorbed (old rule: stale)
    assert link.is_stale([1.0, 2.0, 0.5 + np.radians(20)], 0.30)
    assert link.is_stale([1.0, 2.0, 0.5 + 2 * np.pi - 0.5 * np.pi], 0.30)       # yaw wraps: 90 deg
    assert not link.is_stale([1.0, 2.0, 0.5 + 2 * np.pi], 0.30)
    assert "mm" in link.stale_reason([1.0 + 0.05, 2.0, 0.5])
    g = link.growth([1.0 + 0.010, 2.0, 0.5])
    assert BE.POSE_RES_M < g["xy"] <= BE.ABSORB_M
    # (b) the object may have moved: a pick skill ran since the scan -> stale until the next scan
    ps.status = "executing"; tick(link, sim); ps.status = "idle"; tick(link, sim)
    assert link.is_stale(sim.pose(), sim.lift) and "moved" in link.stale_reason(sim.pose())
    scan(link, sim); ps.pose = (1.0, 2.0, 0.5, 0.31); tick(link, sim)           # a new scan commits (new pose tuple) -> fresh again
    assert not link.is_stale(sim.pose(), sim.lift)


def test_growth_uses_the_path_walked_not_only_the_displacement():
    link, ps, sim = make()
    scan(link, sim)
    for k in range(1, 5):                                                  # out 0.2 m and back: displacement 0, path 0.8 m
        sim.p[0] += 0.05; tick(link, sim)
    for k in range(4):
        sim.p[0] -= 0.05; tick(link, sim)
    assert link.growth(sim.pose())["d"] > 0.39 and link.is_stale(sim.pose(), sim.lift)


def test_telemetry_keys_ready_flag_and_json():
    link, ps, sim = make()
    t = link.telemetry(sim.pose(), sim.lift, "ACTIVE", True)
    assert t["proposals"] == [] and t["ready_to_pick"] is False and t["snap_pose"] is None and t["frame"] == [640, 360]
    scan(link, sim)
    t = link.telemetry(sim.pose(), sim.lift, "ACTIVE", True)
    assert set(t) == {"status", "selected", "error", "skill", "proposals", "frame", "snap_pose", "stale", "stale_reason", "growth", "scan_note", "ready_to_pick", "last_reject", "backend", "planner", "error_help", "scanning"}
    assert set(t["proposals"][0]) == {"id", "label", "box2d", "mode", "arm", "feasible", "why"} and t["proposals"][0]["box2d"] == [10, 20, 30, 40]
    assert t["ready_to_pick"] is True and t["stale"] is False and t["snap_pose"] == [1.0, 2.0, 0.5, 0.30]
    assert link.telemetry(sim.pose(), sim.lift, "IDLE", True)["ready_to_pick"] is False
    assert link.telemetry(sim.pose(), sim.lift, "ACTIVE", False)["ready_to_pick"] is False
    assert link.telemetry([1.1, 2.0, 0.5], sim.lift, "ACTIVE", True)["ready_to_pick"] is False       # stale
    ps.status = "executing"
    assert link.telemetry(sim.pose(), sim.lift, "ACTIVE", True)["ready_to_pick"] is False
    ps.status = "idle"
    ps.props[0]["feasible"] = False
    assert link.telemetry(sim.pose(), sim.lift, "ACTIVE", True)["ready_to_pick"] is False
    ps.props[0]["feasible"] = True
    ps.props[0]["box2d"] = (np.float32(1.0), np.int64(2), float("nan"), 4)
    ps.error = "x"
    ps.status = "failed"
    t = link.telemetry(sim.pose(), sim.lift, None, True)
    json.dumps(t, allow_nan=False)
    assert t["proposals"][0]["box2d"] == [1.0, 2, None, 4]


def test_step_calls_session_step_and_refreshes_status():
    link, ps, sim = make()
    link.step(sim)
    assert ("step",) in ps.calls and link.status == "idle"


def test_recovering_is_interlocked_not_selectable_and_not_ready_and_stop_paths_do_not_cancel_again():
    link, ps, sim = make()
    scan(link, sim)
    ps.status = "recovering"
    ps.error = "NO_GRASP: close timed out"
    tick(link, sim)
    assert link.running() and link.interlock(Cmd()).twist.any() == False
    link.enqueue_select(1)
    tick(link, sim)
    assert not [c for c in ps.calls if c[0] == "request"] and link.last_reject.startswith("pick busy (recovering)")
    t = link.telemetry(sim.pose(), sim.lift, "ACTIVE", True)
    assert t["ready_to_pick"] is False and t["error_help"] is None
    for kw in (dict(enabled=False), dict(latched=True), dict(watchdog=True)):
        tick(link, sim, **kw)
    link.on_disconnect()
    assert ("cancel",) not in ps.calls and ps.status == "recovering"                     # the retreat is already running; no second cancel
    ps.status = "failed"
    tick(link, sim)
    c = Cmd()
    assert link.interlock(c) is c                                                        # released at failed
    assert link.telemetry(sim.pose(), sim.lift, "ACTIVE", True)["ready_to_pick"] is False   # the skill touched the object: rescan first (box_error.py rule b; FAIL_HELP says the same)
    scan(link, sim)
    assert link.telemetry(sim.pose(), sim.lift, "ACTIVE", True)["ready_to_pick"] is True
    link.enqueue_select(1)
    tick(link, sim)
    assert [c for c in ps.calls if c[0] == "request"]                                    # retry accepted


def test_scan_committed_between_ticks_is_not_stale_in_telemetry():
    """the scan worker commits boxes + their pose after pre_tick cached snap_pose; the telemetry of that same tick must carry both (it used to show boxes with
    snap_pose None and stale=True for one tick, so the smoke client saw 'stale' right after a scan at a stand-off)."""
    link, ps, sim = make()
    tick(link, sim)                                                        # cached snap_pose = None (nothing scanned yet)
    ps.props = [dict(id=1, label="bottle", feasible=None)]                 # the worker finishes now, after pre_tick
    ps.pose = (1.0, 2.0, 0.5, 0.30)
    t = link.telemetry(sim.pose(), sim.lift, "ACTIVE", True)
    assert t["stale"] is False and t["snap_pose"] == [1.0, 2.0, 0.5, 0.30]
    sim.p[0] += 0.05                                                       # base moves after the scan: now it is stale (rule unchanged)
    assert link.telemetry(sim.pose(), sim.lift, "ACTIVE", True)["stale"] is True


def test_scan_lift_sequence_records_scan_lift_and_leaves_the_stale_rule_alone():
    """opt-in scan lift: lower the lift, scan there, return it.  snap_pose[3] is the lift the scan used; after the return the 1 cm lift rule marks the boxes stale (reported, not loosened)."""
    ps, sim = FakePS(), FakeSim()
    link = PL.PickLink(ps, scan_lift=0.0)
    link.enqueue_propose(); tick(link, sim)
    assert ps.calls == [] and link._scan["phase"] == "down"                    # no scan yet: the lift has to arrive first
    assert link.interlock(Cmd()).lift_v < 0 and link.telemetry(sim.pose(), sim.lift, "ACTIVE", True)["scanning"] is True
    sim.lift = 0.10; tick(link, sim); assert ps.calls == []
    assert link.interlock(Cmd()).lift_v < 0
    sim.lift = 0.0; ps.scan_busy = True; tick(link, sim)                       # arrived: the scan starts (the fake commits at once; busy keeps the sequence in "scan")
    assert ps.calls == [("propose", False)] and link._scan["phase"] == "scan" and ps.pose[3] == 0.0
    assert link.interlock(Cmd()).lift_v == 0.0
    ps.scan_busy = False; tick(link, sim)
    assert link._scan["phase"] == "up" and link.interlock(Cmd()).lift_v > 0
    sim.lift = 0.30; tick(link, sim)
    assert link._scan is None
    t = link.telemetry(sim.pose(), sim.lift, "ACTIVE", True)
    assert t["snap_pose"][3] == 0.0 and t["stale"] is False and t["ready_to_pick"] is True   # the lift is not a staleness reason any more (box_error.py)
    assert t["growth"]["xy_mm"] == 1.0 and t["growth"]["z_mm"] == 1.0
    # at the scan lift already (or scan_lift=None): one plain scan, no sequence
    ps2, sim2 = FakePS(), FakeSim(); sim2.lift = 0.0
    link2 = PL.PickLink(ps2, scan_lift=0.0); link2.enqueue_propose(); tick(link2, sim2)
    assert ps2.calls == [("propose", False)] and link2._scan is None


def test_scan_lift_stall_scans_where_the_lift_stopped_and_gives_up_returning():
    """a hand on the furniture can stop the lowering (h5 dining: the lift never reached 0.0): after 3 s of no motion the scan runs at the reached lift; a stalled return ends the sequence."""
    ps, sim = FakePS(), FakeSim()
    link = PL.PickLink(ps, scan_lift=0.0)
    link.enqueue_propose(); tick(link, sim)
    sim.lift = 0.036
    for _ in range(PL.SCAN_STALL_TICKS + 2):
        tick(link, sim)
    assert ps.calls and ps.calls[0] == ("propose", False) and ps.pose[3] == 0.036 and "stalled" in link.scan_note
    tick(link, sim)
    assert link._scan["phase"] == "up"
    for _ in range(PL.SCAN_STALL_TICKS + 2):
        tick(link, sim)                                                    # the return does not move either
    assert link._scan is None


def test_scan_lift_empty_scan_falls_back_to_the_operator_lift():
    ps, sim = FakePS(), FakeSim()
    link = PL.PickLink(ps, scan_lift=0.0)
    link.enqueue_propose(); tick(link, sim)
    sim.lift = 0.0
    orig = ps.propose
    def empty(sim_, blocking=True, timeout=120.0):
        orig(sim_, blocking); ps.props = []; return ps.props
    ps.propose = empty
    tick(link, sim)                                                        # arrived: scan at 0.0, finds nothing
    tick(link, sim)
    assert link._scan["phase"] == "up" and "found no object" in link.scan_note
    sim.lift = 0.30; ps.propose = orig
    tick(link, sim)                                                        # back at the operator's lift: second scan there
    assert link._scan["phase"] == "scan" and [c for c in ps.calls if c[0] == "propose"].__len__() == 2 and ps.pose[3] == 0.30
    tick(link, sim); tick(link, sim)
    assert link._scan is None and link.telemetry(sim.pose(), sim.lift, "ACTIVE", True)["stale"] is False
