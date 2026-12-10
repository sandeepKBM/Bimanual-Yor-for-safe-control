"""pick_query protocol: the server handler picks an id, the ordinary select gates (armed, feasible, not stale) still decide.
No MuJoCo model, no server, no VLM: a stub session behind the real PickLink."""
import queue
import types

from world_model.v2.backends.house.teleop.web import pick_link as PLK
from world_model.v2.runs.house.teleop.web import pick_query as PQY

POSE = (1.0, 2.0, 0.3)


class StubSession:
    def __init__(self, props, snap=(1.0, 2.0, 0.3, 0.0)):
        self.props, self.snap, self.requested = props, snap, []

    def proposals(self):
        return self.props

    def proposals_pose(self):
        return self.snap if self.props else None

    def state(self):
        return dict(status="idle", selected=None, error=None, proposals=self.props)

    def propose_busy(self):
        return False

    def request_with_snapshot(self, sim, i):
        self.requested.append(i)
        return True

    def cancel(self):
        pass


class Sim:
    def __init__(self, pose=POSE):
        self._pose = pose

    def pose(self):
        return self._pose

    def lift_actual(self):
        return 0.0


def _props(feasible=True):
    return [dict(id=1, label="mug", box2d=[80, 90, 120, 150], mode="single", arm="left", feasible=feasible, why="" if feasible else "too wide"),
            dict(id=2, label="bottle", box2d=[480, 90, 520, 150], mode="single", arm="right", feasible=True, why="")]


def _worker(props, snap=(1.0, 2.0, 0.3, 0.0), pose=POSE):
    link = PLK.PickLink(StubSession(props, snap))
    w = types.SimpleNamespace(pick=link, sim=Sim(pose))
    w.telemetry = dict(pick=link.telemetry(pose, 0.0, None, True))         # what the HUD (and the handler) sees
    return w


def _tick(w, enabled=True):
    w.pick.pre_tick(w.sim, enabled, ep_state=None, ready=True)


def test_chosen_goes_through_select_and_starts_the_pick():
    w = _worker(_props())
    r = PQY.handle(w, dict(type="pick_query", text="the mug"))
    assert r["type"] == "pick_query_result" and r["status"] == "CHOSEN" and r["chosen_id"] == 1
    assert w.pick.q.qsize() == 1                                        # queued, not started: the sim thread decides
    _tick(w)
    assert w.pick.ps.requested == [1] and w.pick.last_reject == ""


def test_stale_scan_is_refused_by_the_select_gate():
    w = _worker(_props(), snap=(1.0, 2.0, 0.3, 0.0), pose=(1.5, 2.0, 0.3))   # base moved 0.5 m since the scan
    r = PQY.handle(w, dict(text="mug"))
    assert r["status"] == "CHOSEN" and r["chosen_id"] == 1                 # the matcher does not know about staleness
    _tick(w)
    assert w.pick.ps.requested == [] and w.pick.last_reject.startswith("stale proposals")


def test_not_armed_is_refused():
    w = _worker(_props())
    PQY.handle(w, dict(text="mug"))
    _tick(w, enabled=False)
    assert w.pick.ps.requested == [] and w.pick.last_reject == "not armed"


def test_infeasible_is_refused():
    w = _worker(_props(feasible=False))
    assert PQY.handle(w, dict(text="mug"))["status"] == "CHOSEN"
    _tick(w)
    assert w.pick.ps.requested == [] and w.pick.last_reject.startswith("infeasible: too wide")


def test_non_answers_queue_nothing():
    w = _worker(_props())
    for text, status in (("banana", "NO_MATCH"), ("", "NO_MATCH"), (None, "NO_MATCH")):
        r = PQY.handle(w, dict(text=text))
        assert r["status"] == status and r["chosen_id"] is None
    assert w.pick.q.qsize() == 0
    two = _props() + [dict(id=3, label="mug", box2d=[300, 90, 340, 150], mode="single", arm="left", feasible=True, why="")]
    w2 = _worker(two)
    r = PQY.handle(w2, dict(text="mug"))
    assert r["status"] == "AMBIGUOUS" and [c["id"] for c in r["candidates"]] == [1, 3] and w2.pick.q.qsize() == 0
    assert PQY.handle(w2, dict(text="left mug"))["chosen_id"] == 1


def test_no_scan_and_non_pick_task():
    w = _worker([])
    r = PQY.handle(w, dict(text="mug"))
    assert r["status"] == "NO_SCAN" and w.pick.q.qsize() == 0
    r = PQY.handle(types.SimpleNamespace(pick=None, telemetry={}), dict(text="mug"))
    assert r["status"] == "NO_SCAN" and r["why"] == "not a pick task"


def test_reply_is_json_safe_and_text_is_capped():
    import json
    w = _worker(_props())
    r = PQY.handle(w, dict(text="mug " * 200))
    json.dumps(r, allow_nan=False)
    assert len(r["text"]) <= PQY.MAX_TEXT
