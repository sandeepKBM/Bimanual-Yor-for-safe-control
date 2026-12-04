"""adapters/model_query.py (11-20, task C1): the model-query skills answer from the checker's own model; never raise; the truth backend is blocked in geometry mode.
Truth backend = adapters/base_sweep on box_bookcase worlds 0-9 (CPU, several minutes: one IK solve per world).  Set-backend logic uses a tiny fake set backend with a stubbed hold."""
import pytest

from world_model.v2.backends import model_query as MQ
from world_model.v2.backends import base_sweep as B
from world_model.v2.envs.table_behind import worlds as SM
from world_model.v2.backends.carry import nyu_hold as NH
from world_model.v2.core.geometry import GeometryMissing

from world_model.v2.stack.tests.synthetic_card import synthetic_loaded_card_module  # noqa: E402,F401

TASK = "box_bookcase"
_W = {}


@pytest.fixture(scope="module", autouse=True)
def _synthetic_loaded_card(synthetic_loaded_card_module):
    """step 5: BASE_END_ERROR_CARD is None until re-measured, so path_clear (carrying) answers MISSING; stand-in card (test data, not a measurement): margin 0, tagged SYNTHETIC TEST FIXTURE.
    These tests check the answer's equality with the direct sweep, not a margin value."""
    return synthetic_loaded_card_module


def _world(i):
    if i not in _W:
        _W[i] = SM.behind_world(TASK, i)[1]
    return _W[i]


def _pose(w):
    return (float(w.obj_xy[0]), float(w.obj_xy[1]), float(w.obj_yaw))


def _strip(a):
    return {k: v for k, v in a.items() if k not in ("query", "why", "guarantee", "set_guarantee", "status")}


def test_equals_direct_calls_10_worlds():
    n_hold = n_path = 0
    for i in range(10):
        w = _world(i)
        px, py, pyaw = _pose(w)
        a = MQ.answer({"query": "reach_room", "object_pose": {"x": px, "y": py, "yaw": pyaw}}, TASK, B, w)
        r = NH.hold_report(w)
        assert a["status"] == ("ok" if r["ok"] else "limit"), (i, a["why"])
        assert a["guarantee"] == "model" and a["set_guarantee"] is None and a["n_members"] == 1
        assert a.get("clear_min_m") == r["clear_min_m"] and a.get("pair") == r["pair"]
        if r["ok"]:
            assert a["margin_by_joint"] == r["margin_by_joint"]
            n_hold += 1
            sp = B.start_pose(w)
            wps = [list(sp), [sp[0] - 0.2, sp[1], sp[2]]]
            q = MQ.answer({"skill": "path_clear", "args": {"waypoints": wps, "carrying": True}}, TASK, B, w)
            d = B.sweep(w, MQ._legs([tuple(x) for x in wps]), obj_off=(0.0, 0.0, 0.0), clearance_min=B.CLEARANCE_MIN)
            assert q["min_dist_m"] == d["min_dist"] and q["worst"] == d["worst"] and q["status"] == ("ok" if d["ok"] else "limit")
            n_path += 1
        else:
            assert a["binding"] and a["evidence"] == r["evidence"]
    assert n_hold >= 1, "no reachable world among 0-9: the equality of the ok branch was not exercised"
    # arm_room with a moved object + base offset equals report_at directly (world 0)
    w = _world(0)
    x, y, yaw = _pose(w)
    sp = B.start_pose(w)
    a = MQ.answer({"query": "arm_room", "object_pose": [x + 0.02, y, yaw], "base_pose": [sp[0], sp[1] - 0.05, sp[2]], "grasp": {"side": "same", "roll_deg": 0, "pitch_deg": 0}}, TASK, B, w)
    r = NH.report_at(w, (x + 0.02, y, yaw), base_pose=(0.0, -0.05, 0.0), grasp={"side": "same", "roll_deg": 0, "pitch_deg": 0})
    assert a["status"] == ("ok" if r["ok"] else "limit") and a.get("clear_min_m") == r["clear_min_m"]


class FakeSet:
    """a set backend by protocol: kind == "set", members(world), start_pose, sweep; holds are stubbed through monkeypatching nyu_hold."""
    kind = "set"
    CLEARANCE_MIN = 0.005

    def __init__(self, ws):
        self.ws = ws

    def members(self, world):
        return list(self.ws)

    def start_pose(self, world):
        return (0.0, 0.0, 0.0)


def _rep(ok, clear=0.02):
    mb = {"left": [0.5] * 7, "right": [0.4] * 7}
    if ok:
        return dict(ok=True, q={}, margin_by_joint=mb, clear_min_m=clear, pair=dict(category="world", geoms=["a", "b"], at="hold"), evidence=None)
    ev = dict(step="ik_joint_limit", sides=[dict(side="right", kind="joint_limit", joint=7, over_rad=0.25)])
    return dict(ok=False, q=None, margin_by_joint=None, clear_min_m=None, pair=None, evidence=ev)


def test_set_ok_only_if_all_members_ok(monkeypatch):
    monkeypatch.setattr(NH, "hold_report", lambda w, grasp=None, base_pose=None: _rep(w != "bad"))
    monkeypatch.setattr(NH, "report_at", lambda w, p, base_pose=None, grasp=None: _rep(w != "bad"))
    q = {"query": "arm_room", "object_pose": {"x": 0.3, "y": 0.0, "yaw": 0.0}}
    a = MQ.answer(q, TASK, FakeSet(["m0", "m1", "m2"]), "set", geometry_mode=True)
    assert a["status"] == "ok" and a["n_members"] == 3 and a["n_ok"] == 3 and a["set_guarantee"] == "sampled" and a["guarantee"] == "model"
    a = MQ.answer(q, TASK, FakeSet(["m0", "bad", "m2"]), "set", geometry_mode=True)
    assert a["status"] == "limit" and a["n_ok"] == 2 and "right arm joint 7 over its limit by 0.2500 rad" in a["why"] and a["set_guarantee"] == "sampled"


def test_missing_field_is_missing(monkeypatch):
    class NoField(FakeSet):
        def members(self, world):
            raise GeometryMissing("carried.sx has no reading")

        def object_box(self, world):
            return dict(xy=[0.0, 0.0])

        def sweep(self, *a, **k):
            raise GeometryMissing("bookcase_l1_floor.cz has no reading")

    a = MQ.answer({"query": "reach_room", "object_pose": [0.3, 0.0, 0.0]}, TASK, NoField([]), "set", geometry_mode=True)
    assert a["status"] == "missing" and "sx" in a["why"]
    a = MQ.answer({"query": "path_clear", "waypoints": [[0, 0, 0], [0.1, 0, 0]], "carrying": True}, TASK, NoField([]), "set", geometry_mode=True)
    assert a["status"] == "missing" and "bookcase_l1_floor" in a["why"]


def test_truth_backend_blocked_in_geometry_mode():
    for q in ({"query": "reach_room", "object_pose": [0.3, 0.0, 0.0]}, {"query": "path_clear", "waypoints": [[0, 0, 0]], "carrying": True}):
        a = MQ.answer(q, TASK, B, None, geometry_mode=True)      # blocked before the world is read
        assert a["status"] == "missing" and a["why"] == "truth backend blocked in geometry mode" and a["guarantee"] == "model"


GARBAGE = [None, 3, "arm_room", [], {}, {"query": "nope"}, {"query": "arm_room"}, {"query": "arm_room", "object_pose": "x"}, {"query": "arm_room", "object_pose": {"x": float("nan"), "y": 0, "yaw": 0}},
           {"query": "arm_room", "object_pose": {"x": 1e9, "y": 0, "yaw": 0}}, {"query": "arm_room", "object_pose": [0, 0, 0], "grasp": {"side": "left"}},
           {"query": "arm_room", "object_pose": [0, 0, 0], "grasp": {"roll_deg": 90}}, {"query": "arm_room", "object_pose": [0, 0, 0], "bogus": 1},
           {"query": "grasp_room"}, {"query": "grasp_room", "side": "swap", "pitch_deg": "up"}, {"query": "path_clear", "waypoints": [], "carrying": True},
           {"query": "path_clear", "waypoints": [[0, 0, 0]] * 50, "carrying": True}, {"query": "path_clear", "waypoints": [[0, 0, 0]], "carrying": "yes"},
           {"skill": "path_clear", "args": {"waypoints": [[0, 0, 0], [9, 9, 0]], "carrying": True}}, {"skill": "reach_room", "args": 5}]


@pytest.mark.parametrize("backend,world", [(B, None), (None, None), (object(), object())])
def test_never_raises_on_garbage(backend, world):
    for q in GARBAGE:
        for gm in (False, True):
            a = MQ.answer(q, TASK, backend, world, geometry_mode=gm)
            assert a["status"] in ("ok", "limit", "missing", "invalid") and "why" in a and "guarantee" in a
    assert MQ.answer(GARBAGE[7], TASK, B, None)["status"] == "invalid"
    assert MQ.answer(GARBAGE[16], TASK, B, None)["status"] == "invalid"
