"""Owner gate (11-20): model_query against the REAL set backend adapters/geom_world (M1), on noise-study fits completed as in test_geom_world_gate."""
import pytest

from world_model.v2.backends import model_query as MQ
from world_model.v2.backends import geom_world as GW
from world_model.v2.adapters.tests import test_geom_world_gate as T


def _one():
    if not T.RECS:
        pytest.skip("no noise-study fits on disk")
    return next(r for r in T.RECS if r.get("noise") == "clean")


def test_members_on_real_geomworld():
    w = T._gw(_one())
    ms = MQ.members(GW, w)
    assert MQ.is_set_backend(GW)
    assert len(ms) == 11, len(ms)       # G1: midpoint + lower size + upper size (midpoint pose) + 8 pose corners (cx, cy, yaw at +-half-width) at the upper size
    b = GW.object_box_bounds(w)
    pw = GW.point_world(w)
    sz = lambda m: tuple(float(v) for v in m.box_outer)
    lo = tuple(float(b[f][0]) for f in ("sx", "sy", "sz"))
    hi = tuple(float(b[f][1]) for f in ("sx", "sy", "sz"))
    assert (tuple(ms[0].obj_xy), ms[0].obj_yaw) == (tuple(pw.obj_xy), pw.obj_yaw)
    assert {sz(ms[1]), sz(ms[2])} == {lo, hi}
    assert all(sz(m) == hi for m in ms[3:])
    assert len({(tuple(m.obj_xy), m.obj_yaw) for m in ms[3:]}) == 8


def test_arm_room_on_real_geomworld_never_raises_and_is_sampled():
    w = T._gw(_one())
    ob = GW.object_box(w)
    q = {"skill": "arm_room", "args": {"object_pose": {"x": float(ob["xy"][0]) if isinstance(ob, dict) and "xy" in ob else 0.0, "y": 0.0, "yaw": 0.0}}}
    a = MQ.answer(q, "box_bookcase", GW, w, geometry_mode=True)
    assert a["status"] in ("ok", "limit", "missing", "invalid")
    if a["status"] in ("ok", "limit"):
        assert a["set_guarantee"] == "sampled" and a.get("n_members") == 11
