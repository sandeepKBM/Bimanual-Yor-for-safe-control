"""runs/carry/geom_loop._map_run: a run is `delivered` only when the object is on the goal and no safety flag fired."""
from world_model.v2.runs.carry import geom_loop as GL


def _rec(success, unsafe, viol_all=None):
    rec = {}
    GL._map_run(rec, dict(outcome="carried", any_U=unsafe, result=dict(success=success, unsafe=unsafe), carry=dict(segments=[dict(nominal=dict(viol_all=viol_all or {}))])), None)
    return rec


def test_delivered_needs_no_safety_flag():
    assert _rec(True, False)["outcome"] == "delivered"
    r = _rec(True, True, {"obj_drop": dict(n=1)})
    assert r["outcome"] == "failed" and "obj_drop" in r["refusal"]["why"]
    assert _rec(False, False)["outcome"] == "failed"
