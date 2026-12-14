"""runtime fallbacks are never silent (B3-B9): make_backend auto -> mock, approach._top_height, carry planner dispatch, web capture, run3_geo.truth_in_set.
Synthetic inputs, no episodes."""
import json
import types

import pytest

from world_model.v2.proposer.house.lang import backend as BK


# ---- B3
class _Down(BK.LiveVLM):
    def __init__(self):
        pass

    def available(self):
        return False

    class VS:
        @staticmethod
        def status():
            return {"up": False}


def test_auto_fallback_is_recorded(monkeypatch, tmp_path):
    monkeypatch.setattr(BK, "LiveVLM", _Down)
    logs = []
    be = BK.make_backend("auto", cache_dir=tmp_path, log=logs.append)
    assert len(logs) == 1 and "mock backend" in logs[0]
    assert "fallback" in be.name and be.fallback_reason
    o = be.ask("Marks to name: [1]", system="x")
    assert o["fallback_reason"] == be.fallback_reason
    rec = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert rec["fallback_reason"] == be.fallback_reason and "fallback" in rec["backend"]
    o2 = be.ask("Marks to name: [1]", system="x")                     # cache hit keeps the marker
    assert o2["cached"] and o2["fallback_reason"] == be.fallback_reason


def test_auto_strict_raises(monkeypatch):
    monkeypatch.setattr(BK, "LiveVLM", _Down)
    with pytest.raises(RuntimeError):
        BK.make_backend("auto", strict=True)


def test_mock_kind_has_no_marker():
    be = BK.make_backend("mock")
    assert be.fallback_reason is None and be.name == "mock"


# ---- B4
# ---- B5/B6
def test_carry_planner_dispatch_explicit():
    """hpp (the only carry planner, USER 2026-12-09): the plain let-go retreat; the per-segment phase / backup tables do not exist for an HPP plan (its Segments carry them);
    run_segments needs ep.hpp_plan."""
    from world_model.v2.backends.carry import carry as C
    ep = types.SimpleNamespace(planner="hpp", task="t", a_plan=None)
    assert C.CarryEpisode.retreat_phase(ep)[0] == "retreat"
    with pytest.raises(ValueError):
        C.CarryEpisode.segment_phases(ep, "carry")
    with pytest.raises(RuntimeError, match="no plan on the episode"):
        C.run_segments(types.SimpleNamespace(planner="hpp"), {})


# ---- B7
def test_web_capture_fallback(tmp_path, monkeypatch):
    from world_model.v2.proposer.house.lang import web as W
    obj = W.WebLang.__new__(W.WebLang)
    obj.source, obj.snapshot, obj.log = "sim", str(tmp_path / "none.pkl"), lambda *_: None

    def boom(sim):
        raise RuntimeError("no gl")
    monkeypatch.setattr(W, "proposals_from_sim_seg", boom)
    with pytest.raises(FileNotFoundError):                           # reaches the snapshot read (the fallback path)
        obj._capture(object())


# ---- B9
def test_truth_in_set_unmatched(monkeypatch):
    from world_model.v2.runs.carry import run3_geo as R3
    from world_model.v2.runs.carry import box_score as BSC
    from world_model.v2.perception.carry import geom_probe as GP
    monkeypatch.setattr(BSC, "_settled", lambda w, task=None: (None, None))
    monkeypatch.setattr(GP, "true_box", lambda m, d, sim: {"x": 0.5} if sim == "a" else (_ for _ in ()).throw(KeyError(sim)))
    rec = dict(geometry=dict(binding=dict(targets={"A": "a", "C": "c"}), set=dict(entities=[
        dict(name="A", fields={"x": dict(set=[0, 1])}),
        dict(name="B", fields={"x": dict(set=[0, 1])}),
        dict(name="C", fields={"x": dict(set=[0, 1])})])), world=0, task="box_stand")
    t = R3.truth_in_set(rec, None, "box_stand")
    assert t["A.x"] is True and t["B.x"] is None and t["C.x"] is None
    assert t["_n_unmatched"] == 2 and t["_unmatched"] == ["B", "C"]
    sc = R3.add_scoring(rec, None)["scoring"]
    assert sc["n_fields"] == 3 and sc["n_in_set"] == 1 and sc["n_unknown"] == 2 and sc["n_unmatched"] == 2
