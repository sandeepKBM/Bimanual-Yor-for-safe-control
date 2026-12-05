"""runtime fallbacks are never silent (B3-B9): make_backend auto -> mock, approach._top_height, carry planner dispatch, web capture, demo_runner.load_records, run3_geo.truth_in_set.
Synthetic inputs, no episodes."""
import json
import sys
import types

import pytest

from world_model.v2.proposer.house.lang import backend as BK
from world_model.v2.planners import approach as AP
from world_model.v2.core.types import PlanRefused
from world_model.v2.eval import demo_runner as DR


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
class _BE:
    def __init__(self, sup=None, ob=None, sup_exc=False, ob_exc=False):
        self.sup, self.ob, self.sup_exc, self.ob_exc = sup, ob, sup_exc, ob_exc

    def supports(self, w):
        if self.sup_exc:
            raise KeyError("x")
        return self.sup

    def object_box(self, w):
        if self.ob_exc:
            raise KeyError("y")
        return self.ob


def test_top_height_ok():
    be = _BE({"counter": dict(x=(0, 1), y=(0, 1), top=0.8)}, dict(half=[0.1, 0.1, 0.05]))
    z, what = AP._top_height(be, None, [(0.5, 0.5)])
    assert z == pytest.approx(0.9) and what == "object"


@pytest.mark.parametrize("kw", [dict(sup_exc=True, sup={}, ob={"half": [0, 0, 0]}), dict(sup={}, ob_exc=True), dict(sup={}, ob_exc=True, sup_exc=False)])
def test_top_height_refuses(kw):
    with pytest.raises(PlanRefused) as ei:
        AP._top_height(_BE(**kw), None, [(0.0, 0.0)])
    assert ei.value.info["reason"] == "approach_geometry"


# ---- B5/B6
def test_carry_planner_dispatch_explicit():
    from world_model.v2.backends.carry import carry as C
    ep = types.SimpleNamespace(planner="hpp", task="t", a_plan=None)
    for fn in (C.CarryEpisode.retreat_phase, lambda e: C.CarryEpisode.segment_phases(e, "carry"), lambda e: C.CarryEpisode.backup_phases(e, "carry")):
        with pytest.raises(ValueError):
            fn(ep)
    with pytest.raises(ValueError):
        C.run_segments(types.SimpleNamespace(), {})
    with pytest.raises(ValueError):
        C.run_segments(types.SimpleNamespace(planner="hpp"), {})


def test_scripted_retreat_and_record():
    from world_model.v2.backends.carry import carry as C
    ph = C.CarryEpisode.retreat_phase(types.SimpleNamespace(planner="scripted"))
    assert ph[0] == "retreat"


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


# ---- B8
def test_load_records_counts_corrupt(tmp_path, capsys):
    (tmp_path / "trials_shard0.jsonl").write_text('{"a": 1}\n{"a": 2\n\n{"a": 3}\nnot json\n')
    c = {}
    recs = DR.load_records(tmp_path, c)
    assert [r["a"] for r in recs] == [1, 3] and c["n_corrupt"] == 2 and c["corrupt"] == ["trials_shard0.jsonl:2", "trials_shard0.jsonl:5"]
    assert "corrupt" in capsys.readouterr().out
    assert len(DR.load_records(tmp_path)) == 2


# ---- B9
def test_truth_in_set_unmatched(monkeypatch):
    from world_model.v2.runs.carry import run3_geo as R3
    from world_model.v2.runs.carry import box_score as BSC
    from world_model.v2.perception.carry import geom_probe as GP
    monkeypatch.setattr(BSC, "_settled", lambda w: (None, None))
    monkeypatch.setattr(GP, "true_box", lambda m, d, sim: {"x": 0.5} if sim == "a" else (_ for _ in ()).throw(KeyError(sim)))
    rec = dict(geometry=dict(binding=dict(targets={"A": "a", "C": "c"}), set=dict(entities=[
        dict(name="A", fields={"x": dict(set=[0, 1])}),
        dict(name="B", fields={"x": dict(set=[0, 1])}),
        dict(name="C", fields={"x": dict(set=[0, 1])})])), world=0)
    t = R3.truth_in_set(rec, None)
    assert t["A.x"] is True and t["B.x"] is None and t["C.x"] is None
    assert t["_n_unmatched"] == 2 and t["_unmatched"] == ["B", "C"]
    sc = R3.add_scoring(rec, None)["scoring"]
    assert sc["n_fields"] == 3 and sc["n_in_set"] == 1 and sc["n_unknown"] == 2 and sc["n_unmatched"] == 2
