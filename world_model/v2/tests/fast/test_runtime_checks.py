"""runtime fallbacks fail closed / are counted: carry planner+wp, unknown world, executor look-ahead crash, basic FL-MPC n_fallback, StepMonitor n_record_errors,
CachedVLM key (reasoning, backend), goldens env restore, FL-MPC impl record."""
import os
import types

import numpy as np
import pytest

from world_model.v2.backends.carry import carry as CA
from world_model.v2.executor import executor as EX


def test_scripted_with_waypoint_plan_raises():
    with pytest.raises(ValueError, match="scripted"):
        CA.CarryEpisode(world=None, planner="scripted", wp=object())


def test_unknown_world_kind_raises():
    with pytest.raises(ValueError, match="neither a tray, pot nor box"):
        CA.CarryEpisode(world=types.SimpleNamespace(), planner="scripted")


def test_box_world_without_box_outer_raises():
    w = CA.SC.BoxWorld()
    object.__setattr__(w, "box_outer", None) if hasattr(w, "__dataclass_fields__") else setattr(w, "box_outer", None)
    with pytest.raises(ValueError, match="box_outer"):
        CA.CarryEpisode(world=w, planner="scripted")


def test_lookahead_crash_is_uncovered(monkeypatch):
    from world_model.v2.checks import cover as COV

    def boom(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(COV, "lookahead", boom)
    seg = lambda mode: types.SimpleNamespace(mode=mode)
    plan = types.SimpleNamespace(segments=[seg("move"), seg("release"), seg("move")])
    ep = types.SimpleNamespace(k=0)
    rec, rt = {}, {"events": [], "where": "nominal"}
    notified = []
    esc = types.SimpleNamespace(notify=lambda *a: notified.append(a))
    la = EX._lookahead_record(ep, rt, plan, {}, 0, object(), rec, {"escalate": esc})
    assert la[0]["status"] == "uncovered" and la[0]["step"] == 2
    assert rec["n_lookahead_errors"] == 1 and "boom" in rec["lookahead"][0]["error"]
    assert notified and notified[0][0] == "future_uncovered"


def test_step_monitor_counts_record_errors():
    from world_model.v2.controllers.qp_safety.monitor import StepMonitor
    fl = types.SimpleNamespace(impl="py", step=lambda *a, **k: ("te", "ti", True))
    mon = StepMonitor.attach(fl)
    fl.step(table_rows=None)                      # _record unpacks ("te","ti",True) fine
    mon._record = lambda *a: (_ for _ in ()).throw(RuntimeError("x"))
    fl.step(table_rows=None)
    assert mon.summary()["n_record_errors"] == 1


def test_cached_vlm_refuses_other_or_unknown_reasoning(tmp_path):
    """the key is unchanged (stored requests replay); a record made at another reasoning level, or with none when this request names one, is refused
    unless allow_legacy=True (fallback audit 2026-12-03 C3)."""
    import json
    from world_model.v2.proposer.house.lang.backend import CachedVLM
    class B:
        model, name, reasoning = "m", "codex", "low"
        def ask(self, text, **k):
            return dict(texts=["live"], seconds=0.0)
    a = CachedVLM(B(), tmp_path)
    k = a.key("t", [], None, 8, 0.0, 1)
    assert k == CachedVLM(type("B2", (B,), dict(reasoning="high"))(), tmp_path).key("t", [], None, 8, 0.0, 1)
    (tmp_path / f"{k}.json").write_text(json.dumps(dict(response=dict(texts=["legacy"]))))       # no reasoning level stored
    with pytest.raises(KeyError, match="no reasoning level"):
        CachedVLM(B(), tmp_path, mode="ro").ask("t", max_new_tokens=8)
    assert CachedVLM(B(), tmp_path, mode="ro", allow_legacy=True).ask("t", max_new_tokens=8)["texts"] == ["legacy"]
    (tmp_path / f"{k}.json").write_text(json.dumps(dict(reasoning="high", response=dict(texts=["high"]))))
    with pytest.raises(KeyError, match="reasoning='high'"):
        CachedVLM(B(), tmp_path, mode="ro").ask("t", max_new_tokens=8)
    (tmp_path / f"{k}.json").write_text(json.dumps(dict(reasoning="low", backend="codex", response=dict(texts=["low"]))))
    class R:                                                                                    # the offline replay backend has another name
        model, name, reasoning = "m", "replay-only", "low"
    assert CachedVLM(R(), tmp_path, mode="ro").ask("t", max_new_tokens=8)["texts"] == ["low"]


def test_impl_record_is_resolved():
    from world_model.v2.controllers.qp_safety.impl import impl_record
    assert impl_record()["impl"] in ("py", "rt")
    assert impl_record(types.SimpleNamespace(impl="rt"))["impl"] == "rt"
