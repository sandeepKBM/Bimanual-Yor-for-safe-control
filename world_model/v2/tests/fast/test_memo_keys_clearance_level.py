"""memo keys carry what the verdict reads: base clearance (REVIEW override / CLEARANCE_MIN) and the base-move level; sweep worker re-enters the parent's backend.  Stubs only, offline."""
import types

import pytest

from world_model.v2.backends import base_route as BR
from world_model.v2.backends import rule1_contents as R1C
from world_model.v2.planners import closed_chain as CCP


class _Inp:
    def __init__(self, level="L1"):
        self.wp = _mk(level)
        self.world, self.task_name, self.task = object(), "tray6_behind", "tray"

    def key(self):
        return "k"


def _mk(level):
    return types.SimpleNamespace(base=((1, (("line", 0.1),), level),), pre_base=(), grasp=())


@pytest.fixture
def stubbed(monkeypatch):
    monkeypatch.setattr(CCP, "_GEO", {})
    calls = []
    monkeypatch.setattr(CCP, "plan_geometry", lambda inp: types.SimpleNamespace(info={}))
    monkeypatch.setattr(BR, "check", lambda *a, **k: calls.append(a[2].base[0][2]) or {})
    monkeypatch.setattr(BR, "default_backend", lambda: types.SimpleNamespace(CLEARANCE_MIN=0.005))
    monkeypatch.setattr(BR, "REVIEW_BASE_CLEARANCE_M", None)
    monkeypatch.setitem(CCP.CLEAR_M, "tray", 0.0)
    return calls


def test_geometry_memo_keyed_on_clearance(stubbed, monkeypatch):
    CCP.geometry_for(_Inp())
    CCP.geometry_for(_Inp())
    assert len(stubbed) == 1
    monkeypatch.setattr(BR, "REVIEW_BASE_CLEARANCE_M", 0.02)
    CCP.geometry_for(_Inp())
    assert len(stubbed) == 2 and len(CCP._GEO) == 2


def test_geometry_memo_keyed_on_level(stubbed):
    CCP.geometry_for(_Inp("L1"))
    CCP.geometry_for(_Inp("L2"))
    CCP.geometry_for(_Inp("L2"))
    assert stubbed == ["L1", "L2"]


def test_sweep_job_reenters_backend(monkeypatch):
    seen = []
    monkeypatch.setattr(BR, "_BACKEND_OVERRIDE", None)
    monkeypatch.setattr(BR, "REVIEW_BASE_CLEARANCE_M", None)
    monkeypatch.setattr(BR, "check_continuation", lambda *a, backend=None, **k: seen.append((backend, BR.REVIEW_BASE_CLEARANCE_M)) or {})
    R1C._sweep_job((1, 2, 3, 4, 5, "world_model.v2.backends.base_route", 0.02))
    assert seen == [(BR, 0.02)]
    assert BR._BACKEND_OVERRIDE is None and BR.REVIEW_BASE_CLEARANCE_M is None


def test_oracle_memo_keyed_on_clearance(monkeypatch):
    from world_model.v2.proposer import mock as MK
    monkeypatch.setattr(MK, "_ORACLE_MEMO", {})
    n = []
    monkeypatch.setattr(MK, "_oracle_plan", lambda *a, **k: n.append(1) or {"x": 1})
    monkeypatch.setattr(MK, "task_lift_extra", lambda t: 0.0)
    monkeypatch.setattr(BR, "REVIEW_BASE_CLEARANCE_M", None)
    MK.oracle_plan("tray6_behind", 0)
    MK.oracle_plan("tray6_behind", 0)
    monkeypatch.setattr(BR, "REVIEW_BASE_CLEARANCE_M", 0.02)
    MK.oracle_plan("tray6_behind", 0)
    assert len(n) == 2


def test_geometry_tests_fail_without_extra(stubbed, monkeypatch):
    """control: with the extra key disabled the memo collapses (the bug)."""
    monkeypatch.setattr(CCP, "_route_memo_extra", lambda inp: ())
    CCP.geometry_for(_Inp("L1"))
    CCP.geometry_for(_Inp("L2"))
    assert stubbed == ["L1"]
