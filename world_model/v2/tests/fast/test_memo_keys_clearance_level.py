"""memo keys carry what the verdict reads: base clearance (REVIEW override / CLEARANCE_MIN) and the base-move level; sweep worker re-enters the parent's backend.  Stubs only, offline."""


from world_model.v2.backends import base_route as BR
from world_model.v2.backends import rule1_contents as R1C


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
