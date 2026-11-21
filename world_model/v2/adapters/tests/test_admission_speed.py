"""a1 (11-22): performance changes of the admission path keep the verdicts.  Offline, no physics.
1. carry_cert._static_path_memo: a hit returns EQUAL objects (deep copies), the planner runs once; a PlanRefused is memoized and re-raised with the same message and info.
2. tilt_measure.measure_plan: the record of a parallel run (procs > 1) equals the sequential one except wall times / procs (fork context: spawn workers would not see the test's fake episode).
3. grasp_rows: (see test_early_stop_* when present)."""
from __future__ import annotations

import json
import multiprocessing as mp

import numpy as np
import pytest

from world_model.v2.nero.contents import carry_cert as CC
from world_model.v2.nero.contents import tilt_measure as TM
from world_model.v2.stack.planners import closed_chain as CCP


@pytest.fixture(autouse=True)
def _clean_memo():
    CC._STATIC_PATH_MEMO.clear()
    yield
    CC._STATIC_PATH_MEMO.clear()


def test_static_path_memo_hit_equal_objects(monkeypatch):
    calls = []

    def fake_path(task, wp, world):
        calls.append(("path", task))
        return {"p0": np.array([0.0, 0.1, 0.2])}, {"lift": ["p0"]}, {"q": {"p0": {"left": [1.0, 2.0]}}}

    monkeypatch.setattr(CCP, "static_path", fake_path)
    monkeypatch.setattr(CCP, "goal_offset", lambda task, wp, world: np.array([0.3, 0.0, 0.1]))
    a = CC._static_path_memo("box", None, None)
    b = CC._static_path_memo("box", None, None)
    assert len(calls) == 1                                           # second call is a hit
    assert a[1] == b[1] and a[2] == b[2]
    assert np.array_equal(a[0]["p0"], b[0]["p0"]) and np.array_equal(a[3], b[3])
    assert a[0]["p0"] is not b[0]["p0"]                              # callers get their own arrays
    b[0]["p0"][0] = 9.0
    assert CC._static_path_memo("box", None, None)[0]["p0"][0] == 0.0
    CC._static_path_memo("tray6", None, None)                        # another task: another key
    assert len(calls) == 2


def test_static_path_memo_refusal_is_memoized(monkeypatch):
    n = []

    def refuse(task, wp, world):
        n.append(1)
        raise CCP.PlanRefused("no standoff clears", reason="approach", dist_m=0.001)

    monkeypatch.setattr(CCP, "static_path", refuse)
    monkeypatch.setattr(CCP, "goal_offset", lambda *a: None)
    msgs = []
    for _ in range(3):
        with pytest.raises(CCP.PlanRefused) as ei:
            CC._static_path_memo("box", None, None)
        msgs.append((str(ei.value), dict(ei.value.info)))
    assert len(n) == 1 and msgs[0] == msgs[1] == msgs[2] == ("no standoff clears", dict(reason="approach", dist_m=0.001))


def _fake_episode(args):                                             # module level: picklable by reference (fork children have this module)
    task, plan_id, wp, cell, a, i, seed, level, *rest = args
    return dict(key=TM.cell_key(task, cell), task=task, cell=list(cell), a=a, i=i, seed=seed, planner="closed_chain", plan_id=plan_id, level=level,
                tilt_seg={"lift": 0.01 * (seed % 7), "carry": 0.02 * (seed % 5)}, tilt_max=0.02 * (seed % 5), stopped_at=None, wall_s=0.0)


def test_parallel_tilt_record_equals_sequential(monkeypatch, tmp_path):
    monkeypatch.setattr(TM, "_plan_episode", _fake_episode)
    monkeypatch.setattr(mp, "get_context", lambda *_a, **_k: _FORK)
    out = {}
    for name, procs in (("seq", 1), ("par", 3)):
        TM._PLAN_CACHE.clear()
        tab, info = TM.measure_plan("box", None, (1.0, 1.5), 0.5, n=6, procs=procs, out_dir=tmp_path / name, plan_id="a1_equal")
        assert info["procs"] == procs
        tab = json.loads(json.dumps(tab, default=float))
        for k in ("file",):
            tab.pop(k, None)
        out[name] = (tab, (tmp_path / name / "episodes.jsonl").read_text())
    assert out["seq"][1] == out["par"][1]                            # episodes.jsonl byte-identical (rows sorted by i, per-episode seeds)
    assert out["seq"][0] == out["par"][0]


_FORK = mp.get_context("fork")


def test_default_procs_is_min_n_knob(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(TM, "_plan_episode", _fake_episode)

    class _P:                                                        # records the pool size, runs in-process
        def __init__(self, n, **k):
            seen["n"] = n

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def imap_unordered(self, f, jobs):
            return map(f, jobs)

    class _Ctx:
        Pool = _P

    monkeypatch.setattr(mp, "get_context", lambda *_a, **_k: _Ctx)
    TM._PLAN_CACHE.clear()
    TM.measure_plan("box", None, (1.0, 1.5), 0.5, n=20, out_dir=tmp_path / "d1", plan_id="a1_default")
    assert seen["n"] == TM.TILT_PROCS
    TM._PLAN_CACHE.clear()
    seen.clear()
    TM.measure_plan("box", None, (1.0, 1.5), 0.5, n=2, out_dir=tmp_path / "d2", plan_id="a1_default2")
    assert seen["n"] == 2


def test_approach_for_refusal_memo(monkeypatch):
    """approach.approach_for: a refused approach is computed once and stored in _APPROACH as a RefusedMemo; later calls re-raise an equal PlanRefused (message and info);
    a success is computed once too; clearing _APPROACH clears both (owner a1 11-22)."""
    from world_model.v2.stack.planners import approach as AP
    monkeypatch.setattr(AP, "_APPROACH", {})
    monkeypatch.setattr(AP, "tucked_q", lambda: None)
    n = []

    class _Inp:
        def __init__(self, k):
            self.k = k

        def key(self):
            return self.k

    def fake(inp, q):
        n.append(inp.k)
        if inp.k == "bad":
            raise CCP.PlanRefused("no standoff clears", reason="approach_clearance", dist_m=-0.02)
        return ("approach", inp.k)

    monkeypatch.setattr(AP, "plan_approach_list", fake)
    got = []
    for _ in range(3):
        with pytest.raises(CCP.PlanRefused) as ei:
            AP.approach_for(_Inp("bad"))
        got.append((str(ei.value), dict(ei.value.info)))
    assert n == ["bad"] and got[0] == got[1] == got[2] == ("no standoff clears", dict(reason="approach_clearance", dist_m=-0.02))
    assert AP.approach_for(_Inp("good")) == ("approach", "good") and AP.approach_for(_Inp("good")) == ("approach", "good")
    assert n == ["bad", "good"]
    AP._APPROACH.clear()
    with pytest.raises(CCP.PlanRefused):
        AP.approach_for(_Inp("bad"))
    assert n == ["bad", "good", "bad"]


def test_geometry_for_refusal_memo(monkeypatch):
    """closed_chain.geometry_for: a refusal is memoized in _GEO (RefusedMemo) and re-raised equal; clearing _GEO recomputes."""
    monkeypatch.setattr(CCP, "_GEO", {})
    n = []

    class _Inp:
        wp = None

        def key(self):
            return "k"

    def fake(inp):
        n.append(1)
        raise CCP.PlanRefused("blocked", reason="reach")

    monkeypatch.setattr(CCP, "plan_geometry", fake)
    for _ in range(2):
        with pytest.raises(CCP.PlanRefused) as ei:
            CCP.geometry_for(_Inp())
        assert str(ei.value) == "blocked" and ei.value.info == dict(reason="reach")
    assert n == [1]
    CCP._GEO.clear()
    with pytest.raises(CCP.PlanRefused):
        CCP.geometry_for(_Inp())
    assert n == [1, 1]
