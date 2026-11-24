"""Run-world / cache-key wiring (no sim, seconds): the world a run uses reaches every prompt, compile, admission and cache key."""
import json
import os
import types

import pytest

from world_model.v2.backends.carry import probe as P
from world_model.v2.backends.carry import tilt_measure as TM
from world_model.v2.runs.carry import behind_job as BJ
from world_model.v2.runs.carry import probe_select as PS


class _Stop(Exception):
    pass


# ---- bug 1: Rule-2 re-ask / escalation facts come from the run's own world (non-geometry mode)
def _ctx(world):
    return types.SimpleNamespace(task="box_bookcase", world=world, check_world=None, i=0)


def test_reask_passes_run_world(monkeypatch):
    seen = {}

    def fake(task, pd, ev, check, **kw):
        seen.update(kw)
        raise PS.PP.RequestCapReached if False else _Stop()

    monkeypatch.setattr(PS.PP, "reask_rule2_until_accepted", fake)
    monkeypatch.setattr(PS, "evidence", lambda *a, **k: {})
    monkeypatch.setattr(PS, "failing_rows", lambda st: [])
    world = object()
    c = _ctx(world)
    c.check = None
    w = types.SimpleNamespace(c=c, cfg=dict(spec="mock"), k=0, decision=dict(refused_by="x", action="a"), cov=types.SimpleNamespace(refuses=False, uncovered=()), trigger="T1",
                              shown=[], st={}, cur_pd={}, task="box_bookcase", readings=[], events=[], r1_fixable=[], r1_fixed=[], grade=None, reasks=[], t_events=[], t4_ev={},
                              end_reason=None)
    with pytest.raises(_Stop):
        PS._phase_reask(w)
    assert seen.get("world") is world


def test_run_facts_follow_run_world(monkeypatch):
    got = []
    from world_model.v2.proposer import prompt as PR
    monkeypatch.setattr(PR, "scene_facts", lambda task, world=None: got.append(world) or {})
    world = object()
    PS._run_facts(_ctx(world))
    assert got == [world]


# ---- bug 2: the v1 behind path compiles at the level on the run's world
def test_behind_v1_compile_gets_world():
    import inspect
    src = inspect.getsource(BJ)
    assert 'PC.compile_plan(plan["plan_dict"], task, world=w, build=False, level=lvl)' in src


# ---- bug 3 / 4: tilt_measure cache key and planner env
def _fake_ep(args):
    task, plan_id, wp, cell, a, i, seed, level, *rest = args
    return dict(key=TM.cell_key(task, cell), task=task, cell=list(cell), a=a, i=i, seed=seed, planner="closed_chain", plan_id=plan_id, level=level,
                tilt_seg={"lift": 0.01}, tilt_max=0.01 * (1 if wp is None else len(wp)), stopped_at=None, wall_s=0.0)


def test_plan_cache_keys_on_plan(monkeypatch, tmp_path):
    seen = []

    def ep(args):
        seen.append(args[2])
        return _fake_ep(args)

    monkeypatch.setattr(TM, "_plan_episode", ep)
    TM._PLAN_CACHE.clear()
    TM.measure_plan("box", ("a",), (1.0, 1.5), 0.5, n=2, procs=1, out_dir=tmp_path / "p1", plan_id="")
    TM.measure_plan("box", ("a", "b"), (1.0, 1.5), 0.5, n=2, procs=1, out_dir=tmp_path / "p2", plan_id="")
    assert ("a",) in seen and ("a", "b") in seen                                  # two different plans, both measured


def test_plan_cache_hit_writes_records(monkeypatch, tmp_path):
    monkeypatch.setattr(TM, "_plan_episode", _fake_ep)
    TM._PLAN_CACHE.clear()
    TM.measure_plan("box", ("a",), (1.0, 1.5), 0.5, n=2, procs=1, out_dir=tmp_path / "p1", plan_id="x")
    tab, info = TM.measure_plan("box", ("a",), (1.0, 1.5), 0.5, n=2, procs=1, out_dir=tmp_path / "p2", plan_id="x")
    assert (tmp_path / "p2" / "episodes.jsonl").exists() and json.loads((tmp_path / "p2" / "TABLE.json").read_text())
    assert info["table_path"] == str(tmp_path / "p2" / "TABLE.json")


def test_plan_episode_restores_planner_env(monkeypatch):
    from world_model.v2.core.config import config
    monkeypatch.setenv("BIMANUAL_PLANNER", "scripted")
    monkeypatch.setattr(TM, "_plan_episode_body", lambda args: config().planner, raising=False)
    assert TM._plan_episode(()) == "closed_chain"
    assert config().planner == "scripted"
    monkeypatch.delenv("BIMANUAL_PLANNER")
    TM._plan_episode(())
    assert config().planner == "scripted"                                            # the unset default


def test_measure_plan_procs1_leaves_env(monkeypatch, tmp_path):
    from world_model.v2.core.config import config
    monkeypatch.setenv("BIMANUAL_PLANNER", "scripted")
    monkeypatch.setattr(TM, "_plan_episode_body", lambda args: _fake_ep(args), raising=False)
    TM._PLAN_CACHE.clear()
    TM.measure_plan("box", None, (1.0, 1.5), 0.5, n=2, procs=1, out_dir=tmp_path / "e", plan_id="env")
    assert config().planner == "scripted"


# ---- bug 6: fixed_job's cmax and check use the drawn world
def test_fixed_job_cmax_and_check_use_world(monkeypatch):
    got = {}
    monkeypatch.setattr(P, "_world", lambda task, seed: "W")
    monkeypatch.setattr(P, "_episode", lambda w, wp: types.SimpleNamespace())
    monkeypatch.setattr(PS, "run_world", lambda ctx: got.update(ctx=ctx) or {})
    PS.fixed_job(("box", 0, 0.01, 0.01, dict(wp="wp")))
    ctx = got["ctx"]
    monkeypatch.setattr(P, "c_admit_max", lambda task, tol=0.01, planner=None, wp=None, world=None: got.update(cm_world=world))
    ctx.cmax("wp")
    assert got["cm_world"] == "W"
    monkeypatch.setattr(PS.PC, "compile_plan", lambda pl, task, world=None, **k: got.update(ck_world=world))
    ctx.check({})
    assert got["ck_world"] == "W"


# ---- bug 7: admission-ceiling caches key on the geometry backend and the Config
def test_c_admit_max_cache_keys_backend_and_config(monkeypatch):
    calls = []
    monkeypatch.setattr(P, "static_interval", lambda task, lo, hi, world=None, planner=None, wp=None: calls.append(1) or dict(action="carry"))
    P._c_admit_max.cache_clear()
    P.c_admit_max("box")
    n1 = len(calls)
    P.c_admit_max("box")
    assert len(calls) == n1                                                         # same backend + config: cached
    monkeypatch.setenv("BIMANUAL_TAU_MIT16", "1")
    P.c_admit_max("box")
    assert len(calls) > n1                                                          # config changed: recomputed
    n2 = len(calls)
    from world_model.v2.backends import base_route as BR
    with BR.use_backend(types.SimpleNamespace(__name__="other_backend")):
        P.c_admit_max("box")
    assert len(calls) > n2


def test_behind_cmax_default_cache_keys_config(monkeypatch):
    calls = []
    monkeypatch.setattr(BJ, "_c_admit_max_on", lambda task, wp, tol, w: calls.append(1) or 1.0)
    BJ._c_admit_max_default.cache_clear()
    BJ.c_admit_max("box_bookcase", None)
    BJ.c_admit_max("box_bookcase", None)
    assert len(calls) == 1
    monkeypatch.setenv("BIMANUAL_TAU_MIT16", "1")
    BJ.c_admit_max("box_bookcase", None)
    assert len(calls) == 2


# ---- bug 8: z3 oracle stage d reads the oracle's world
def test_z3_stage_d_passes_world():
    import inspect
    from world_model.v2.planners import z3_oracle_contents as Z
    src = inspect.getsource(Z)
    i = src.index("RC.run_cell(")
    assert "world=self.world" in src[i:i + 300]
