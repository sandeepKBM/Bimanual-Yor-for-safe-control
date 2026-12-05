"""G5 (11-20): Ctx.check_world / CarryEpisode.check_world plumbing, leak fixes, D5a refusal in geometry mode.  SIMULATION ONLY, CPU, no network, mock proposer only.
PYTHONPATH=. BIMANUAL_NO_NETWORK=1 BIMANUAL_PLAN_CACHE=<fresh dir> python -m pytest -q -p no:cacheprovider world_model/v2/nero/contents/tests/test_check_world.py

  test_default_check_world_is_world        Ctx without check_world: check_world(c) is c.world, geo_mode False; with it: the set
  test_calls_read_check_world              run_rule1 / the pre-grasp rows get the set in geometry mode, the truth world otherwise
  test_truth_record_default_and_no_leak    check_world=None record == run after a geometry run (minus wall times); BR override None after a normal return and after an exception
  test_reask_geo_facts_no_truth            geometry mode: the re-ask gets scene_facts = geo_facts + world = the set (no true-world scene number); truth mode passes neither
  test_callback_channel_gets_geo_facts     geometry mode: _geo_facts for the call-back Channel (caller's facts win)
  test_is_start_reads_the_set              _is_start compares with the set's start point, not the truth world's obj_xy
  test_d5a_refused_in_geometry_mode        replan_from_rest refuses with refused_by geo_remeasure_not_built
"""
import argparse
import json
from types import SimpleNamespace

import numpy as np
import pytest

from world_model.v2.backends import geom_world as GW
from world_model.v2.backends.carry import probe as P
from world_model.v2.runs.carry import probe_select as PS
from world_model.v2.runs.carry import runtime_rules as RR
from world_model.v2.runs.carry import same_worlds as SW
from world_model.v2.nero.contents.tests.test_probe_select import EPS, Contradict, LowerBound
from world_model.v2.backends import base_route as BR
from world_model.v2.proposer import prompt as PR
from world_model.v2.tests.sim import test_geo_prompts as TG
from world_model.v2.stack.tests import test_set_keys as TS

TASK = "box_bookcase"


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("BIMANUAL_NO_NETWORK", "1")
    monkeypatch.setattr(P, "PROBE_METHOD", "poslift")


@pytest.fixture(scope="module")
def gw():
    from world_model.v2.backends import contents_specs as CS
    return GW.GeomWorld(TS._gs(), TASK, CS.build_world(TASK))


def _plan(tmp_path):
    ns = argparse.Namespace(plan_spec="mock:fixture", plan_cache=str(tmp_path / "cache"), offline=False, outside_b="refuse")
    return SW._proposer_plans(["box"], ns, tmp_path)["box"]["plan"]


def _strip(x):
    if isinstance(x, dict):
        return {k: _strip(v) for k, v in x.items() if "wall" not in k and k != "tb"}
    if isinstance(x, list):
        return [_strip(v) for v in x]
    return x


@pytest.fixture
def truth_closures(monkeypatch):
    """the static / cmax closures of fixed_job are TRUTH closures (G6 builds set closures for a real geometry run); here they run on the truth backend even inside the geometry context."""
    real = P.static_interval

    def wrapped(*a, **kw):
        with BR.use_backend(None):
            return real(*a, **kw)
    monkeypatch.setattr(P, "static_interval", wrapped)


def test_default_check_world_is_world(gw):
    w = object()
    c = SimpleNamespace(world=w, check_world=None)
    assert PS.check_world(c) is w and not PS.geo_mode(c)
    c2 = SimpleNamespace(world=w, check_world=gw)
    assert PS.check_world(c2) is gw and PS.geo_mode(c2)
    assert PS.Ctx.__dataclass_fields__["check_world"].default is None


def test_calls_read_check_world(gw, monkeypatch):
    from world_model.v2.backends import rule1_contents as R1
    seen = []
    monkeypatch.setattr(R1, "run_cell", lambda *a, **kw: seen.append(kw["world"]) or [])
    for cw in (None, gw):
        c = SimpleNamespace(rule1=None, task="box", world="truth", check_world=cw)
        PS.run_rule1(c, 0.0, 1.0, None, 0.5)
    assert seen == ["truth", gw]
    got = []
    for cw in (None, gw):
        c = SimpleNamespace(pre_rows=lambda w, wp, t: got.append(w) or [dict(admitted=True)], plan=dict(wp=None), task="box", world="truth", check_world=cw,
                            pt="box", ep=None, grasp_card=None)
        try:
            PS._phase_pregrasp(c)
        except Exception:
            pass                                                  # only the rows call matters here
    assert got == ["truth", gw]


def test_truth_record_default_and_no_leak(gw, tmp_path, truth_closures):
    plan = _plan(tmp_path)

    def run(**kw):
        return PS.fixed_job(("box", 0, *EPS, plan), method="poslift", make_skills=lambda w: {"weigh": Contradict(w)}, **kw)
    a = run()
    assert "error" not in a, a.get("tb")
    b = run(check_world=gw)                                      # geometry run (stops at T3, before any row)
    assert "error" not in b, b.get("tb")
    assert BR._BACKEND_OVERRIDE is None                          # restored after a normal return
    c = run()
    assert json.dumps(_strip(a), sort_keys=True, default=str) == json.dumps(_strip(c), sort_keys=True, default=str)     # truth after geometry == truth before

    def boom(w):
        raise RuntimeError("boom in the probe phase")
    d = PS.fixed_job(("box", 0, *EPS, plan), method="poslift", make_skills=boom, check_world=gw)
    assert d["outcome"] == "error" and "boom" in d["error"]
    assert BR._BACKEND_OVERRIDE is None                          # restored after an exception


def test_reask_geo_facts_no_truth(gw, tmp_path, monkeypatch, truth_closures):
    monkeypatch.setattr(PR, "_geo_check_task", lambda t: None)      # this mock world runs the task 'box'; geo_facts refuses a non-geometry task (that refusal is the fail-closed path, tested below)
    plan = _plan(tmp_path)
    got = []

    def boom(task, cur_pd, ev, check, **kw):
        got.append(kw)
        return {}, None, dict(kind="proposer_error", status="plan_rejected"), dict(n_asks=1, attempts=[], proposer_error="mock", wall_s=0.0)
    monkeypatch.setattr(PS.PP, "reask_rule2_until_accepted", boom)
    gw = SimpleNamespace(set_key_data=lambda: {}, gs=TG._gs_priors())      # G3's WIDE priors: a prior the model gave can equal a scene number by coincidence, a narrow synthetic set does (0.2, 0.15 ...)
    for cw in (None, gw):
        r = PS.fixed_job(("box", 0, *EPS, plan), method="poslift", make_skills=lambda w: {"weigh": LowerBound(w)}, check_world=cw,
                         rule1=lambda *a: [], path_rows=lambda *a: [])
        assert "error" not in r, r.get("tb")
    assert len(got) == 2 and "scene_facts" not in got[0] and got[0]["world"] is not None and got[0]["world"] is not gw          # truth mode: the call carries the run's own (truth) world, no set facts
    assert got[1]["world"] is gw
    f = got[1]["scene_facts"]
    seen = {k: f[k] for k in ("task", "geometry", "query_answers", "frame", "grasp")}
    fl = []
    TG._floats(seen, fl)
    hits = sorted({round(t, 4) for t in TG._truth_numbers() for v in fl if abs(v - t) <= 1e-4})
    assert not hits, hits
    json.dumps(f)
    assert f == PR.geo_facts("box", gw.gs, None)                 # derived from the set alone


def test_callback_channel_gets_geo_facts(gw):
    c = SimpleNamespace(check_world=gw, plan=dict(proposer={}), task=TASK)
    f = PS._geo_facts(c)
    assert f["geometry"] and f["task"]["supports"]
    f2 = PS._geo_facts(SimpleNamespace(check_world=gw, plan=dict(proposer=dict(scene_facts={"x": 1})), task=TASK))
    assert f2 == {"x": 1}                                        # the caller's facts (with the query answers) win


def test_is_start_reads_the_set(gw):
    with BR.use_backend(GW):
        sx, sy = (float(v) for v in BR.default_backend().object_box(gw)["xy"][:2])
    tx, ty = (float(v) for v in gw.base_world.obj_xy)
    assert np.hypot(sx - tx, sy - ty) > 0.01                     # the set point and the truth start differ
    c = SimpleNamespace(world=gw.base_world, check_world=gw)
    with BR.use_backend(GW):
        assert PS._is_start(c, dict(obj_xy=[sx, sy], supports=["counter"])) is None
        assert PS._is_start(c, dict(obj_xy=[tx, ty], supports=["counter"])) is not None


def test_d5a_refused_in_geometry_mode(gw):
    c = SimpleNamespace(world=gw.base_world, check_world=gw)
    out = PS.replan_from_rest(c, ep=None)
    assert out["ok"] is False and out["refused_by"] == RR.GEO_REMEASURE_NOT_BUILT == "geo_remeasure_not_built"


def test_geo_facts_failure_ends_reask_closed(gw, tmp_path, monkeypatch, truth_closures):
    """geo_facts raising (here: the mock task 'box' is not a geometry task) must never fall back to the truth scene: no re-ask call, reask_facts_error
    (our facts builder failed: refused_by facts_error, never proposer_error)."""
    plan = _plan(tmp_path)
    called = []
    monkeypatch.setattr(PS.PP, "reask_rule2_until_accepted", lambda *a, **kw: called.append(1))
    r = PS.fixed_job(("box", 0, *EPS, plan), method="poslift", make_skills=lambda w: {"weigh": LowerBound(w)}, check_world=gw, rule1=lambda *a: [], path_rows=lambda *a: [])
    assert not called and r["v2"]["reask_end"] == "reask_facts_error" and "geo_facts" in str(r["v2"]["reasks"][0]["facts_error"])
    assert r["v2"]["reasks"][0]["proposer_error"] is None and r.get("refused_by") != "proposer_error"
