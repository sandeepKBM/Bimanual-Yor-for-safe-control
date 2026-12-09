"""geom_loop's geometry phase refuses by NAME instead of burning the request budget.  No physics, no network: the rounds are a stub.

D1  a re-ask that adds no reading and leaves the missing (entity, field) set unchanged  -> refused_by "geometry_missing" at round 2 (not "request_cap" after 8)
"""
import types

import pytest

from world_model.v2.core import geometry as G
from world_model.v2.runs.carry import geom_loop as GL


def _gs():
    gs = G.GeometrySet()
    gs.add_entity("crate", "object", ("carried",))
    gs.add_entity("counter", "support", ("start_support",))
    return gs


def _run(monkeypatch, rounds, task="tray6"):
    """a _Run whose requests / probes / compose are stubs: `rounds` = a list of callables (run, gs) -> None filling the readings of that round, then compose_check raises GeometryMissing while a field is missing."""
    from world_model.v2.backends import geom_bind as GB
    from world_model.v2.proposer import geo_schema as GSC
    from world_model.v2.proposer import propose as PP
    r = object.__new__(GL._Run)
    r.task, r.i, r.g = task, 0, types.SimpleNamespace(noise="zed2i_lab")
    r.rec = dict(geometry=dict(err_table=dict(path="/t/plain.json"), err_table_scene=dict(path="/t/scene.json")), queries=[], requests=dict(plan=dict(log=[])))
    r.plan_bud, r.log = PP.RequestBudget(8), []
    r.paths, r.views, r.geom_ent = ["p0"], [], {}
    r.readings, r.answers, r.queries_log, r.probed, r.err_missing = [], [], [], set(), {}
    state = dict(n=0)

    def ask(kind, prompt, images=None, system=None):
        r.plan_bud.charge()
        state["n"] += 1
        return dict(ok=True, text="{}", reply=dict(entities=[]))

    def run_probes(probes):
        k = min(state["n"] - 1, len(rounds) - 1)
        rounds[k](r, r.gs)
        return []

    r.ask = ask
    r.run_probes = run_probes
    r.build_gw = lambda: None
    r.answer_queries = lambda q: None

    def compose_check():
        for n, f in r.missing_pairs():
            raise G.GeometryMissing(f"{n}.{f}: no reading (a prior is never used)")
    r.compose_check = compose_check
    monkeypatch.setattr(GSC, "validate_geo_reply", lambda reply: (_gs(), [], []))
    monkeypatch.setattr(GB, "bind_from_views", lambda reply, views, geom_ent: types.SimpleNamespace(refusal=None, targets={}, entity_geom={}, report={}))
    monkeypatch.setattr(GB, "expand_parts", lambda b, gs: None)
    monkeypatch.setattr(GL, "_binding_summary", lambda b: {})
    return r, state


def _fill(skip):
    def f(r, gs):
        for n, e in gs.entities.items():
            for fl in G.FIELDS:
                if (n, fl) not in skip and e.fields[fl].status != "ok":
                    gs.add_reading(n, fl, G.Reading("t", 0.1, 0.01, "sampled", "TEST"))
    return f


def test_d1_unchanged_missing_set_refuses_at_round_2(monkeypatch):
    skip = {("crate", "cx"), ("crate", "cy")}
    r, state = _run(monkeypatch, [_fill(skip)])
    with pytest.raises(GL._Refuse) as ei:
        r.geometry_phase()
    e = ei.value
    assert e.code == "geometry_missing" and e.code in GL.REFUSAL_CODES
    assert state["n"] == 2 and r.plan_bud.used == 2                     # one re-ask, not 8 requests ending in request_cap
    assert sorted(map(tuple, e.extra["missing"])) == sorted(skip) and e.extra["model_visible"] is True
    assert "crate.cx" in e.why


def test_d1_a_round_that_adds_a_reading_is_asked_again(monkeypatch):
    r, state = _run(monkeypatch, [_fill({("crate", "cx"), ("crate", "cy")}), _fill({("crate", "cy")}), _fill(set())])
    r.geometry_phase()                                                   # round 2 read cx (a new reading): asked again, round 3 completes the set
    assert state["n"] == 3
