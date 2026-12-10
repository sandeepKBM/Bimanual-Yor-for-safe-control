"""geom_loop's geometry phase refuses by NAME instead of burning the request budget or crashing.  No physics, no network: the rounds are a stub.

D1  a re-ask that adds no reading and leaves the missing (entity, field) set unchanged  -> refused_by "geometry_missing" at round 2 (not "request_cap" after 8)
D2  a measured field whose target has no error-table entry gets NO reading and is recorded / named as err_table_missing (no half-width is invented)
D3  a carried-crate size interval with lower bound <= 0 (the measurement does not bound the object from below) -> refused_by "geometry_degenerate", never a ValueError from the spec compile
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
    r.build_gw = lambda: setattr(r, "gw", _gw_box((0.232, 0.004)))                 # a real positive-size set: check_degenerate passes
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


def test_d2_the_refusal_names_the_field_without_a_table_entry(monkeypatch):
    def rnd(r, gs):
        _fill({("crate", "cx")})(r, gs)
        r.note_err_missing([dict(entity="crate", field="cx", target="pot:crate", reason="err_table_missing")])
    r, state = _run(monkeypatch, [rnd])
    with pytest.raises(GL._Refuse) as ei:
        r.geometry_phase()
    rec = r.rec["geometry"]["err_table_missing"]
    assert rec == [dict(entity="crate", field="cx", target="pot:crate", reason="err_table_missing", table="/t/scene.json", tables=["/t/scene.json", "/t/plain.json"])]
    assert "err_table_missing" in ei.value.why and "pot:crate" in ei.value.why and "/t/scene.json" in ei.value.why
    assert ei.value.extra["err_table_missing"] == rec


def test_d2_a_missing_pair_whose_target_has_no_table_entry_is_named(monkeypatch):
    """pot: the probe derives no cx / cy / sx / sy for the crate cylinder and its table has none: the refusal says which fields have no table entry."""
    r, state = _run(monkeypatch, [_fill({("crate", "cx"), ("crate", "cy")})])
    r.errs = dict(crate=dict(cz=0.01, sz=0.01, yaw=0.1, cy=0.01))
    from world_model.v2.backends import geom_bind as GB
    monkeypatch.setattr(GB, "bind_from_views", lambda reply, views, geom_ent: types.SimpleNamespace(refusal=None, targets=dict(crate="crate"), entity_geom={}, report={}))
    with pytest.raises(GL._Refuse) as ei:
        r.geometry_phase()
    got = {(x["entity"], x["field"]) for x in ei.value.extra["err_table_missing"]}
    assert got == {("crate", "cx")}                                      # cy has a table entry (it is missing for another reason), cx has none
    assert "crate.cx (err_table_missing: target 'crate'" in ei.value.why and "crate.cy (" not in ei.value.why


def test_d2_run_scene_records_the_field_it_drops(monkeypatch):
    """pot:crate under zed2i_lab has a table entry for cz, sz, yaw only: cx, cy, sx, sy are measured but get NO reading (no half-width is invented) and are listed in `missing`."""
    from world_model.v2.backends import geom_probe_run as GPR
    der = dict(crate={f: dict(value=0.1, how="own plane") for f in ("cx", "cy", "cz", "sx", "sy", "sz", "yaw", "top_z")})
    monkeypatch.setattr(GPR, "measure_scene", lambda clouds, m, targets, **kw: (der, {}))
    gs = _gs()
    miss = []
    out = GPR.run_scene(None, None, None, gs, dict(crate=dict(cz=0.01, sz=0.01, yaw=0.1)), clouds=object(), scene_entities=("crate",), missing=miss)
    assert sorted(f for _, f, _ in out) == ["cz", "sz", "yaw"]
    assert sorted((m["entity"], m["field"], m["target"], m["reason"]) for m in miss) == [("crate", f, "crate", "err_table_missing") for f in ("cx", "cy", "sx", "sy")]     # top_z is no set field: not listed
    assert all(gs.entities["crate"].fields[f].status == "missing" for f in ("cx", "cy", "sx", "sy"))


def _gw_box(sx):
    from world_model.v2.backends import geom_world as GW
    gs = G.GeometrySet()
    for name, kind, roles, iv in (("crate", "object", ("carried",), dict(cx=(0.4, 0.01), cy=(-0.24, 0.01), cz=(0.9, 0.005), sx=sx, sy=(0.26, 0.004), sz=(0.15, 0.003), yaw=(0.0, 0.01))),
                                  ("counter", "support", ("start_support",), dict(cx=(0.33, 0), cy=(-0.22, 0), cz=(0.82, 0.01), sx=(0.4, 0), sy=(0.3, 0), sz=(0.02, 0), yaw=(0.0, 0))),
                                  ("shelf", "support", ("goal_support",), dict(cx=(0.165, 0), cy=(-0.22, 0), cz=(0.96, 0), sx=(0.21, 0), sy=(0.28, 0), sz=(0.02, 0), yaw=(0.0, 0)))):
        gs.add_entity(name, kind, roles)
        for f, (v, e) in iv.items():
            gs.add_reading(name, f, G.Reading("test", v, e, "sampled", "TEST", None))
    return GW.GeomWorld(gs, "box", entity_geom=dict(counter="counter", shelf="shelf"))


def test_d3_a_size_interval_reaching_zero_is_refused_by_name(monkeypatch):
    """crate sx = 0.02 +- 0.03 = [-0.01, 0.05]: members() / size_vertices() would build a crate of size <= 0 (ValueError: size 0 must be positive at the spec compile)."""
    from world_model.v2.backends import contents_specs as CS
    from world_model.v2.backends import geom_world as GW
    ok = _gw_box((0.232, 0.004))
    assert len(GW.members(ok)) > 1 and len(CS.size_vertices(ok)) > 1                    # a positive lower bound: unchanged
    gw = _gw_box((0.02, 0.03))
    for call in (GW.members, CS.size_vertices, GW.require_positive_sizes):
        with pytest.raises(G.GeometryDegenerate) as ei:
            call(gw)
        assert "crate.sx" in str(ei.value) and "-0.0100" in str(ei.value) and ei.value.items == [("crate", "sx", pytest.approx(-0.01), pytest.approx(0.05))]


def test_d3_the_loop_refuses_geometry_degenerate(monkeypatch):
    r, _ = _run(monkeypatch, [_fill(set())])
    r.gw = _gw_box((0.02, 0.03))
    with pytest.raises(GL._Refuse) as ei:
        r.check_degenerate()
    assert ei.value.code == "geometry_degenerate" and ei.value.code in GL.REFUSAL_CODES
    assert ei.value.extra["fields"] == [["crate", "sx", -0.01, 0.05]]
    r.gw = _gw_box((0.232, 0.004))
    r.check_degenerate()                                                                # a positive lower bound passes
