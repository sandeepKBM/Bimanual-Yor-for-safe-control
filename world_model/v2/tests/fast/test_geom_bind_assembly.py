"""USER 11-22 (option c): one model entity may cover several sim parts of ONE rigid assembly; parts of different assemblies are still a `split`.  Assembly ids come from the compiled
model (body_weldid; static parts by static_family).  The model scene is built offline (no render, no network); the binder rules run on synthetic segmentation views."""
import os

import numpy as np
import pytest

from world_model.v2.backends import geom_bind as GB

GM = {0: "crate", 1: "counter", 2: "pan_table", 3: "bookcase_l1_floor", 4: "bookcase_l1_base", 5: "bookcase_plinth", 6: "bookcase_mid"}
# rects (v0, v1, u0, u1) on a 200x400 image, identical in every photo; every part > 200 px
RECT = {1: (100, 180, 20, 100), 2: (100, 180, 100, 180), 0: (60, 100, 40, 100), 3: (20, 30, 200, 300), 4: (30, 40, 200, 300), 5: (40, 50, 200, 300), 6: (60, 70, 200, 300)}


def _views(labels=("a", "b")):
    out = []
    for lb in labels:
        g = np.full((200, 400), -1, np.int32)
        for gid, (v0, v1, u0, u1) in RECT.items():
            g[v0:v1, u0:u1] = gid
        out.append(dict(label=lb, gimg=g))
    return out


def _e(name, box, roles=()):
    return dict(name=name, roles=list(roles), boxes={"a": list(box), "b": list(box)})


CRATE = _e("box", (40, 60, 100, 100), ["carried"])
COUNTER = _e("counter", (20, 100, 100, 180), ["start_support"])
TABLE = _e("table", (100, 100, 180, 180))
BOARD = _e("lower_board", (200, 20, 300, 50), ["goal_support"])     # floor + base + plinth stacked
MID = _e("mid", (200, 60, 300, 70))


def _bind(ents, **kw):
    return GB.bind_from_views(dict(entities=ents), _views(), GM, **kw)


def test_lower_board_over_floor_base_plinth_binds_no_split():
    b = _bind([CRATE, COUNTER, TABLE, BOARD, MID])
    assert b.refusal is None, b.refusal
    assert b.members["lower_board"] == ["bookcase_l1_base", "bookcase_l1_floor", "bookcase_plinth"]
    assert b.targets["lower_board"] == "bookcase_l1_floor"                       # representative = the goal-support board
    assert b.entity_geom["lower_board"] == "bookcase_l1_floor"                   # goal_support resolves to the support geom the checker reads (geom_world.entity_geom)
    assert b.targets["box"] == "crate" and "box" not in b.entity_geom and b.targets["table"] == "pan_table" and b.entity_geom["table"] == "pan_table_top"


def test_box_over_counter_and_pan_table_is_still_a_split():
    b = _bind([CRATE, _e("counter", (20, 100, 180, 180), ["start_support"]), BOARD, MID])
    assert b.refusal and b.refusal["kind"] == "split" and b.refusal["items"][0] == dict(kind="split", entity="counter", n_objects=2)


def test_box_over_bookcase_part_and_crate_is_a_split():
    # one box over the plinth and the crate (crate is a free body, the plinth a static board): refused
    ents = [_e("all", (40, 40, 300, 100), ["carried"]), COUNTER, TABLE, _e("lower_board", (200, 20, 300, 40), ["goal_support"]), MID]
    b = GB.bind_from_views(dict(entities=ents), _views(), GM)
    assert b.refusal and "split" in b.refusal["kinds"]


def test_explicit_assembly_own_ids_restore_the_old_rule():
    b = _bind([CRATE, COUNTER, TABLE, BOARD, MID], assembly={s: s for s in GM.values()})
    assert b.refusal and b.refusal["items"][0] == dict(kind="split", entity="lower_board", n_objects=3)


def test_goal_support_role_with_no_box_still_refused():
    ents = [CRATE, COUNTER, TABLE, dict(name="lower_board", roles=["goal_support"], boxes={}), MID]
    b = _bind(ents)
    assert b.refusal and any(i.get("role") == "goal_support" for i in b.refusal["items"] if i["kind"] == "role_entity")


@pytest.fixture(scope="module")
def bookcase_model():
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    from world_model.v2.envs.table_behind import worlds as SM
    from world_model.v2.runs.carry import box_score as BSC
    _, world = SM.behind_world("box_bookcase", 1)
    m, d = BSC._settled(world)
    return m, d


def test_assembly_ids_from_the_compiled_model(bookcase_model):
    import mujoco
    m, d = bookcase_model
    gm = GB.sim_geom_map(m)
    asm = GB.assembly_ids(m, gm)
    book = [n for n in asm if n.startswith("bookcase_")]
    assert len(book) == 8 and {asm[n] for n in book} == {"static:bookcase"}
    assert asm["crate"] == "body:obj" and asm["counter"] == "static:counter" and asm["pan_table"] == "static:pan_table"
    assert len(set(asm.values())) == 4
    # the table is consistent with the model: every static entity is on the world weld root; the 8 bookcase boards form ONE touching cluster (graph connected, distance <= 1 mm)
    from world_model.v2.perception.carry import geom_probe as GP
    for n in book + ["counter", "pan_table"]:
        assert {int(m.body_weldid[m.geom_bodyid[g]]) for g in GP.entity_geoms(m, n)} == {0}
    fr = np.zeros(6)
    ids = {n: GP.entity_geoms(m, n) for n in book}
    seen, todo = {book[0]}, [book[0]]
    while todo:
        a = todo.pop()
        for b in book:
            if b not in seen and min(mujoco.mj_geomDistance(m, d, x, y, 0.01, fr) for x in ids[a] for y in ids[b]) <= 1e-3:
                seen.add(b)
                todo.append(b)
    assert seen == set(book)
    assert {int(m.body_weldid[m.geom_bodyid[g]]) for g in GP.entity_geoms(m, "crate")} == {m.body("obj").id}


# ------------------------------------------------------------------------------------------------------------------------------ per-part readings (no GL: measure_scene stubbed)
def _gs_for(names_kinds):
    from world_model.v2.core import geometry as G
    gs = G.GeometrySet()
    for n, k, roles in names_kinds:
        gs.add_entity(n, k, roles)
    return gs


def test_multi_part_entity_gets_readings_and_intervals_for_all_parts(monkeypatch):
    from world_model.v2.backends import geom_probe_run as GPR
    from world_model.v2.core import geometry as G
    b = _bind([CRATE, COUNTER, TABLE, BOARD, MID])
    gs = _gs_for([("box", "object", ["carried"]), ("counter", "support", ["start_support"]), ("table", "support", []), ("lower_board", "support", ["goal_support"]), ("mid", "support", [])])
    added = GB.expand_parts(b, gs)
    assert added == {"lower_board": ["lower_board#2", "lower_board#3"]} and "lower_board#2" not in b.members["lower_board"]
    parts = {b.targets[n] for n in ("lower_board", "lower_board#2", "lower_board#3")}
    assert parts == {"bookcase_l1_floor", "bookcase_l1_base", "bookcase_plinth"} and gs.entities["lower_board#2"].roles == set() and "goal_support" in gs.entities["lower_board"].roles
    assert not any(x in k for k in gs.entities for x in ("bookcase", "l1_", "plinth"))                 # opaque labels: no sim name in the set
    val = {"bookcase_l1_floor": 0.1, "bookcase_l1_base": 0.2, "bookcase_plinth": 0.3}          # in [-pi/4, pi/4): a yaw reading is folded (an out-of-range value would be read modulo pi/2)

    def fake_measure(clouds, m, entities=GPR.SCENE_ENTITIES, rng=None):
        return {e: {f: dict(value=val.get(e, 0.5), how="stub") for f in G.FIELDS} for e in entities}, {}
    monkeypatch.setattr(GPR, "measure_scene", fake_measure)
    mapping = {e: b.targets.get(e, f"_unbound_{e}") for e in gs.entities}
    errs = {t: {f: 0.01 for f in G.FIELDS} for t in set(mapping.values())}
    out = GPR.run_scene(None, None, None, gs, errs, mapping=mapping, clouds=object(), probe_entity="lower_board")
    for lb, v in (("lower_board", 0.1), ("lower_board#2", 0.2), ("lower_board#3", 0.3)):
        assert {f for e, f, _ in out if e == lb} == set(G.FIELDS)
        for f in G.FIELDS:
            iv = gs.entities[lb].fields[f].set
            assert iv is not None and abs(iv.lo - (v - 0.01)) < 1e-9 and abs(iv.hi - (v + 0.01)) < 1e-9     # each part its own interval
    # a part that the probe does not observe stays without a reading (fail closed, as for a single entity)
    gs2 = _gs_for([("lower_board", "support", ["goal_support"])])
    b2 = GB.Binding(targets={"lower_board": "bookcase_l1_floor"}, members={"lower_board": ["bookcase_l1_base", "bookcase_l1_floor"]}, report={})
    GB.expand_parts(b2, gs2)
    monkeypatch.setattr(GPR, "measure_scene", lambda clouds, m, entities=GPR.SCENE_ENTITIES, rng=None: ({e: ({f: dict(value=1.0, how="stub") for f in G.FIELDS} if e == "bookcase_l1_floor" else {}) for e in entities}, {}))
    GPR.run_scene(None, None, None, gs2, errs, mapping={e: b2.targets[e] for e in gs2.entities}, clouds=object())
    assert all(gs2.entities["lower_board"].fields[f].status == "ok" for f in G.FIELDS) and all(gs2.entities["lower_board#2"].fields[f].status != "ok" for f in G.FIELDS)


def test_exact_bind_counts_a_whole_assembly_and_keeps_the_old_meaning():
    names = {"bookcase_l1_floor", "counter"}
    b = GB.Binding(targets={"bookcase_l1_floor": "bookcase_l1_floor", "counter": "counter"}, members={"bookcase_l1_floor": ["bookcase_l1_floor", "bookcase_l1_base", "bookcase_plinth"], "counter": ["counter"]})
    b.report = {}
    assert GB.exact_bind(b, names)                                                               # but base/plinth ARE all the visible parts of the assembly here: members == the true parts of it
    b.members["bookcase_l1_floor"] = ["bookcase_l1_floor", "counter"]                            # crosses assemblies: not exact
    assert not GB.exact_bind(b, names)
    b.members = {"bookcase_l1_floor": ["bookcase_l1_base"], "counter": ["counter"]}              # wrong part: old meaning
    assert not GB.exact_bind(b, names)
