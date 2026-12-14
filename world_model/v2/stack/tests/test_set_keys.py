"""G1 (11-20): cache keys over the SET (M6) and the set backend's API.  SIMULATION ONLY, CPU, no network.
PYTHONPATH=. BIMANUAL_PLAN_CACHE=<fresh dir> python -m pytest -q -p no:cacheprovider world_model/v2/stack/tests/test_set_keys.py

  test_set_keys_differ              sets differing by 1e-6 in one interval end / entity_geom / base_dpose / a missing field -> distinct keys
  test_set_key_stable               same set: reading order, JSON round trip, fresh GeomWorld object -> same key and same repr
  test_set_key_ignores_truth_fields the base world's geometry / contents fields are not in the key
  test_replace_does_not_share_cache dataclasses.replace(gw, ...) has its own _cache
  test_repr_no_alias_after_address_reuse  the repr of a collected world never equals the repr of a different set
  test_members_eleven / test_start_support_role / test_hold_q_signature
"""
import dataclasses
import gc
import json

import numpy as np
import pytest

from world_model.v2.backends import geom_world as GW
from world_model.v2.core import geometry as G

TASK = "box_stand"



# ----------------------------------------------------------------------------------------------------------------------- a small synthetic set
def _gs(shift=0.0, order=1, drop=None, extra_role=False):
    """crate on the start counter, a goal support and an upper board.  Values are plausible, not any drawn world."""
    g = G.GeometrySet()
    spec = {"crate": ("object", ("carried",), dict(cx=0.40, cy=-0.20, cz=0.915, sx=0.20, sy=0.30, sz=0.15, yaw=0.0), dict(cx=0.006, cy=0.005, cz=0.005, sx=0.013, sy=0.010, sz=0.007, yaw=0.027)),
            "counter": ("support", ("start_support",) if extra_role else (), dict(cx=0.33, cy=-0.22, cz=0.79, sx=0.40, sy=0.30, sz=0.06, yaw=0.0), dict(cx=0.05, cy=0.01, cz=0.003, sx=0.13, sy=0.01, sz=0.003)),
            "counter2": ("support", ("goal_support",), dict(cx=-0.50, cy=0.20, cz=0.80, sx=0.30, sy=0.80, sz=0.02, yaw=0.1), dict(cx=0.005, cy=0.005, cz=0.003, sx=0.005, sy=0.005, sz=0.003, yaw=0.01)),
            "upper_board": ("obstacle", (), dict(cx=-0.50, cy=0.20, cz=1.10, sx=0.30, sy=0.80, sz=0.02, yaw=0.1), dict(cx=0.005, cy=0.005, cz=0.003, sx=0.005, sy=0.005, sz=0.003, yaw=0.01))}
    names = list(spec) if order == 1 else list(reversed(list(spec)))
    for name in names:
        kind, roles, vals, hw = spec[name]
        g.add_entity(name, kind, roles)
        fields = list(vals) if order == 1 else list(reversed(list(vals)))
        for f in fields:
            if drop == (name, f):
                continue
            v = vals[f] + (shift if (name, f) == ("crate", "cx") else 0.0)
            g.add_reading(name, f, G.Reading("measure_box", v, hw.get(f, 0.0), "sampled", "test fixture", 10))
    return g


@pytest.fixture(scope="module")
def base_world():
    from world_model.v2.backends import contents_specs as CS
    return CS.build_world(TASK)


def _gw(base_world, **kw):
    ek = {k: kw.pop(k) for k in ("entity_geom", "base_dpose") if k in kw}
    return GW.GeomWorld(_gs(**kw), TASK, base_world, **ek)


# ----------------------------------------------------------------------------------------------------------------------- set keys
def test_set_keys_differ(base_world):
    k0 = _gw(base_world).key()
    keys = {
        "interval_end": _gw(base_world, shift=1e-6).key(),
        "entity_geom": _gw(base_world, entity_geom={"upper_board": "lid_board"}).key(),
        "base_dpose": _gw(base_world, base_dpose=(0.01, 0.0, 0.0)).key(),
        "missing_field": _gw(base_world, drop=("upper_board", "sz")).key(),
        "role": _gw(base_world, extra_role=True).key(),
    }
    assert len({k0, *keys.values()}) == 6, (k0, keys)
    assert dataclasses.replace(_gw(base_world), base_dpose=(0.01, 0.0, 0.0)).key() == keys["base_dpose"]


def test_set_key_stable(base_world):
    a, b = _gw(base_world), _gw(base_world, order=2)
    assert a.key() == b.key() and repr(a) == repr(b)
    c = GW.GeomWorld(G.GeometrySet.from_json(a.gs.to_json()), TASK, base_world)
    assert c.key() == a.key() and repr(c) == repr(a)
    # a prior never enters the key
    d = _gw(base_world)
    d.gs.set_prior("crate", "cx", 0.0, 1.0, "guess")
    assert d.key() == a.key()


def test_set_key_ignores_truth_fields(base_world):
    a = _gw(base_world)
    truth = dataclasses.replace(base_world, obj_xy=(0.55, -0.31), obj_yaw=0.2, box_outer=(0.22, 0.28, 0.17), contents_kg=2.5, counter_centre=(0.4, -0.3, 0.8), c2_dxy=(0.03, -0.02), c2_yaw=0.05)
    b = GW.GeomWorld(_gs(), TASK, truth)
    assert a.key() == b.key() and repr(a) == repr(b)
    assert "obj_xy" not in json.dumps(a.set_key_data()) and "contents" not in json.dumps(a.set_key_data())


def test_replace_does_not_share_cache(base_world):
    gw = _gw(base_world)
    gw._cache["x"] = 1
    r = dataclasses.replace(gw, base_dpose=(0.01, 0.0, 0.0))
    assert r._cache is not gw._cache and "x" not in r._cache and r.base_dpose == (0.01, 0.0, 0.0)


def test_repr_no_alias_after_address_reuse(base_world):
    seen = {}
    for i in range(200):
        gw = _gw(base_world, shift=i * 1e-4)
        r = repr(gw)
        assert seen.setdefault(r, i) == i, (r, i, seen[r])      # one repr per distinct set, however often an address is reused
        del gw
        if i % 50 == 0:
            gc.collect()
    assert len(seen) == 200


# ----------------------------------------------------------------------------------------------------------------------- planner point reads
# ----------------------------------------------------------------------------------------------------------------------- set backend API
def test_start_support_role(base_world):
    a = _gw(base_world, extra_role=True)
    assert GW.start_support_entity(a) == "counter" and GW.geom_of(a, "counter") == "counter"
    gs = _gs(extra_role=False)
    gs.entities["counter"].roles.add("start_support")
    assert GW.start_support_entity(GW.GeomWorld(gs, TASK, base_world)) == "counter"
    gs2 = _gs()                                       # a renamed start support only found through its role
    e = gs2.entities.pop("counter")
    e.name = "table_a"
    e.roles.add("start_support")
    gs2.entities["table_a"] = e
    gw2 = GW.GeomWorld(gs2, TASK, base_world)
    assert GW.start_support_entity(gw2) == "table_a" and GW.geom_of(gw2, "table_a") == "counter"
    gs3 = _gs(extra_role=True)
    gs3.entities["upper_board"].roles.add("start_support")
    with pytest.raises(G.GeometryMissing):
        GW.start_support_entity(GW.GeomWorld(gs3, TASK, base_world))
    assert "start_support" in G.ROLES


def test_members_eleven(base_world):
    gw = _gw(base_world)
    ms = GW.members(gw)
    assert len(ms) == 11 and ms[0] is gw.point()
    xs = {(m.obj_xy, m.obj_yaw, m.box_outer) for m in ms}
    assert len(xs) == 11
    b = GW.object_box_bounds(gw)
    corner = [m for m in ms if m.box_outer == (b["sx"][1], b["sy"][1], b["sz"][1]) and m.obj_xy != ms[0].obj_xy]
    assert len(corner) == 8
    assert all(m.base_dpose == (0.0, 0.0, 0.0) for m in ms)
    # the goal support stays where the set puts it: the goal world position (mirror of the crate + c2_dxy) is the same for every member
    from world_model.v2.backends.scenes import base_scene as BS
    pos = [BS.support_tops_behind(m)["counter2"] for m in ms]
    pos = [(*p["x"], *p["y"]) for p in pos]
    assert np.allclose(pos, pos[0], atol=1e-9)
    # degenerate intervals collapse the member list
    g = G.GeometrySet()
    for name, kind, roles, v in (("crate", "object", ("carried",), (0.4, -0.2, 0.9, 0.2, 0.3, 0.15, 0.0)), ("counter", "support", (), (0.33, -0.22, 0.79, 0.4, 0.3, 0.06, 0.0)),
                                 ("counter2", "support", ("goal_support",), (-0.5, 0.2, 0.8, 0.3, 0.8, 0.02, 0.0))):
        g.add_entity(name, kind, roles)
        for f, x in zip(G.FIELDS, v):
            g.add_reading(name, f, G.Reading("p", x, 0.0, "sampled", "fixture", 1))
    assert len(GW.members(GW.GeomWorld(g, TASK, base_world))) == 1


def test_hold_q_signature_and_dpose(base_world, monkeypatch):
    calls = []
    monkeypatch.setattr(GW.BSW, "hold_q", lambda w, grasp=None: calls.append((w, grasp)) or {"left": [0.0]})
    gw = _gw(base_world, base_dpose=(0.05, -0.05, 10.0))
    GW.hold_q(gw)
    GW.hold_q(gw, "G")
    assert calls[0][0] is gw.point() and calls[0][1] is None and calls[1][1] == "G"
    assert gw.point().base_dpose == (0.05, -0.05, 10.0)               # the point world carries the base_dpose
    assert _gw(base_world).point().base_dpose == (0.0, 0.0, 0.0)
    assert repr(gw).startswith("GeomWorld(key=") and gw.key() in repr(gw)


# 11-21: the carry compile reads the measured `loaded:<task>/<level>` key of the END card (base_route.carry_tracking_margin); none is valid yet (production refuses missing_card).  SYNTHETIC TEST FIXTURE card
# (stack/tests/synthetic_card.py: margin 0, tagged SYNTHETIC) so this file tests its own logic; it asserts no production card value.  No production fallback.
import pytest  # noqa: E402
from world_model.v2.stack.tests.synthetic_card import synthetic_loaded_card_module  # noqa: E402,F401


@pytest.fixture(scope="module", autouse=True)
def _synthetic_loaded_card(synthetic_loaded_card_module):
    return synthetic_loaded_card_module
