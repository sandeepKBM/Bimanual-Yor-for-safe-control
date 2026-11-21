"""G1 (11-20): plan / cache keys over the SET (M6), the set backend's new API, and the planner's point reads.  SIMULATION ONLY, CPU, no network.
PYTHONPATH=. BIMANUAL_PLAN_CACHE=<fresh dir> python -m pytest -q -p no:cacheprovider world_model/v2/stack/tests/test_set_keys.py

  test_truth_keys_golden            PlanInputs.key of the truth worlds equals the literals recorded at b0415ad BEFORE the change (R3; slow: plans the geometry, fresh cache)
  test_set_keys_differ              sets differing by 1e-6 in one interval end / entity_geom / base_dpose / a missing field -> distinct keys
  test_set_key_stable               same set: reading order, JSON round trip, fresh GeomWorld object -> same key and same repr
  test_set_key_ignores_truth_fields the base world's geometry / contents fields are not in the key
  test_set_key_backend_independent  PlanInputs.key inside and outside BR.use_backend(gw_backend) is equal (R5)
  test_replace_does_not_share_cache dataclasses.replace(gw, ...) has its own _cache
  test_repr_no_alias_after_address_reuse  the repr of a collected world never equals the repr of a different set
  test_obj_static_reads_point       _obj_static / _x_obj / hold_open_frac read the POINT world, never the base world's true values
  test_members_eleven / test_start_support_role / test_hold_q_signature
"""
import dataclasses
import gc
import json

import numpy as np
import pytest

from world_model.v2.adapters import geom_world as GW
from world_model.v2.stack import geometry as G
from world_model.v2.stack.planners import base_route as BR
from world_model.v2.stack.planners import closed_chain as CC

TASK = "box_bookcase"

# PlanInputs.key() recorded on the unmodified tree (b0415ad), fresh BIMANUAL_PLAN_CACHE, scratchpad/g1/golden.py.  A "refused:" entry = the world has no grasp at the nominal base
# (GraspUnreachable at planning-input build time): the test then expects the same refusal.
GOLDEN = {
    "nominal:box": "741ec392924001dc9ad8",
    "nominal:tray6": "39bb96e702dbf5e2ab43",
    "nominal:tray6_behind": "985400f2b297830b4093",
    "nominal:box_bookcase": "44d25fe7b60ba28d3a75",
}
GOLDEN_WORLDS = {0: 'refused:GraspUnreachable:grasp_unreachable', 1: 'refused:PlanRefused:no in-limit solution at the sample', 2: '72f8b98b7aa957b714e4', 3: '400017179272f2b3cb08', 4: 'refused:GraspUnreachable:grasp_unreachable', 5: 'refused:GraspUnreachable:grasp_unreachable', 6: 'refused:GraspUnreachable:grasp_unreachable', 7: 'refused:GraspUnreachable:grasp_unreachable', 8: 'refused:GraspUnreachable:grasp_unreachable', 9: 'b6dcf67f28358726662b'}
GOLDEN_PREBASE = {5: '034fd72859b1ca256628', 6: '83213c9b3c0993862d2d'}


# ----------------------------------------------------------------------------------------------------------------------- a small synthetic set
def _gs(shift=0.0, order=1, drop=None, extra_role=False):
    """crate on the start counter, a bookcase floor (goal support) and the roof board.  Values are plausible, not any drawn world."""
    g = G.GeometrySet()
    spec = {"crate": ("object", ("carried",), dict(cx=0.40, cy=-0.20, cz=0.915, sx=0.20, sy=0.30, sz=0.15, yaw=0.0), dict(cx=0.006, cy=0.005, cz=0.005, sx=0.013, sy=0.010, sz=0.007, yaw=0.027)),
            "counter": ("support", ("start_support",) if extra_role else (), dict(cx=0.33, cy=-0.22, cz=0.79, sx=0.40, sy=0.30, sz=0.06, yaw=0.0), dict(cx=0.05, cy=0.01, cz=0.003, sx=0.13, sy=0.01, sz=0.003)),
            "bookcase_l1_floor": ("support", ("goal_support",), dict(cx=-0.50, cy=0.20, cz=0.80, sx=0.30, sy=0.80, sz=0.02, yaw=0.1), dict(cx=0.005, cy=0.005, cz=0.003, sx=0.005, sy=0.005, sz=0.003, yaw=0.01)),
            "bookcase_mid": ("obstacle", (), dict(cx=-0.50, cy=0.20, cz=1.10, sx=0.30, sy=0.80, sz=0.02, yaw=0.1), dict(cx=0.005, cy=0.005, cz=0.003, sx=0.005, sy=0.005, sz=0.003, yaw=0.01))}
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
    from world_model.v2.adapters import contents_specs as CS
    return CS.build_world(TASK)


def _gw(base_world, **kw):
    ek = {k: kw.pop(k) for k in ("entity_geom", "base_dpose") if k in kw}
    return GW.GeomWorld(_gs(**kw), TASK, base_world, **ek)


def _inp(gw):
    """a PlanInputs without the model (key() reads world, task, q0, arms limits, wp only)."""
    inp = CC.PlanInputs.__new__(CC.PlanInputs)
    inp.world, inp.task, inp.task_name, inp.wp = gw, CC.kind_of(TASK), TASK, None
    inp.q0 = {s: np.linspace(-0.5, 0.5, 7) for s in CC.SIDES}
    inp.arms = {s: type("A", (), dict(lo=np.full(7, -2.0), hi=np.full(7, 2.0)))() for s in CC.SIDES}
    return inp


# ----------------------------------------------------------------------------------------------------------------------- truth keys
def test_truth_keys_golden(tmp_path, monkeypatch):
    from world_model.v2.nero.base import smoke as SM
    for task in ("box", "tray6", "tray6_behind", "box_bookcase"):
        assert CC._nominal_inputs(task).key() == GOLDEN["nominal:" + task], task
    for i, want in GOLDEN_WORLDS.items():
        try:
            got = CC.inputs_for_world(TASK, SM.behind_world(TASK, i)[1]).key()
        except CC.PlanRefused as e:
            got = "refused:" + type(e).__name__ + ":" + str(e.info.get("reason"))
        assert got == want, i
    wp = dataclasses.replace(CC.WaypointPlan(("s0_lift",), ((0, 0, 0.03),), ("hold",)), grasp=(("same", None, 0.0),), pre_base=(((("line", 0.05),), "L1", "tucked"),))
    for i, want in GOLDEN_PREBASE.items():
        try:
            got = CC.inputs_for_world(TASK, SM.behind_world(TASK, i)[1], wp).key()
        except CC.PlanRefused as e:
            got = "refused:" + type(e).__name__ + ":" + str(e.info.get("reason"))
        assert got == want, ("pre_base", i)


# ----------------------------------------------------------------------------------------------------------------------- set keys
def test_set_keys_differ(base_world):
    k0 = _gw(base_world).key()
    keys = {
        "interval_end": _gw(base_world, shift=1e-6).key(),
        "entity_geom": _gw(base_world, entity_geom={"bookcase_mid": "bookcase_top"}).key(),
        "base_dpose": _gw(base_world, base_dpose=(0.01, 0.0, 0.0)).key(),
        "missing_field": _gw(base_world, drop=("bookcase_mid", "sz")).key(),
        "role": _gw(base_world, extra_role=True).key(),
    }
    assert len({k0, *keys.values()}) == 6, (k0, keys)
    assert dataclasses.replace(_gw(base_world), base_dpose=(0.01, 0.0, 0.0)).key() == keys["base_dpose"]
    # the plan key differs the same way
    assert len({_inp(_gw(base_world)).key(), _inp(_gw(base_world, shift=1e-6)).key(), _inp(_gw(base_world, base_dpose=(0.01, 0.0, 0.0))).key()}) == 3


def test_set_key_stable(base_world):
    a, b = _gw(base_world), _gw(base_world, order=2)
    assert a.key() == b.key() and repr(a) == repr(b)
    c = GW.GeomWorld(G.GeometrySet.from_json(a.gs.to_json()), TASK, base_world)
    assert c.key() == a.key() and repr(c) == repr(a)
    assert _inp(a).key() == _inp(b).key() == _inp(c).key()
    # a prior never enters the key
    d = _gw(base_world)
    d.gs.set_prior("crate", "cx", 0.0, 1.0, "guess")
    assert d.key() == a.key()


def test_set_key_ignores_truth_fields(base_world):
    a = _gw(base_world)
    truth = dataclasses.replace(base_world, obj_xy=(0.55, -0.31), obj_yaw=0.2, box_outer=(0.22, 0.28, 0.17), contents_kg=2.5, counter_centre=(0.4, -0.3, 0.8), bc_dxy=(0.03, -0.02), bc_yaw=0.05)
    b = GW.GeomWorld(_gs(), TASK, truth)
    assert a.key() == b.key() and repr(a) == repr(b)
    assert "obj_xy" not in json.dumps(a.set_key_data()) and "contents" not in json.dumps(a.set_key_data())


def test_set_key_backend_independent(base_world):
    gw = _gw(base_world)
    k_out = _inp(gw).key()
    with BR.use_backend(GW):
        k_in = _inp(gw).key()
    assert k_in == k_out
    assert BR._BACKEND_OVERRIDE is None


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
def test_obj_static_reads_point(base_world, monkeypatch):
    gw = _gw(base_world)
    pt = gw.point()
    assert pt is gw.point() and pt.obj_xy == (0.40, -0.20) and pt.box_outer == (0.20, 0.30, 0.15)
    inp = _inp(gw)
    inp2 = _inp(pt)

    class Decoy:                                   # a base world whose true coordinates raise on read
        def __getattr__(self, k):
            raise AssertionError(f"base_world.{k} read")
    gw._cache.pop("world", None)
    x_set = CC._obj_static(inp)(0.0)
    assert np.allclose(x_set, CC._obj_static(inp2)(0.0)) and np.allclose(x_set[:2], (0.40, -0.20))
    assert CC._plan_point(pt) is pt and CC._plan_point(gw) is pt
    # _x_obj reads (obj_xy, obj_yaw) at the point, too
    piece = type("P", (), dict(n=3, p=np.zeros((4, 3))))()
    cc = type("CC", (), dict(pieces={"s0": piece}))()
    f = CC._x_obj(inp, cc, "s0")
    assert np.allclose(f(0.0)[:2], (0.40, -0.20))
    # the set world does not reach its base world's obj_xy: the base world is only read for non-geometry flags
    assert not hasattr(gw, "obj_xy")


def test_hold_open_frac_reads_point(base_world, monkeypatch):
    from world_model.v2.stack.planners import approach as AP
    seen = {}
    NH = AP.importlib.import_module("world_model.v2.nero.contents.nyu_hold")
    monkeypatch.setattr(NH, "hold_opening", lambda *a, **kw: seen.update(kw) or dict(frac=0.5))
    gw = _gw(base_world)
    inp = _inp(gw)
    assert AP.hold_open_frac(inp) == 0.5
    assert seen["grasp_y"] == gw.point().grasp_y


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
    gs3.entities["bookcase_mid"].roles.add("start_support")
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
    # the goal support stays where the set puts it: the bookcase world position (mirror of the crate + bc_dxy) is the same for every member
    from world_model.v2.nero.base import scene as BS
    pos = []
    for m in ms:
        mc = BS.mirror_centre(BS.BC_RETREAT_M, BS.BC_ADVANCE_M)
        xr, yr = BS.mirror(np.asarray(m.obj_xy), mc)
        pos.append((xr - m.box_outer[0] / 2 - BS.BC_GAP_M - BS.BC_DEPTH / 2 + m.bc_dxy[0], yr + m.bc_dxy[1]))
    assert np.allclose(pos, pos[0], atol=1e-9)
    # degenerate intervals collapse the member list
    g = G.GeometrySet()
    for name, kind, roles, v in (("crate", "object", ("carried",), (0.4, -0.2, 0.9, 0.2, 0.3, 0.15, 0.0)), ("counter", "support", (), (0.33, -0.22, 0.79, 0.4, 0.3, 0.06, 0.0)),
                                 ("bookcase_l1_floor", "support", ("goal_support",), (-0.5, 0.2, 0.8, 0.3, 0.8, 0.02, 0.0))):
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
