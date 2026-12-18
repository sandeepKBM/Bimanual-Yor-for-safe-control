"""geom_world.load_margin covers every member crate of the measured set against the GROWN crate the scene really holds (no physics: the grown boxes are the set's hulls).

The grown crate (upper size, midpoint pose and yaw) rests on the grown, CAPPED counter top (start_top_cap = cz_hi - sz_lo/2): its bottom is cz_hi - sz_lo/2 at the highest, grown upward only,
so a member whose bottom is cz_lo - sz_hi/2 hangs 2 cz_hw + sz_hw below it.  2^7 corners of the 7 crate intervals x 8 vertices each are checked.
"""
import itertools
import math

import pytest

from world_model.v2.backends import geom_world as GW
from world_model.v2.core import geometry as G

CRATE = dict(cx=(0.40, 0.010), cy=(-0.24, 0.010), cz=(0.906, 0.005), sx=(0.232, 0.004), sy=(0.262, 0.004), sz=(0.152, 0.003), yaw=(0.0, 0.010))      # TEST ONLY: (value, half-width)
COUNTER = dict(cx=(0.33, 0.0), cy=(-0.22, 0.0), cz=(0.82, 0.012), sx=(0.40, 0.0), sy=(0.30, 0.0), sz=(0.02, 0.002), yaw=(0.0, 0.0))                  # its hull top (0.844) is above the crate's cap (0.8365)
GOAL = dict(cx=(0.165, 0.0), cy=(-0.22, 0.0), cz=(0.96, 0.0), sx=(0.21, 0.0), sy=(0.28, 0.0), sz=(0.02, 0.0), yaw=(0.0, 0.0))


def _gw():
    gs = G.GeometrySet()
    for name, kind, roles, iv in (("crate", "object", ("carried",), CRATE), ("counter", "support", ("start_support",), COUNTER), ("counter2", "support", ("goal_support",), GOAL)):
        gs.add_entity(name, kind, roles)
        for f, (v, e) in iv.items():
            gs.add_reading(name, f, G.Reading("test", v, e, "sampled", "TEST", None))
    return GW.GeomWorld(gs, "box_stand", entity_geom=dict(counter="counter", counter2="counter2"))


def _worst_excess(gw):
    """max over the 2^7 corner members and their 8 vertices of (distance to the grown crate - load_margin) [m]."""
    b = GW.field_bounds(gw, "crate")
    gb = GW.geo_bounds(gw)["crate"]
    hb = GW.grown_boxes(gw)[GW.counter_entity(gw)]
    top = hb["centre"][2] + hb["half"][2]                                     # the grown (capped) counter top = the grown crate's bottom
    mid = {f: 0.5 * sum(b[f]) for f in G.FIELDS}
    hx, hy, zlo, zhi = gb["size_hi"][0] / 2, gb["size_hi"][1] / 2, top, top + gb["size_hi"][2]
    c, s = math.cos(mid["yaw"]), math.sin(mid["yaw"])
    lm = GW.load_margin(gw)
    worst = -1e9
    for sel in itertools.product((0, 1), repeat=7):
        m = {f: b[f][k] for f, k in zip(G.FIELDS, sel)}
        cm, sm = math.cos(m["yaw"]), math.sin(m["yaw"])
        for a, bb, zz in itertools.product((-1, 1), repeat=3):
            x = m["cx"] + cm * a * m["sx"] / 2 - sm * bb * m["sy"] / 2
            y = m["cy"] + sm * a * m["sx"] / 2 + cm * bb * m["sy"] / 2
            z = m["cz"] + zz * m["sz"] / 2
            dx, dy = x - mid["cx"], y - mid["cy"]
            u, v = c * dx + s * dy, -s * dx + c * dy
            d = math.sqrt(max(abs(u) - hx, 0.0) ** 2 + max(abs(v) - hy, 0.0) ** 2 + max(zlo - z, z - zhi, 0.0) ** 2)
            worst = max(worst, d - lm)
    return worst, lm


def test_every_member_vertex_is_within_the_margin_of_the_grown_crate():
    gw = _gw()
    worst, lm = _worst_excess(gw)
    assert lm > 0.0
    assert worst <= 1e-12, f"a member vertex is {worst * 1e3:.2f} mm beyond the margin ({lm * 1e3:.2f} mm)"


def test_the_margin_has_the_z_term_2_cz_hw_plus_sz_hw():
    gw = _gw()
    c = GW.geo_bounds(gw)["crate"]
    z = 2 * c["z_hw"] + 0.5 * (c["size_hi"][2] - c["size_lo"][2])
    diag = 0.5 * math.hypot(c["size_hi"][0], c["size_hi"][1])
    assert GW.load_margin(gw) == pytest.approx(math.hypot(c["pos_hw"][0], c["pos_hw"][1], z) + diag * c["yaw_hw"])


def test_a_set_world_without_a_margin_fails_closed():
    """collision_rows.load_margin_of: a GeomWorld under the truth backend (base_sweep.load_margin = 0) or a backend without the call raises; it never answers 0.0 for a set."""
    import types

    from world_model.v2.backends import base_route as BR
    from world_model.v2.backends import collision_rows as RCOL
    gw = _gw()
    inp = types.SimpleNamespace(task_name="box_stand", task="box", world=gw)
    with pytest.raises(RuntimeError, match="set world"):
        RCOL.load_margin_of(inp)                                           # the truth backend is active
    with pytest.raises(RuntimeError, match="set world"):
        with BR.use_backend(types.SimpleNamespace()):                      # a backend with no load_margin
            RCOL.load_margin_of(inp)
    with BR.use_backend(GW):
        assert RCOL.load_margin_of(inp) == pytest.approx(GW.load_margin(gw))
    assert RCOL.load_margin_of(types.SimpleNamespace(task_name="box_stand", task="box", world=None)) == 0.0          # a sim world / None: the truth backend's 0 stands


def _gw_zero():
    zero = {k: {f: (v[0], 0.0) for f, v in d.items()} for k, d in dict(crate=CRATE, counter=COUNTER, counter2=GOAL).items()}
    gs = G.GeometrySet()
    for name, kind, roles in (("crate", "object", ("carried",)), ("counter", "support", ("start_support",)), ("counter2", "support", ("goal_support",))):
        gs.add_entity(name, kind, roles)
        for f, (v, e) in zero[name].items():
            gs.add_reading(name, f, G.Reading("test", v, e, "sampled", "TEST", None))
    return GW.GeomWorld(gs, "box_stand", entity_geom=dict(counter="counter", counter2="counter2"))


def test_map_error_m_covers_load_margin_and_grows_with_the_widths():
    """map_error_m (MODEL set half-width, the plan-time grow of a base drive): finite, >= load_margin, and not smaller for the set with widths than for the same set with every width 0.
    (This fixture's goal support differs from the point scene's own counter2 by a fixed 0.14 m, so the zero-width value is not 0 here: only the ordering is asserted.)"""
    gw, g0 = _gw(), _gw_zero()
    me, m0 = GW.map_error_m(gw), GW.map_error_m(g0)
    assert math.isfinite(me) and me >= GW.load_margin(gw) - 1e-12 and GW.load_margin(g0) == 0.0
    assert me >= m0 - 1e-9
