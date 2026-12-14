"""The measured top of a support (core/geometry.TOP) in the set backend (backends/geom_world): cz and sz are derived from the top reading, so cz + sz/2 alone counts its error twice and puts the
grown support too high.  And the furniture stand of box_stand as one solid block.  No study data."""
import numpy as np
import pytest

from world_model.v2.backends import geom_world as GW
from world_model.v2.core import geometry as G

TASK = "box_stand"
E_TOP, E_BOT = 0.003, 0.004                         # test values: half-widths of the measured top and bottom heights [m]
CRATE = dict(cx=0.33, cy=-0.22, cz=0.8296, sx=0.18, sy=0.238, sz=0.2178, yaw=0.0)
TOPS = {"counter": 0.7207, "counter2": 0.7207}
STAND = dict(counter=dict(cx=0.40, cy=-0.22, sx=0.3515, sy=1.0163, yaw=0.0), counter2=dict(cx=-1.06, cy=0.22, sx=0.3515, sy=1.0163, yaw=0.05))


def _set(top=True, shift=0.0):
    g = G.GeometrySet()

    def add(e, f, v, h):
        g.add_reading(e, f, G.Reading("measure_scene", v, h, "sampled", "test", 10))
    g.add_entity("crate", "object", ("carried",))
    for f, v in CRATE.items():
        add("crate", f, v, 0.002)
    for e, t in TOPS.items():
        g.add_entity(e, "support", ("goal_support",) if e == "counter2" else ())
        for f, v in STAND[e].items():
            add(e, f, v, 0.004)
        b = 0.007                                   # the floor
        add(e, "cz", 0.5 * (t + b), 0.5 * (E_TOP + E_BOT))
        add(e, "sz", t - b, E_TOP + E_BOT)          # the largest error of a difference: both errors, opposite signs
        if top:
            add(e, G.TOP, t + shift, E_TOP)
    return g


def test_grown_top_is_the_measured_top():
    """the grown goal stand ends at the highest measured top; without the top reading the same data put it E_TOP + E_BOT higher than the measured top allows."""
    with_top = GW.hull_box(GW.GeomWorld(_set(), TASK), "counter2")
    without = GW.hull_box(GW.GeomWorld(_set(top=False), TASK), "counter2")
    z = lambda hb: hb["centre"][2] + hb["half"][2]
    assert z(with_top) == pytest.approx(TOPS["counter2"] + E_TOP, abs=1e-12)
    assert z(without) == pytest.approx(TOPS["counter2"] + E_TOP + E_BOT, abs=1e-12)
    assert with_top["centre"][2] - with_top["half"][2] == pytest.approx(without["centre"][2] - without["half"][2], abs=1e-12)        # the bottom is unchanged
    gw = GW.GeomWorld(_set(), TASK)
    for call in (GW.supports_bounds(gw)["counter2"]["top"], GW.geo_bounds(gw)["supports"]["counter2"]["top"]):
        assert call == pytest.approx((TOPS["counter2"] - E_TOP, TOPS["counter2"] + E_TOP), abs=1e-12)


def test_every_possible_stand_lies_in_the_grown_box():
    """brute force over the errors of the two heights: the true block is inside the hull whatever the errors are."""
    hb = GW.hull_box(GW.GeomWorld(_set(), TASK), "counter2")
    lo, hi = hb["centre"][2] - hb["half"][2], hb["centre"][2] + hb["half"][2]
    for et in np.linspace(-E_TOP, E_TOP, 13):
        for eb in np.linspace(-E_BOT, E_BOT, 13):
            assert lo - 1e-12 <= 0.007 - eb and TOPS["counter2"] - et <= hi + 1e-12


def test_contradicting_top_refuses():
    with pytest.raises(G.GeometryMissing):
        GW.hull_box(GW.GeomWorld(_set(shift=0.05), TASK), "counter2")


def test_top_is_optional_in_the_key_and_the_json():
    a, b = GW.GeomWorld(_set(), TASK), GW.GeomWorld(_set(top=False), TASK)
    assert a.key() != b.key()
    assert GW.GeomWorld(G.GeometrySet.from_json(a.gs.to_json()), TASK).key() == a.key()
    assert set(a.gs.box_hull("counter2")) == set(G.FIELDS) and b.gs.top("counter2") is None
    assert all(set(e["fields"]) == set(G.FIELDS) for e in a.gs.codex_view()["entities"])


def test_the_measured_stand_is_one_solid_block():
    gw = GW.GeomWorld(_set(), TASK)
    m = GW.compose(gw)                                  # strict: every colliding box of the scene has an entity
    boxes = {m.geom(g).name for g in range(m.ngeom) if m.geom_bodyid[g] == 0 and (m.geom(g).name or "").startswith(("counter", "pan_table", "table2"))}
    assert boxes == {"counter", "counter2"}
    g = m.geom("counter2").id
    assert m.geom_size[g][2] * 2 > 0.70 and GW.uncovered_geoms(gw) == []
    pw = GW.point_world(gw)
    assert pw.support_block and pw.c2_yaw == pytest.approx(0.05) and pw.counter_top == pytest.approx(TOPS["counter"], abs=1e-9)
    c = GW.supports(gw)["counter2"]
    assert c["centre"] == pytest.approx((STAND["counter2"]["cx"], STAND["counter2"]["cy"]), abs=1e-9) and c["yaw"] == pytest.approx(0.05)


def test_the_grounder_reads_the_measured_top():
    from world_model.v2.backends import grounder as GR
    gw = GW.GeomWorld(_set(), TASK)
    assert GR._support(gw, "counter2")["top"] == GW.top_range(gw, "counter2")
