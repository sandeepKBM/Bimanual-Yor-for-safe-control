"""Owner gate: the measured geometry of box_stand (backends/geom_probe_run) against the truth, on the records of the measuring-error study (tests/fast/stand_study.py).  SIMULATION ONLY, no network.

  1. test_truth_inside                    every true field lies inside value +- half-width, in every record; the largest error of each field is printed
  2. test_sets_are_complete               no field of any entity is missing; the grown scene and the goal query build
  3. test_grown_contains_truth            the grown box of each stand contains the true stand
  4. test_unobserved_field_stays_missing  a field with no reading stays MISSING: GeometryMissing from require / field_bounds
"""
import pytest

from world_model.v2.backends import geom_world as GW
from world_model.v2.core import geometry as G
from world_model.v2.tests.fast import stand_study as ST

pytestmark = ST.SKIP
N_BUILD = 4                  # records per noise level whose strict grown scene is compiled (each compile is a few seconds)


def test_truth_inside():
    bad, worst = [], {}
    for r in ST.RECS:
        g = ST.set_from(r)
        for e, fl in r["entities"].items():
            for f in ST.F7:
                iv, t = g.entities[e].fields[f].set, fl[f]["truth"]
                worst[(r["noise"], e, f)] = max(worst.get((r["noise"], e, f), 0.0), abs(fl[f]["error"]))
                if iv is None or not (iv.lo - 1e-12 <= t <= iv.hi + 1e-12):
                    bad.append((r["world"], r["noise"], r["seed"], e, f))
    for k, v in sorted(worst.items()):
        print(*k, f"{v:.5f}")
    assert not bad, bad[:10]


def test_sets_are_complete():
    for r in ST.RECS:
        g = ST.set_from(r)
        assert set(g.entities) == {ST.CRATE, ST.START, ST.GOAL}
        assert all(g.entities[e].fields[f].set is not None for e in g.entities for f in ST.F7), (r["world"], r["noise"])
    for nz in ("clean", "zed2i_lab"):
        for r in [x for x in ST.RECS if x["noise"] == nz][:N_BUILD]:
            gw = ST.gw(r)
            GW.compose(gw), GW.goal(gw)


def test_grown_contains_truth():
    bad = []
    for r in ST.RECS:
        gb = GW.grown_boxes(ST.gw(r))
        bad += [(r["world"], r["noise"], r["seed"], e) for e in (ST.START, ST.GOAL) if not ST.in_hull(gb[e], ST.truth(r, e))]
    assert not bad, bad[:10]


@pytest.mark.parametrize("ent,fld", [(ST.CRATE, "sx"), (ST.START, "cz"), (ST.GOAL, "yaw")])
def test_unobserved_field_stays_missing(ent, fld):
    gw = ST.gw(ST.RECS[0], drop=(ent, fld))
    assert gw.gs.entities[ent].fields[fld].set is None
    with pytest.raises(G.GeometryMissing):
        GW.field_bounds(gw, ent)
