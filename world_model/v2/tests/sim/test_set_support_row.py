"""A fixed-base set world's support row holds for EVERY member of the measured set, not only the midpoint support.  SIMULATION ONLY, CPU (osmesa), no network, no proposer call.

Counterexample (box task, goal = the wall shelf): shelf cx in [0.1219, 0.2081], sx in [0.1086, 0.2114], yaw +-0.24 rad.  The midpoint shelf spans x in [0.085, 0.245] and passes a crate centre at
x = 0.187; the region common to every member is x in [0.1538, 0.1762] (and the yaw turns it), so the row must fail.  Readings are TEST ONLY (the sim's true box, then the shelf widened).
"""
import os

os.environ.setdefault("MUJOCO_GL", "osmesa")

import numpy as np
import pytest

from world_model.v2.backends import contents_specs as CS
from world_model.v2.backends import geom_world as GW
from world_model.v2.backends import static_admission as SA
from world_model.v2.checks import admit as AD
from world_model.v2.checks import support as SUP
from world_model.v2.core import geometry as G
from world_model.v2.core import tasks as TK
from world_model.v2.tests.sim import test_geom_chain_all_tasks as T


class _Req:
    def __init__(self, task):
        self.param = task


def _build(task):
    chain = T.chain.__wrapped__(_Req(task))
    gs, _probed, _fixture = T.filled.__wrapped__(chain)
    return GW.GeomWorld(gs, task, base_world=CS.build_world(task), entity_geom=dict(chain["binding"].entity_geom))


class _Cont:
    m_lo, m_hi = 0.5, 4.0

    def pi_vertices(self):
        return np.array([[m, 0.0, 0.0, m * 0.05] for m in (0.5, 4.0)])


def _widen(gw, ent, **iv):
    e = gw.gs.entities[ent]
    for f, (v, err) in iv.items():
        e.fields[f] = G.Field()
        gw.gs.add_reading(ent, f, G.Reading("test", v, err, "sampled", "TEST", None))
    return GW.GeomWorld(gw.gs, gw.task, base_world=gw.base_world, entity_geom=dict(gw.entity_geom))


@pytest.fixture(scope="module")
def gw():
    g = _build("box")
    return _widen(g, "shelf", cx=(0.165, 0.0431), sx=(0.16, 0.0514), yaw=(0.0, 0.24))


def _rows(gw, dest):
    t = TK.task("box")
    em, ec = CS.empty_props("box")
    sup = SA.support_top("box", gw)
    geo = SA.support_geo_for(gw, t.goal_support)
    mid = SUP.support_row(t, dest, sup["x"], sup["y"], em, ec, _Cont())
    st = SUP.support_row(t, dest, sup["x"], sup["y"], em, ec, _Cont(), geo=geo)
    return mid, st, geo


def test_midpoint_passes_but_the_set_row_fails_outside_the_common_region(gw):
    mid, st, geo = _rows(gw, (0.187, -0.22))
    assert mid.ok and mid.margin > 0.05                                   # the midpoint shelf x in [0.085, 0.245] holds the COM
    assert "bounds" in geo and geo["bounds"]["sup_centre_hw"][0] == pytest.approx(0.0431) and geo["bounds"]["sup_yaw_hw"] == pytest.approx(0.24)
    assert not st.ok and st.margin < 0                                    # a member shelf (cx 0.1219, sx 0.1086: x in [0.068, 0.176]) does not hold it
    _, inside, _ = _rows(gw, (0.165, -0.22))
    assert inside.ok                                                      # the centre of the common region still passes


def test_admit_one_passes_the_bounds_to_the_support_row(gw, monkeypatch):
    seen = {}

    def fake_admit(t, spec, path, be, support, *a, **k):
        seen["support"] = support
        raise StopIteration

    monkeypatch.setattr(AD, "admit", fake_admit)
    spec = CS.spec_from_total("box", *CS.prior_total("box"), gw.point())
    path = AD.PathSamples({}, {}, None, np.zeros(3))
    with pytest.raises(StopIteration):
        SA._admit_one("box", (0.5, 4.0), gw, spec, path, "hpp", None, pw=gw.point(), be=type("B", (), {"o_ref": lambda self: np.zeros(3)})())
    sup = seen["support"]
    assert len(sup) == 3 and sup[2]["bounds"]["sup_yaw_hw"] == pytest.approx(0.24)         # never the midpoint (x, y) alone


def test_missing_bounds_refuse_by_name(gw, monkeypatch):
    def boom(world, goal):
        raise G.GeometryMissing("no shelf bounds")

    monkeypatch.setattr(SA, "support_geo_for", boom)
    spec = CS.spec_from_total("box", *CS.prior_total("box"), gw.point())
    path = AD.PathSamples({}, {}, None, np.zeros(3))
    out = SA._admit_one("box", (0.5, 4.0), gw, spec, path, "hpp", None, pw=gw.point(), be=type("B", (), {"o_ref": lambda self: np.zeros(3)})())
    assert out["action"].startswith("refuse") and "support_dest" in out["why"] and "MISSING" in out["why"]


def test_rule1_ctx_reads_the_set_backend_on_a_fixed_base_set_world():
    from world_model.v2.backends import base_route as BR
    from world_model.v2.backends import rule1_contents as R1
    gw = _build("tray4")                                # (the box fixture has no reachable hold); Rule 1 must read the SET'S supports and bounds, not SC.support_tops(GeomWorld)
    with BR.use_backend(GW):
        ctx = R1.Ctx("tray4", world=gw)
        assert "bounds" in ctx.support_geo() and ctx.support_geo()["bounds"]["sup_yaw_hw"] < 1e-3
        assert ctx.start_geo()["bounds"] is not None
        sh = TK.task("tray4").shape
        assert ctx.support_geo()["bounds"]["footprint_lo"] == (sh.lx, sh.ly)           # a tray is the task's fixed object model: the model's footprint, not the measured size
        assert ctx.start_support() == GW.supports(gw)["counter"]
        sup, dest = ctx.goal(type("M", (), {"disp": np.zeros(3)})())
        assert sup == GW.supports(gw)[TK.task("tray4").goal_support]
