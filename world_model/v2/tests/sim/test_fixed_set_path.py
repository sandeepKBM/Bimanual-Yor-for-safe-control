"""A fixed-base task (no swerve base) runs the geometry-mode loop on a measured set world (GeomWorld).  SIMULATION ONLY, CPU (osmesa), no network, no proposer call.

The set-path calls that branched on `is_base_task` (backend / set query) or read a sim world's attributes (counter_centre, gravcomp, ...) now take the GeomWorld of a fixed-base task too:
  closed_chain._tops              the support tops: the set's tops (= the point world's), within the set bounds
  closed_chain.inputs_for_world   the scene: the grown set scene (geom_world.compose), the hold from the set backend
  static_admission.support_top    the destination support: geom_world.supports
  collision_rows.load_margin_of   the crate set's load margin (geom_world.load_margin) widens the load-vs-world distance on a set world, 0 on a sim world
  probe._rest_envelope            a SIM world (the run episode's truth world) asks the truth backend even inside a set override; a set world keeps the set backend
The GeomWorld is built as tests/sim/test_geom_chain_all_tasks.py builds it (fixture readings, TEST ONLY: the sim's true box, half-width 0).
"""
import os

os.environ.setdefault("MUJOCO_GL", "osmesa")

import numpy as np
import pytest

from world_model.v2.backends import base_route as BR
from world_model.v2.backends import collision_rows as RCOL
from world_model.v2.backends import contents_specs as CS
from world_model.v2.backends import geom_world as GW
from world_model.v2.backends import static_admission as SA
from world_model.v2.backends.carry import probe as P
from world_model.v2.backends.scenes import contents as SC
from world_model.v2.core import tasks as TK
from world_model.v2.planners import closed_chain as CCP
from world_model.v2.tests.sim import test_geom_chain_all_tasks as T


class _Req:
    def __init__(self, task):
        self.param = task


def _build(task):
    chain = T.chain.__wrapped__(_Req(task))
    gs, _probed, _fixture = T.filled.__wrapped__(chain)
    return GW.GeomWorld(gs, task, base_world=CS.build_world(task), entity_geom=dict(chain["binding"].entity_geom))


@pytest.fixture(scope="module", params=("tray4", "pot"))
def gw(request):
    return _build(request.param)


def test_tops_are_the_sets_and_inside_its_bounds(gw):
    task = gw.task
    assert GW.is_fixed(gw)
    with BR.use_backend(GW):
        inp = CCP.inputs_for_world(task, gw)
        tops = CCP._tops(inp)
        sup = GW.supports(gw)
        sb = GW.supports_bounds(gw)
        gb = GW.geo_bounds(gw)
    assert inp.world is gw
    # the set's tops = the point world's (midpoints); the point world is a sim world of the same task
    pt = SC.support_tops(gw.point())
    assert set(tops) == set(pt) and tops["counter"]["top"] == pytest.approx(pt["counter"]["top"])
    assert tops["counter"]["top"] == pytest.approx(sup[GW.start_key(gw)]["top"])
    # within the set bounds: the top lies in [top_lo, top_hi], the xy extent in the hull of every member
    lo, hi = sb[GW.start_key(gw)]["top"]
    assert lo - 1e-9 <= tops["counter"]["top"] <= hi + 1e-9
    outer = sb[GW.start_key(gw)]["outer"]
    for ax, key in ((0, "x"), (1, "y")):
        a, b = tops["counter"][key]
        assert outer["centre"][ax] - outer["half"][ax] - 1e-6 <= a < b <= outer["centre"][ax] + outer["half"][ax] + 1e-6
    assert gb["supports"][GW.start_key(gw)] is not None


def test_scene_is_the_grown_set_scene_and_the_destination_support_is_the_sets(gw):
    task = gw.task
    td = TK.task(task)
    with BR.use_backend(GW):
        inp = CCP.inputs_for_world(task, gw)
        grown = GW.compose(gw)
    assert inp.m.ngeom == grown.ngeom and inp.m.nbody == grown.nbody
    assert not CS.is_set_world(SC.compose(gw.point())) and CS.is_set_world(gw)
    top = SA.support_top(task, gw)
    assert top == GW.supports(gw)[td.goal_support]
    assert set(top) >= {"top", "x", "y"} and top["top"] == pytest.approx(SC.support_tops(gw.point())[td.goal_support]["top"])
    # a sim world keeps its own path
    assert SA.support_top(task, gw.point()) == SC.support_tops(gw.point())[td.goal_support]


def test_rest_pose_of_a_sim_world_asks_the_truth_backend_inside_a_set_override(gw):
    seen = []
    orig = P._rest_envelope_c

    def spy(task, planner, world=None):
        seen.append((BR._BACKEND_OVERRIDE, world))
        raise RuntimeError("stop")
    P._REST.clear()
    P._rest_envelope_c = spy
    try:
        with BR.use_backend(GW):
            for w in (gw.point(), gw):
                with pytest.raises(RuntimeError):
                    P._rest_envelope(gw.task, "closed_chain", w)
    finally:
        P._rest_envelope_c = orig
        P._REST.clear()
    assert seen[0][0] is None and not CS.is_set_world(seen[0][1])           # the sim world: the truth backend
    assert seen[1][0] is GW and CS.is_set_world(seen[1][1])                 # the set world: the set backend
    assert BR._BACKEND_OVERRIDE is None


def test_load_margin_of_a_fixed_base_set_world(gw):
    with BR.use_backend(GW):
        inp = CCP.inputs_for_world(gw.task, gw)
        lm = RCOL.load_margin_of(inp)
        assert lm == pytest.approx(GW.load_margin(gw)) and lm >= 0.0
        assert RCOL.d_min_table_for(inp)["obj_world"] == pytest.approx(RCOL.d_min_table()["obj_world"] + lm)
    inp_sim = CCP.inputs_for_world(gw.task, gw.point())          # a sim world, truth backend: no margin
    assert RCOL.load_margin_of(inp_sim) == 0.0
