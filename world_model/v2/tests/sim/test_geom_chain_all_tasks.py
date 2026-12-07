"""Step 3.5 gate: the geometry-mode chain (segmentation views -> binder -> measured GeometrySet -> GeomWorld) builds for EVERY carry task, not only box_bookcase.  SIMULATION ONLY, CPU (osmesa),
no network, no proposer call: the reply is built from the sim segmentation by runs/carry/geo_box_fixtures.fixture_from_views (a stand-in annotator; names = sim entity names).

For each of the 9 carry tasks, world 0 (the task's own world list, noise "clean" probes):
  1. the binder binds the scene's entities (carried -> crate; start support; the goal support when it is not the start support) with no refusal, and binds every visible scene geom;
  2. the scene probe (geom_probe_run.run_scene, noise "clean", the task's scene entities) gives readings; a field the error table has no entry for (the new tray / pot / shelf targets are not measured
     yet) is completed with a FIXTURE reading (the sim's true box, half-width 0, source MODEL; TEST ONLY) so the set is complete; the numbers of the test are never a measurement;
  3. GeomWorld(set, task) answers the support queries (supports, supports_bounds, geo_bounds, start_support, goal) and compose(strict) builds the grown scene with no uncovered geom.
Fixed-base tasks have no base route: start_pose raises NotImplementedError.
"""
import os

os.environ.setdefault("MUJOCO_GL", "osmesa")

import numpy as np
import pytest

from world_model.v2.backends import contents_specs as CS
from world_model.v2.backends import geom_bind as GB
from world_model.v2.backends import geom_probe_run as GPR
from world_model.v2.backends import geom_world as GW
from world_model.v2.core import geometry as G
from world_model.v2.core import registry as RG
from world_model.v2.core import tasks as TK
from world_model.v2.core.worlds import base_scene as BSC
from world_model.v2.perception.carry import geom_probe as GP
from world_model.v2.proposer import geo_schema as GSC
from world_model.v2.proposer import mock as MK
from world_model.v2.runs.carry import box_score as BSCORE
from world_model.v2.runs.carry import geo_box_fixtures as GF
from world_model.v2.runs.carry import geom_loop as GL

TASKS = ("box", "tray2", "tray4", "tray6", "pot", "box_behind", "tray6_behind", "box_bookcase", "box_bookcase_v2")
SIZE = (1104, 621)          # half of the 2208 x 1242 room photos: the binder's pixel rule is scaled to MIN_VIS_PX 200 at full size; at half size a visible entity still has >> 200 px


def _goal_geom(task):
    return next(s["geom"] for s in BSC.scene_of(task)["supports"] if s.get("goal"))


@pytest.fixture(scope="module", params=TASKS)
def chain(request):
    task = request.param
    _, world = RG.get("world_lists", "table_behind")(task, 0)
    m, d = BSCORE._settled(world, task)
    views = GB.segmentation_views(m, d, world, size=SIZE)
    gm = GB.sim_geom_map(m, task)
    fx = GF.fixture_from_views(0, views, gm, SIZE, task)
    ents = MK._norm_fixture(fx)
    reply = MK.geo_reply_fixture(ents)
    gs, _probes, _queries = GSC.validate_geo_reply(reply)
    binding = GB.bind_from_views(reply, views, gm, assembly=GB.assembly_ids(m, gm))
    return dict(task=task, world=world, m=m, d=d, views=views, gm=gm, fx=fx, reply=reply, gs=gs, binding=binding)


def _carried_entity(b):
    return next(n for n, ss in b.members.items() if ss == [BSC.CARRIED])


@pytest.fixture(scope="module")
def filled(chain):
    """the set with readings: ONE scene probe at noise 'clean' on the carried entity (its assembly: the object and its start support, as the loop's first probe), then FIXTURE readings (true box, test only)
    for every field no probe gave."""
    task, gs, b, m, d, world = chain["task"], chain["gs"], chain["binding"], chain["m"], chain["d"], chain["world"]
    errs, ns = GPR.err_table_from_study(GL.err_table_path("clean"))
    errs, ns = GPR.scene_tables(errs, ns, GPR.scene_kind(task))
    GB.expand_parts(b, gs)
    mapping = {e: b.targets.get(e, f"_unbound_{e}") for e in gs.entities}
    out = GPR.run_scene(m, d, world, gs, errs, noise="clean", rng=np.random.default_rng(1000), mapping=mapping, n_table=ns, probe_entity=_carried_entity(b), task=task)
    probed = {(e, f) for e, f, _ in out}
    fixture = []
    for e in gs.entities:
        tb = GP.true_box(m, d, mapping[e], GP.entity_names(task))
        for f in G.FIELDS:
            if (e, f) not in probed:
                gs.add_reading(e, f, G.Reading("gate_fixture", float(tb[f]), 0.0, "sampled", "FIXTURE: true box (test only)", None, source="MODEL"))
                fixture.append((e, f))
    return gs, probed, fixture


def test_binder_binds_the_scene(chain):
    b, task = chain["binding"], chain["task"]
    assert b.refusal is None, b.refusal and b.refusal["evidence"]
    sims = set(chain["gm"].values())
    assert BSC.CARRIED in sims and BSC.START_GEOM in sims
    assert _goal_geom(task) in sims
    bound = {s for ss in b.members.values() for s in ss}
    assert bound == {s for s in sims if any(chain["fx"]["entities"][i]["name"] == s for i in range(len(chain["fx"]["entities"])))}
    carried = [n for n, ss in b.members.items() if ss == [BSC.CARRIED]]
    assert len(carried) == 1 and b.targets[carried[0]] == BSC.CARRIED
    assert carried[0] not in b.entity_geom                      # the carried entity has no scene geom
    assert b.targets[next(e["name"] for e in chain["fx"]["entities"] if "start_support" in e["roles"])] == BSC.START_GEOM


def test_set_builds_and_geom_world_answers(chain, filled):
    task = chain["task"]
    gs, probed, fixture = filled
    carried = _carried_entity(chain["binding"])
    assert {f for e, f in probed if e == carried} >= {"cx", "cy", "yaw"}, "the scene probe gave no pose reading of the carried entity"
    assert all(len(gs.entities[e].fields) == len(G.FIELDS) and gs.entities[e].fields[f].status == "ok" for e in gs.entities for f in G.FIELDS)
    nominal = CS.build_world(task)
    gw = GW.GeomWorld(gs, task, base_world=nominal, entity_geom=dict(chain["binding"].entity_geom))
    td = TK.task(task)
    goal_key, start_key = GW.goal_key(gw), GW.start_key(gw)
    assert start_key == td.start_support and GW.goal_geom_name(gw) == _goal_geom(task)
    assert GW.is_fixed(gw) == (not td.base)
    # support queries
    sup = GW.supports(gw)
    assert start_key in sup and goal_key in sup
    sb = GW.supports_bounds(gw)
    assert set(sb) == {start_key, goal_key}
    gb = GW.geo_bounds(gw)
    assert set(gb["supports"]) == {start_key, goal_key} and gb["crate"]["size_lo"][0] > 0
    assert GW.geom_of(gw, GW.counter_entity(gw)) == BSC.START_GEOM
    assert GW.geom_of(gw, GW.goal_entity(gw)) == _goal_geom(task)
    assert GW.start_support(gw)["top"] == pytest.approx(sup[start_key]["top"])
    # the set's start / goal tops are the sim's (clean noise, completed fields): within 5 mm
    m, d = chain["m"], chain["d"]
    for key, geom in ((start_key, BSC.START_GEOM), (goal_key, _goal_geom(task))):
        true_top = float(d.geom_xpos[m.geom(geom).id][2] + m.geom_size[m.geom(geom).id][2]) if m.geom_type[m.geom(geom).id] == 6 else None
        if true_top is not None:
            assert abs(sup[key]["top"] - true_top) < 5e-3, (key, sup[key]["top"], true_top)
    # goal query (a base task: the route goal of the grown episode, ~1.5 min per task; a fixed-base task: the object start + the kind's goal offset)
    g = GW.goal(gw)
    assert len(g["goal_xy"]) == 2 and np.all(np.isfinite(g["goal_xy"]))
    if GW.is_fixed(gw):
        dx, dy = TK.GOAL_DXY[td.kind]
        ox, oy = GW.object_box(gw)["xy"][:2]
        assert np.allclose(g["goal_xy"], (ox + dx, oy + dy))
        with pytest.raises(NotImplementedError):
            GW.start_pose(gw)
    # the grown scene: every collidable scene box is covered by an entity
    assert GW.uncovered_geoms(gw) == []
    GW.compose(gw, strict=True)
    assert len(GW.members(gw)) >= 1
