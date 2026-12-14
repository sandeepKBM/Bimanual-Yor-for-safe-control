"""Owner gate M1: backends/geom_world.py, the SET backend (base_sweep's calls answered from a GeometrySet), on the records of the measuring-error study of box_stand
(tests/fast/stand_study.py: 50 worlds, clean + zed2i_lab).  SIMULATION ONLY, no network.  Truth lives only in the test (never in the backend).

  1. test_grown_contains_truth          every grown box contains the true stand of its record
  2. test_crate_upper_contains_truth    the crate hull and the upper size contain the true crate
  3. test_hull_contains_random_members  random members of the interval box (not only the truth) lie in the hull (brute force)
  4. test_missing_field_refuses         removing a field's readings -> GeometryMissing from each call that needs it
  5. test_midpoint_matches_truth_backend_shape  same return types / keys as base_sweep for every call (and the grown scene's geoms are the hull boxes)
  6. test_no_truth_leak                 truth builders patched to raise; a decoy base_world (wrong geometry) changes no answer
"""
import json

import numpy as np
import pytest

from world_model.v2.backends import geom_world as GW
from world_model.v2.core import geometry as G
from world_model.v2.tests.fast import stand_study as ST

pytestmark = ST.SKIP
TASK, CRATE, START, GOAL, F7, RECS = ST.TASK, ST.CRATE, ST.START, ST.GOAL, ST.F7, ST.RECS
_gw, _in_hull, _truth = ST.gw, ST.in_hull, ST.truth


def test_study_loaded():
    assert len({r["world"] for r in RECS}) == 50 and {r["noise"] for r in RECS} == {"clean", "zed2i_lab"}


def test_grown_contains_truth():
    bad = []
    n = 0
    for r in RECS:
        gw = _gw(r)
        gb = GW.grown_boxes(gw)
        for e in r["entities"]:
            if e == CRATE:
                continue
            n += 1
            if not _in_hull(gb[e], _truth(r, e)):
                bad.append((r["world"], r["noise"], r["seed"], e))
    print(f"\ngrown box contains the true board: {n - len(bad)}/{n} (entity x fit), {len(RECS)} fits")
    assert not bad, bad[:10]


def test_crate_upper_contains_truth():
    bad = []
    for r in RECS:
        gw = _gw(r)
        tr = _truth(r, CRATE)
        if not _in_hull(GW.crate_upper(gw), tr):
            bad.append(("hull", r["world"], r["noise"], r["seed"]))
        up = GW.grown_world(gw).box_outer
        if not all(up[i] >= tr[f] - 1e-12 for i, f in enumerate(("sx", "sy", "sz"))):
            bad.append(("size", r["world"], r["noise"], r["seed"]))
    print(f"\ncrate at the upper size contains the true crate: {len(RECS) - len(bad)}/{len(RECS)} fits")
    assert not bad, bad[:10]


def test_hull_contains_random_members():
    rng = np.random.default_rng(0)
    nbad = 0
    for r in RECS[::5]:
        gw = _gw(r)
        for e in r["entities"]:
            b = GW.field_bounds(gw, e)
            hb = GW.hull_box(gw, e)
            for _ in range(20):
                v = {f: rng.uniform(*b[f]) for f in F7}
                if gw.gs.top(e) is not None:                       # a possible stand has its top in the measured top: the height and the top are free, cz follows
                    v["cz"] = rng.uniform(*GW.top_range(gw, e)) - v["sz"] / 2
                nbad += not _in_hull(hb, v)
    assert nbad == 0


@pytest.mark.parametrize("ent,fld", [(CRATE, "sx"), (CRATE, "cx"), (START, "cz"), (START, "sz"), (GOAL, "cx"), (GOAL, "yaw")])
def test_missing_field_refuses(ent, fld):
    rec = RECS[0]
    gw = _gw(rec, drop=(ent, fld))
    poses = [(0, 0.0, 0.0, 0.0)]
    calls = {"supports": lambda: GW.supports(gw), "goal": lambda: GW.goal(gw), "object_box": lambda: GW.object_box(gw), "required_end_pose": lambda: GW.required_end_pose(gw),
             "support_geo": lambda: GW.support_geo(gw, "counter2"), "place_pose_xy": lambda: GW.place_pose_xy(gw), "start_pose": lambda: GW.start_pose(gw),
             "hold_q": lambda: GW.hold_q(gw), "compose": lambda: GW.compose(gw), "sweep": lambda: GW.sweep(gw, poses),
             "supports_bounds": lambda: GW.supports_bounds(gw), "grown_boxes": lambda: GW.grown_boxes(gw)}
    if ent == CRATE:                               # supports_bounds reads only the two supports
        calls.pop("supports_bounds")
        calls.pop("grown_boxes")                   # grown_boxes covers the non-carried entities
    for name, fn in calls.items():
        try:
            fn()
        except G.GeometryMissing:
            continue
        pytest.fail(f"{name} did not raise GeometryMissing with {ent}.{fld} removed")


def test_contradiction_refuses():
    rec = RECS[0]
    g = ST.set_from(rec)
    g.add_reading(CRATE, "cx", G.Reading("measure_box", 5.0, 0.001, "sampled", "x"))      # disjoint from the crate cx set
    with pytest.raises(G.GeometryMissing):
        GW.object_box(GW.GeomWorld(g, TASK))


def test_start_support_rule():
    gw = _gw(RECS[0])
    assert GW.start_support_entity(gw) == START and GW.goal_entity(gw) == GOAL and GW.carried_entity(gw) == CRATE


def test_midpoint_matches_truth_backend_shape():
    from world_model.v2.backends import base_sweep as BSW
    from world_model.v2.envs.table_behind import worlds as SM
    rec = next(r for r in RECS if r["noise"] == "clean" and r["world"] == 1)
    gw = _gw(rec)
    _, tw = SM.behind_world(TASK, rec["world"])             # the truth world: the ORACLE of the comparison only
    t = BSW

    def shape(x):
        if isinstance(x, dict):
            return {k: shape(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return (type(x).__name__, tuple(shape(v) for v in x))
        return type(x).__name__

    def same(a, b, what):
        sa, sb = shape(a), shape(b)
        if isinstance(sa, tuple) and isinstance(sb, tuple):         # list vs tuple of the same length / element types is allowed
            assert len(sa[1]) == len(sb[1]) and sa[1] == sb[1], (what, sa, sb)
        else:
            assert sa == sb, (what, sa, sb)

    same(GW.supports(gw), t.supports(tw), "supports")
    same(GW.goal(gw), t.goal(tw), "goal")
    same(GW.object_box(gw), t.object_box(tw), "object_box")
    same(GW.required_end_pose(gw), t.required_end_pose(tw), "required_end_pose")
    same(GW.support_geo(gw, "counter2"), t.support_geo(tw, "counter2"), "support_geo")
    same(GW.start_pose(gw), t.start_pose(tw), "start_pose")
    same(GW.place_pose_xy(gw), t.place_pose_xy(tw), "place_pose_xy")
    same(GW.hold_q(gw), t.hold_q(tw), "hold_q")
    sp_set = GW.start_pose(gw)
    sp_true = t.start_pose(tw)
    assert np.allclose(sp_set, sp_true, atol=1e-6), (sp_set, sp_true)          # the robot's own pose is MODEL: identical up to the truth settle's drift (~5e-8 rad; the set backend pins the robot in its settle, USER 11-23)
    poses = [(0, *sp_set), (0, sp_set[0] - 0.05, sp_set[1], sp_set[2])]
    rs, rt = GW.sweep(gw, poses), t.sweep(tw, poses)
    same(rs, rt, "sweep")
    assert set(rs) == set(rt)
    assert rs["min_dist"] <= rt["min_dist"] + 1e-6 or rs["min_dist"] <= rt["min_dist"] + 0.02, (rs["min_dist"], rt["min_dist"])      # grown scene never clears more than the member (up to the hold-pose difference)
    # the compiled grown scene carries exactly the hull boxes
    import mujoco
    m = GW.compose(gw)
    gb = GW.grown_boxes(gw)
    for e, hb in gb.items():
        gname = GW.geom_of(gw, e)
        if gname is None:
            continue
        gi = m.geom(gname).id
        assert np.allclose(m.geom_size[gi], hb["half"], atol=1e-9), (e, m.geom_size[gi], hb["half"])
        assert np.allclose(m.geom_pos[gi], hb["centre"], atol=1e-9), e
    # support dict: the point values are the interval midpoints
    sup = GW.supports(gw)
    sb = GW.supports_bounds(gw)
    lo, hi = sb["counter"]["top"]
    assert lo <= sup["counter"]["top"] <= hi and abs(sup["counter"]["top"] - 0.5 * (lo + hi)) < 1e-9


def test_no_truth_leak(monkeypatch):
    import dataclasses
    from world_model.v2.backends import contents_specs as CS
    from world_model.v2.nero.base import geom_prior as GPR
    from world_model.v2.envs.table_behind import worlds as SM
    rec = next(r for r in RECS if r["noise"] == "zed2i_lab" and r["world"] == 3 and r["seed"] == 1)
    nominal = CS.build_world(TASK)
    decoy = dataclasses.replace(nominal, obj_xy=(9.0, 9.0), obj_yaw=0.7, box_outer=(0.9, 0.9, 0.9), counter_centre=(5.0, 5.0, 2.0), counter_half=(0.1, 0.1, 0.1),
                                c2_dxy=(3.0, -3.0), c2_yaw=0.5, support_block=True)

    def boom(*a, **k):
        raise AssertionError("truth builder called by the set backend")
    for mod, names in ((SM, ("behind_world", "task_world")), (GPR, ("draw", "apply")), (CS, ("build_world",))):
        for n in names:
            if hasattr(mod, n):
                monkeypatch.setattr(mod, n, boom)
    a = GW.GeomWorld(ST.set_from(rec), TASK, base_world=nominal)
    b = GW.GeomWorld(ST.set_from(rec), TASK, base_world=decoy)
    for fn in (lambda w: GW.supports(w), lambda w: GW.goal(w), lambda w: GW.object_box(w), lambda w: GW.required_end_pose(w), lambda w: GW.support_geo(w, "counter2"),
               lambda w: GW.place_pose_xy(w)):
        ra, rb = fn(a), fn(b)
        assert json.dumps(ra, sort_keys=True, default=float) == json.dumps(rb, sort_keys=True, default=float), (ra, rb)
    ma, mb = GW.compose(a), GW.compose(b)
    for nm in ("counter", "counter2"):
        ia, ib = ma.geom(nm).id, mb.geom(nm).id
        assert np.allclose(ma.geom_size[ia], mb.geom_size[ib]) and np.allclose(ma.geom_pos[ia], mb.geom_pos[ib]), nm
