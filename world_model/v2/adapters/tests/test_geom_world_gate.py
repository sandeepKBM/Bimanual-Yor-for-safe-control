"""Owner gate M1 (11-20): adapters/geom_world.py, the SET backend (base_sweep's calls answered from a GeometrySet).  SIMULATION ONLY, no network.
PYTHONPATH=. python -m pytest -q -p no:cacheprovider world_model/v2/adapters/tests/test_geom_world_gate.py

Data: the per-fit records of the noise study (nero/results/geom_noise_2026-11-19/varied_1119c/runs/*.json; 50 clean + 200 zed2i_lab = 250 fits), read from this checkout
or, when the runs/ directory is not tracked here, from a sibling worktree.  Each fit gives value (+- the study's max-over-n half-width, halfwidth_<noise>.json) for the
fields the depth fit OBSERVED.  The study never observes many fields (counter cz / sz, most board cx, cy, sx, sz): a set built from the readings alone is incomplete and
the backend refuses it (test_fits_alone_are_incomplete).  To test the hull geometry the gate COMPLETES each set with a FIXTURE reading (value = the record's truth, err = 0,
source MODEL) for the unobserved fields: those fields pass trivially; the containment claim is about the observed intervals + the hull construction, and n_observed per
field is printed.  Truth lives only in the test (never in the backend).

  1. test_grown_contains_truth          every grown box contains the true board / counter of its fit (all 250 fits, every non-carried entity)
  2. test_crate_upper_contains_truth    the crate hull and the upper size contain the true crate (250 fits)
  3. test_hull_contains_random_members  random members of the interval box (not only the truth) lie in the hull (brute force)
  4. test_missing_field_refuses         removing a field's readings -> GeometryMissing from each call that needs it
  5. test_midpoint_matches_truth_backend_shape  same return types / keys as base_sweep for every call (world 0, and the grown scene's geoms are the hull boxes)
  6. test_no_truth_leak                 truth builders patched to raise; a decoy base_world (wrong geometry) changes no answer
"""
import glob
import json
import math
import os

import numpy as np
import pytest

from world_model.v2.core import geometry as G
from world_model.v2.backends import geom_world as GW

HERE = os.path.dirname(os.path.abspath(__file__))
_REL = os.path.join("world_model", "v2", "nero", "results", "geom_noise_2026-11-19", "varied_1119c")
_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
_CANDS = [os.path.join(_ROOT, _REL), os.path.join(_ROOT, "..", "basestop-1116", _REL), os.path.join(_ROOT, "..", "contents-armside2", _REL)]
STUDY = next((os.path.normpath(c) for c in _CANDS if glob.glob(os.path.join(c, "runs", "*.json"))), None)
pytestmark = pytest.mark.skipif(STUDY is None, reason="noise-study runs/ not found")

TASK = "box_bookcase"
F7 = ("cx", "cy", "cz", "sx", "sy", "sz", "yaw")
GOAL, START, CRATE = "bookcase_l1_floor", "counter", "crate"


def _load():
    hw = {nz: json.load(open(os.path.join(STUDY, f"halfwidth_{nz}.json"))) for nz in ("clean", "zed2i_lab")}
    recs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(STUDY, "runs", "*.json")))]
    return hw, recs


HW, RECS = _load() if STUDY else ({}, [])


def _set_from(rec, complete=True, drop=None):
    """GeometrySet of one fit.  drop = (entity, field): leave that field without readings."""
    g = G.GeometrySet()
    for name, er in rec["entities"].items():
        kind = "object" if name == CRATE else "support" if name in (START, GOAL) else "obstacle"
        roles = ("carried",) if name == CRATE else ("goal_support",) if name == GOAL else ()
        g.add_entity(name, kind, roles)
        for f in F7:
            if drop == (name, f):
                continue
            fr = er["fields"].get(f)
            if fr and fr.get("observed") and fr.get("value") is not None:
                e = HW[rec["noise"]][name][f]["max"]
                g.add_reading(name, f, G.Reading("measure_box", float(fr["value"]), float(e), "sampled", f"noise study {rec['noise']}", HW[rec["noise"]][name][f]["n"]))
            elif complete and fr:
                g.add_reading(name, f, G.Reading("gate_fixture", float(fr["truth"]), 0.0, "sampled", "FIXTURE: truth (test only)", None, source="MODEL"))
    return g


def _truth(er, f):
    return float(er["fields"][f]["truth"])


def _in_hull(hb, er, tol=1e-9):
    """the true (folded) box of `er` lies in the hull box hb: 8 corners."""
    cx, cy, cz, sx, sy, sz, yw = (_truth(er, f) for f in F7)
    R = np.array([[math.cos(yw), -math.sin(yw)], [math.sin(yw), math.cos(yw)]])
    ps = hb["yaw"]
    Rh = np.array([[math.cos(ps), math.sin(ps)], [-math.sin(ps), math.cos(ps)]])        # R(-psi)
    c = np.array(hb["centre"])
    for ix in (-1, 1):
        for iy in (-1, 1):
            p = np.array([cx, cy]) + R @ np.array([ix * sx / 2, iy * sy / 2])
            q = Rh @ (p - c[:2])
            if abs(q[0]) > hb["half"][0] + tol or abs(q[1]) > hb["half"][1] + tol:
                return False
    return (cz - sz / 2 >= c[2] - hb["half"][2] - tol) and (cz + sz / 2 <= c[2] + hb["half"][2] + tol)


def _gw(rec, **kw):
    return GW.GeomWorld(_set_from(rec, **kw), TASK)


def test_study_loaded():
    n_obs = {}
    for r in RECS:
        for e, er in r["entities"].items():
            for f in F7:
                n_obs[(e, f)] = n_obs.get((e, f), 0) + bool(er["fields"].get(f, {}).get("observed"))
    print(f"\nSTUDY {STUDY}: n fits = {len(RECS)} ({sum(r['noise'] == 'clean' for r in RECS)} clean, {sum(r['noise'] == 'zed2i_lab' for r in RECS)} zed2i_lab)")
    for e in sorted({k[0] for k in n_obs}):
        print(f"  n observed {e:20s} " + " ".join(f"{f}={n_obs[(e, f)]}" for f in F7))
    assert len(RECS) == 250


def test_fits_alone_are_incomplete():
    """readings only (no fixture): the study never observes every field, so the backend fails closed (no prior, no truth fills the gap)."""
    n_refused = 0
    for r in RECS[:20]:
        gw = _gw(r, complete=False)
        with pytest.raises(G.GeometryMissing):
            GW.supports(gw)
        n_refused += 1
    assert n_refused == 20


def test_grown_contains_truth():
    bad = []
    n = 0
    for r in RECS:
        gw = _gw(r)
        gb = GW.grown_boxes(gw)
        for e, er in r["entities"].items():
            if e == CRATE:
                continue
            n += 1
            if not _in_hull(gb[e], er):
                bad.append((r["world"], r["noise"], r["seed"], e))
    print(f"\ngrown box contains the true board: {n - len(bad)}/{n} (entity x fit), {len(RECS)} fits")
    assert not bad, bad[:10]


def test_crate_upper_contains_truth():
    bad = []
    for r in RECS:
        gw = _gw(r)
        er = r["entities"][CRATE]
        if not _in_hull(GW.crate_upper(gw), er):
            bad.append(("hull", r["world"], r["noise"], r["seed"]))
        up = GW.grown_world(gw).box_outer
        if not all(up[i] >= _truth(er, f) - 1e-12 for i, f in enumerate(("sx", "sy", "sz"))):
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
                er = {"fields": {f: {"truth": v[f]} for f in F7}}
                nbad += not _in_hull(hb, er)
    assert nbad == 0


@pytest.mark.parametrize("ent,fld", [(CRATE, "sx"), (CRATE, "cx"), (START, "cz"), (START, "sz"), (GOAL, "cx"), (GOAL, "yaw"), ("bookcase_mid", "cz")])
def test_missing_field_refuses(ent, fld):
    rec = RECS[0]
    gw = GW.GeomWorld(_set_from(rec, drop=(ent, fld)), TASK)
    poses = [(0, 0.0, 0.0, 0.0)]
    calls = {"supports": lambda: GW.supports(gw), "goal": lambda: GW.goal(gw), "object_box": lambda: GW.object_box(gw), "required_end_pose": lambda: GW.required_end_pose(gw),
             "support_geo": lambda: GW.support_geo(gw, "bookcase_l1"), "place_pose_xy": lambda: GW.place_pose_xy(gw), "start_pose": lambda: GW.start_pose(gw),
             "hold_q": lambda: GW.hold_q(gw), "compose": lambda: GW.compose(gw), "sweep": lambda: GW.sweep(gw, poses), "obstacles": lambda: GW.obstacles(gw),
             "supports_bounds": lambda: GW.supports_bounds(gw), "grown_boxes": lambda: GW.grown_boxes(gw)}
    if ent == CRATE:                               # supports_bounds reads only the two supports
        calls.pop("supports_bounds")
        calls.pop("grown_boxes")                   # grown_boxes covers the non-carried entities
    if ent == "bookcase_mid":                      # a board that no point value needs: only the grown scene and the grown boxes need it
        calls = {k: calls[k] for k in ("compose", "sweep", "obstacles", "grown_boxes", "start_pose")}
    for name, fn in calls.items():
        try:
            fn()
        except G.GeometryMissing:
            continue
        pytest.fail(f"{name} did not raise GeometryMissing with {ent}.{fld} removed")


def test_contradiction_refuses():
    rec = RECS[0]
    g = _set_from(rec)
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
    same(GW.support_geo(gw, "bookcase_l1"), t.support_geo(tw, "bookcase_l1"), "support_geo")
    same(GW.start_pose(gw), t.start_pose(tw), "start_pose")
    same(GW.place_pose_xy(gw), t.place_pose_xy(tw), "place_pose_xy")
    same(GW.levels(), t.levels(), "levels")
    same(GW.hold_q(gw), t.hold_q(tw), "hold_q")
    same(GW.obstacles(gw), t.obstacles(tw), "obstacles")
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
                                bc_dxy=(3.0, -3.0), bc_yaw=0.5, bc_l1_h=0.9, c2_dxy=(4.0, 4.0))

    def boom(*a, **k):
        raise AssertionError("truth builder called by the set backend")
    for mod, names in ((SM, ("behind_world", "task_world")), (GPR, ("draw", "apply")), (CS, ("build_world",))):
        for n in names:
            if hasattr(mod, n):
                monkeypatch.setattr(mod, n, boom)
    a = GW.GeomWorld(_set_from(rec), TASK, base_world=nominal)
    b = GW.GeomWorld(_set_from(rec), TASK, base_world=decoy)
    for fn in (lambda w: GW.supports(w), lambda w: GW.goal(w), lambda w: GW.object_box(w), lambda w: GW.required_end_pose(w), lambda w: GW.support_geo(w, "bookcase_l1"),
               lambda w: GW.place_pose_xy(w)):
        ra, rb = fn(a), fn(b)
        assert json.dumps(ra, sort_keys=True, default=float) == json.dumps(rb, sort_keys=True, default=float), (ra, rb)
    ma, mb = GW.compose(a), GW.compose(b)
    for nm in ("counter", "bookcase_l1_floor", "bookcase_mid", "bookcase_back"):
        ia, ib = ma.geom(nm).id, mb.geom(nm).id
        assert np.allclose(ma.geom_size[ia], mb.geom_size[ib]) and np.allclose(ma.geom_pos[ia], mb.geom_pos[ib]), nm
