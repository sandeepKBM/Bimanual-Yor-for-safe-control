"""Owner gate M7 (11-20): adapters/geom_probe_run.measure_scene / run_scene fill a COMPLETE measured GeometrySet for box_bookcase.  SIMULATION ONLY, no network.
PYTHONPATH=. python -m pytest -q -p no:cacheprovider world_model/v2/adapters/tests/test_geom_probe_fill_gate.py

Data: the per-run records of the scene study nero/results/geom_noise_2026-11-19/fill_1120b/runs/*.json (study_fill.py; worlds 0..49, clean seed 0 + zed2i_lab seeds 0..3; owner run 11-20 on ilabu, EGL) and its half-width
tables halfwidth_<noise>.json (built from the TRAIN worlds 0..39 only, see aggregate_fill.py --train 0:40).  Worlds 40..49 are HELD OUT: their errors were not used for the tables.
Guarantee: sampled (n stated in every print).  A table is a measured max over n, not a bound.

  1. test_in_sample_truth_inside        the true field lies in value +- half-width for every derived field of the train runs (holds by construction: counted)
  2. test_held_out_truth_inside         the same for the held-out runs: the count is printed; asserted >= the floor below
  3. test_sets_are_complete_and_geom_world_builds   a GeometrySet from every record has all 7 fields of every scene entity (none MISSING), and adapters/geom_world builds its strict grown scene
  4. test_grown_contains_truth          the grown box of every non-carried entity contains the true box (train and held-out runs; counted)
  5. test_unobserved_field_stays_missing  a field with no reading (no table entry, or removed) stays MISSING: GeometryMissing from require / box_hull / geom_world
  6. test_no_truth_in_the_probe         measure_scene / run_scene read no truth (source scan) and measure_scene needs only the model for segmentation ids
  7. test_live_scene_probe_world5_clean  one fresh render (osmesa, ~40 s): run_scene with the clean table fills a complete set that contains the true world 5
"""
import glob
import json
import math
import os
import re

import numpy as np
import pytest

from world_model.v2.stack import geometry as G
from world_model.v2.adapters import geom_probe_run as GR
from world_model.v2.adapters import geom_world as GW

HERE = os.path.dirname(os.path.abspath(__file__))
_REL = os.path.join("world_model", "v2", "nero", "results", "geom_noise_2026-11-19", "fill_1120b")
_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
_CANDS = [os.path.join(_ROOT, _REL), os.path.join(_ROOT, "..", "m7-probe", _REL), os.path.join(_ROOT, "..", "basestop-1116", _REL)]
STUDY = next((os.path.normpath(c) for c in _CANDS if glob.glob(os.path.join(c, "runs", "*.json"))), None)
pytestmark = pytest.mark.skipif(STUDY is None, reason="scene-study runs/ not found")

TASK, CRATE, START, GOAL = "box_bookcase", "crate", "counter", "bookcase_l1_floor"
F7 = G.FIELDS
TRAIN = (0, 40)
HELD_OUT_FLOOR = 0.90        # ASSUMED floor for the held-out containment fraction (fields x runs); the printed number is the result
N_BUILD = 6                  # records per noise level whose strict grown scene is compiled (each compile is a few seconds)


def _load():
    recs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(STUDY, "runs", "*.json")))]
    hw = {nz: json.load(open(os.path.join(STUDY, f"halfwidth_{nz}.json"))) for nz in ("clean", "zed2i_lab")}
    return recs, hw


RECS, HW = _load() if STUDY else ([], {})


def _is_train(r):
    return TRAIN[0] <= r["world"] < TRAIN[1]


def _tables(nz):
    et = {e: {f: v["max"] for f, v in fl.items() if f in F7} for e, fl in HW[nz].items()}
    nt = {e: {f: v["n"] for f, v in fl.items() if f in F7} for e, fl in HW[nz].items()}
    return et, nt


def _set_from(rec, drop=None):
    """GeometrySet from one record exactly as run_scene would build it: value +- the half-width of its noise level's table; a field without a derived value or without a table entry gets NO reading."""
    et, nt = _tables(rec["noise"])
    g = G.GeometrySet()
    for name, fl in rec["entities"].items():
        g.add_entity(name, "object" if name == CRATE else "support" if name in (START, GOAL) else "obstacle", ("carried",) if name == CRATE else ("goal_support",) if name == GOAL else ())
        for f in F7:
            if drop == (name, f) or f not in fl or f not in et.get(name, {}):
                continue
            g.add_reading(name, f, G.Reading("measure_scene", float(fl[f]["value"]), float(et[name][f]), "sampled", f"study_fill {rec['noise']}", nt[name][f]))
    return g


def _in_hull(hb, truth, tol=1e-9):
    cx, cy, cz, sx, sy, sz, yw = (truth[f] for f in F7)
    R = np.array([[math.cos(yw), -math.sin(yw)], [math.sin(yw), math.cos(yw)]])
    ps = hb["yaw"]
    Rh = np.array([[math.cos(ps), math.sin(ps)], [-math.sin(ps), math.cos(ps)]])
    c = np.array(hb["centre"])
    for ix in (-1, 1):
        for iy in (-1, 1):
            q = Rh @ (np.array([cx, cy]) + R @ np.array([ix * sx / 2, iy * sy / 2]) - c[:2])
            if abs(q[0]) > hb["half"][0] + tol or abs(q[1]) > hb["half"][1] + tol:
                return False
    return (cz - sz / 2 >= c[2] - hb["half"][2] - tol) and (cz + sz / 2 <= c[2] + hb["half"][2] + tol)


def _count(select):
    n = k = 0
    bad = []
    for r in RECS:
        if not select(r):
            continue
        g = _set_from(r)
        for e, fl in r["entities"].items():
            for f in F7:
                if f in fl and f in g.entities[e].fields and g.entities[e].fields[f].set is not None:
                    iv = g.entities[e].fields[f].set
                    n += 1
                    ok = iv.lo - 1e-12 <= fl[f]["truth"] <= iv.hi + 1e-12
                    k += ok
                    if not ok:
                        bad.append((r["world"], r["noise"], r["seed"], e, f))
    return n, k, bad


def test_study_loaded():
    print(f"\nSTUDY {STUDY}: {len(RECS)} runs; train worlds {TRAIN}; "
          f"clean {sum(r['noise'] == 'clean' for r in RECS)}, zed2i_lab {sum(r['noise'] == 'zed2i_lab' for r in RECS)}; worlds {sorted({r['world'] for r in RECS})}")
    assert len(RECS) >= 24


def test_in_sample_truth_inside():
    n, k, bad = _count(_is_train)
    print(f"\nin-sample: true field inside value +- half-width: {k}/{n} (fields x train runs, sampled)")
    assert not bad, bad[:10]


def test_held_out_truth_inside():
    n, k, bad = _count(lambda r: not _is_train(r))
    print(f"\nheld-out (worlds not in the table): true field inside value +- half-width: {k}/{n} (fields x held-out runs, sampled); outside: {bad[:12]}")
    assert n > 0 and k / n >= HELD_OUT_FLOOR


def test_sets_are_complete_and_geom_world_builds():
    miss, built = [], 0
    for r in RECS:
        g = _set_from(r)
        for e in r["entities"]:
            for f in F7:
                if g.entities[e].fields[f].set is None:
                    miss.append((r["world"], r["noise"], r["seed"], e, f))
    print(f"\nincomplete sets: {len({m[:3] for m in miss})}/{len(RECS)} runs; missing fields {len(miss)}; first {miss[:6]}")
    assert not miss
    for nz in ("clean", "zed2i_lab"):
        for r in [x for x in RECS if x["noise"] == nz][:N_BUILD]:
            gw = GW.GeomWorld(_set_from(r), TASK)
            GW.compose(gw)                                  # strict: raises GeometryMissing when a collidable box has no entity
            GW.supports(gw), GW.goal(gw), GW.object_box(gw)
            built += 1
    print(f"geom_world strict compose + supports/goal/object_box built without GeometryMissing: {built} sets")


def test_grown_contains_truth():
    n = k = 0
    bad = []
    for r in RECS:
        gb = GW.grown_boxes(GW.GeomWorld(_set_from(r), TASK))
        for e, fl in r["entities"].items():
            if e == CRATE:
                continue
            n += 1
            ok = _in_hull(gb[e], {f: fl[f]["truth"] for f in F7})
            k += ok
            if not ok:
                bad.append((_is_train(r), r["world"], r["noise"], r["seed"], e))
    tr = [b for b in bad if b[0]]
    print(f"\ngrown box contains the true box: {k}/{n} (entity x run, sampled); outside: train {len(tr)}, held-out {len(bad) - len(tr)}: {bad[:8]}")
    assert not tr


@pytest.mark.parametrize("ent,fld", [(START, "sz"), ("bookcase_mid", "cx"), ("pan_table", "sy"), ("bookcase_plinth", "cz"), (CRATE, "sz")])
def test_unobserved_field_stays_missing(ent, fld):
    r = RECS[0]
    g = _set_from(r, drop=(ent, fld))
    with pytest.raises(G.GeometryMissing):
        g.require(ent, fld)
    with pytest.raises(G.GeometryMissing):
        g.box_hull(ent)
    with pytest.raises(G.GeometryMissing):
        GW.compose(GW.GeomWorld(g, TASK)) if ent != CRATE else GW.object_box(GW.GeomWorld(g, TASK))
    # a derived field whose (entity, field) has no table entry gets no reading: run_scene's rule, applied here to the table
    et, _ = _tables(r["noise"])
    assert fld in et[ent]
    et2 = {e: {f: v for f, v in fl.items() if (e, f) != (ent, fld)} for e, fl in et.items()}
    assert fld not in et2[ent]


def test_no_truth_in_the_probe():
    src = open(GR.__file__).read()
    a = src.index("def measure_scene")
    body = src[a:]
    for bad in ("geom_xpos", "geom_xmat", "geom_size", "d.xpos", "d.xmat", "xquat", "true_box", "_true_geom_box", "support_tops", "behind_world"):
        assert bad not in body, bad
    import inspect
    assert list(inspect.signature(GR.measure_scene).parameters)[:2] == ["clouds", "m"]          # no MjData, no world


_LIVE = r"""
import importlib, json, os
import numpy as np
from world_model.v2.stack import geometry as G
from world_model.v2.adapters import geom_probe_run as GR
from world_model.v2.adapters import geom_world as GW
S = importlib.import_module("world_model.v2.nero.results.geom_noise_2026-11-19.study")
SF = importlib.import_module("world_model.v2.nero.results.geom_noise_2026-11-19.study_fill")
w, m, d = S._scene("box_bookcase", 5)
hw = json.load(open(os.path.join(os.environ["M7_STUDY"], "halfwidth_clean.json")))
et = {e: {f: v["max"] for f, v in fl.items() if f in G.FIELDS} for e, fl in hw.items()}
nt = {e: {f: v["n"] for f, v in fl.items() if f in G.FIELDS} for e, fl in hw.items()}
gs = G.GeometrySet()
for e in GR.SCENE_ENTITIES:
    gs.add_entity(e, "object" if e == "crate" else "support" if e in ("counter", "bookcase_l1_floor") else "obstacle", ("carried",) if e == "crate" else ("goal_support",) if e == "bookcase_l1_floor" else ())
out = GR.run_scene(m, d, w, gs, et, noise="clean", n_table=nt)
tr = SF.truths(m, d)
miss = sum(gs.entities[e].fields[f].set is None for e in gs.entities for f in G.FIELDS)
ins = sum(gs.entities[e].fields[f].set is not None and gs.entities[e].fields[f].set.lo - 1e-9 <= tr[e][f] <= gs.entities[e].fields[f].set.hi + 1e-9 for e in gs.entities for f in G.FIELDS)
GW.compose(GW.GeomWorld(gs, "box_bookcase"))
print("RESULT " + json.dumps(dict(readings=len(out), missing=int(miss), inside=int(ins), total=len(gs.entities) * len(G.FIELDS))))
"""


@pytest.mark.skipif(os.environ.get("M7_SKIP_LIVE") == "1", reason="live render skipped")
def test_live_scene_probe_world5_clean():
    """one fresh render in a subprocess (MUJOCO_GL=osmesa, CPU): run_scene with the clean table (train worlds) on world 5 (a train world: the table covers it by construction)."""
    import subprocess
    import sys
    env = dict(os.environ, MUJOCO_GL=os.environ.get("MUJOCO_GL", "osmesa"), PYTHONPATH=_ROOT, M7_STUDY=STUDY, BIMANUAL_NO_NETWORK="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    r = subprocess.run([sys.executable, "-c", _LIVE], env=env, capture_output=True, text=True, timeout=900, cwd=_ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    res = json.loads(next(l for l in r.stdout.splitlines() if l.startswith("RESULT "))[7:])
    print(f"\nlive world 5 clean: {res}")
    assert res["missing"] == 0 and res["inside"] == res["total"]
