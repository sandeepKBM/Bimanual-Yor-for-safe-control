"""tests/fast/shelf_study.py -- the measured sets of box_shelf the geometry gates share: the records of the measuring-error study (runs/geom_noise_study.py, core/results.GEOM_NOISE_SHELF)
and the GeometrySet each record gives, built exactly as geom_probe_run.run_scene builds it (value +- the half-width of the noise level's table).  The entity counter / counter2 is board 2 of the shelf (C12).
No study folder: RECS is empty and the gates skip (SKIP)."""
import glob
import json
import math
import os

import numpy as np
import pytest

from world_model.v2.backends import geom_probe_run as GR
from world_model.v2.backends import geom_world as GW
from world_model.v2.core import geometry as G
from world_model.v2.core import results as RES

TASK, CRATE, START, GOAL = "box_shelf", "crate", "counter", "counter2"
F7 = G.FIELDS
STUDY = RES.GEOM_NOISE_SHELF if all(os.path.exists(os.path.join(RES.GEOM_NOISE_SHELF, f"halfwidth_{nz}.json")) for nz in ("clean", "zed2i_lab")) else None      # the tables are written last
SKIP = pytest.mark.skipif(STUDY is None, reason=f"the measuring-error study of box_shelf is not in {RES.GEOM_NOISE_SHELF}")


def _load():
    recs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(STUDY, "runs", "*.json")))]
    return recs, {nz: json.load(open(os.path.join(STUDY, f"halfwidth_{nz}.json"))) for nz in ("clean", "zed2i_lab")}


RECS, HW = _load() if STUDY else ([], {})


def complete(rec):
    """True when every field of every entity of the record has a derived value and a table entry (the set is complete)."""
    return all(f in rec["entities"].get(e, {}) for e in (CRATE, START, GOAL) for f in F7)


def refused(rec):
    """[(entity, field)] the record has no value for: the probe did not observe them.  In a run the world is refused (geometry_missing) after one re-ask."""
    return [(e, f) for e in (CRATE, START, GOAL) for f in F7 if f not in rec["entities"].get(e, {})]


def tables(nz):
    """({target: {field: half-width}}, {target: {field: n}}) of the noise level, plain target names."""
    errs = {k: {f: v["max"] for f, v in fl.items()} for k, fl in HW[nz].items()}
    ns = {k: {f: v["n"] for f, v in fl.items()} for k, fl in HW[nz].items()}
    return GR.scene_tables(errs, ns, GR.scene_kind(TASK))


def set_from(rec, drop=None):
    """GeometrySet of one record; a field without a derived value or a table entry gets NO reading.  drop = (entity, field): that field stays without a reading."""
    et, nt = tables(rec["noise"])
    g = G.GeometrySet()
    for name, fl in rec["entities"].items():
        g.add_entity(name, "object" if name == CRATE else "support", {CRATE: ("carried",), GOAL: ("goal_support",)}.get(name, ()))
        for f in (*F7, G.TOP):
            if drop == (name, f) or f not in fl or f not in et.get(name, {}):
                continue
            g.add_reading(name, f, GR.scene_reading(f, float(fl[f]["value"]), float(et[name][f]), f"noise study {rec['noise']}", nt[name][f], "gate"))
    return g


def gw(rec, **kw):
    return GW.GeomWorld(set_from(rec, **kw), TASK)


def in_hull(hb, truth, tol=1e-9):
    """the box `truth` {field: value} lies in the hull box hb (its 8 corners)."""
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


def truth(rec, entity):
    return {f: float(rec["entities"][entity][f]["truth"]) for f in F7}


OK = [r for r in RECS if complete(r)]                 # the records the cameras measured completely; the others are refusals (test_geom_probe_shelf_gate.test_refusals_are_counted)
