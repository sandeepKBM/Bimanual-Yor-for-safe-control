"""perception/house/pick_catalogue.py -- full-object extents of the pickable props by label (the 'catalogue model').  SIMULATION ONLY.

A one-view scan sees one face of an object: the scanned box is a sliver of it (tests/sim/test_hpp_pick_unseen_depth: 1 of 18 cases contained the real geometry with the depth growth alone).  With object tracking
on, the object's identity (the proposal's label) selects its catalogue extents and the box becomes the full model box posed by the tracker; the tracker's own error (obj_tracker.TRACK_ERR_*, MEASURED) is added
as growth by the session as before.  Without tracking the planner uses the SIZED box (backends/hpp_pick_problem: unseen depth + pad).

CATALOGUE  ASSUMED (raised to the user)  the pick set's CAD extents [m] (dx, dy, dz) of a box that holds the object, as a robot with a model library would have; here = the sim prop specs
           (backends/house/pick/props.PROPS size; tests/sim/test_pick_catalogue asserts equal).  A real robot needs its own catalogue.
"""
from __future__ import annotations

import math

import numpy as np

CATALOGUE = {"bottle": (0.048, 0.048, 0.22), "mug": (0.055, 0.055, 0.095), "box": (0.050, 0.050, 0.060), "crate": (0.20, 0.30, 0.20), "basket": (0.22, 0.34, 0.18)}


def extend(prop):
    """-> a copy of the session proposal `prop` (robot frame: centroid, extent, yaw, top_z, base_z, label) whose box is the catalogue box of its label, or None for an unknown label.
    The visible face stays where it is: the box grows away from the camera (robot origin) along the ray, one-sided on the axis that points along it, symmetric on the others; the support plane (base_z) stays and
    the height is the catalogue height (or the scanned one when larger).  MODEL, no sensing beyond the scan and the label."""
    dims = CATALOGUE.get(str(prop.get("label", "")))
    if dims is None:
        return None
    a, b, h = (float(v) for v in prop["extent"])
    big, small = max(dims[0], dims[1]), min(dims[0], dims[1])
    A, B = (big, small) if a >= b else (small, big)           # the catalogue's long side goes on the scan's long axis
    da, db = max(A - a, 0.0), max(B - b, 0.0)
    c = np.asarray(prop["centroid"], float).copy()
    u = c[:2] / max(float(np.linalg.norm(c[:2])), 1e-9)
    yaw = float(prop["yaw"])
    ul = np.array([math.cos(yaw) * u[0] + math.sin(yaw) * u[1], -math.sin(yaw) * u[0] + math.cos(yaw) * u[1]])
    shift = 0.5 * (da * abs(ul[0]) + db * abs(ul[1]))
    c[:2] += shift * u
    H = max(dims[2], h)
    base_z = float(prop["base_z"])
    top_z = base_z + H
    c[2] = 0.5 * (top_z + base_z)
    out = dict(prop)
    out.update(extent=(a + da, b + db, H), centroid=c, top_z=top_z, base_z=base_z)
    return out
