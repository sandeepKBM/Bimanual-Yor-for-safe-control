"""robots/nero_arm/jaw_opening.theta_hold (the jitted / plain-python scan the HPP server uses) vs backends/carry/nyu_hold.hold_opening (the reference search), claw tilt 0 .. 30 deg in 0.1 deg
steps and the mirrored negative tilts: the same jaw angle (max difference 0.0 rad; the reference is a grid scan, the new one the same scan as a loop)."""
import ast
import pathlib

import numpy as np
import pytest

from world_model.v2.backends.carry import nyu_hold as NH
from world_model.v2.robots.nero_arm import jaw_opening as JO

PITCHES = [round(0.1 * i, 6) for i in range(0, 301)]


def test_equals_hold_opening_over_the_tilt_range():
    P = NH.jaw_params()
    worst = 0.0
    for p in PITCHES + [-v for v in PITCHES[1::10]]:
        worst = max(worst, abs(JO.theta_hold(P, p) - NH.hold_opening(pitch=p)["theta"]))
    assert worst == 0.0, worst


def test_plain_python_path_equals_the_jitted_one():
    """the server (no numba in the HPP env) runs the loop as python: same angles."""
    P = NH.jaw_params()
    py_scan, py_gap = getattr(JO._scan, "py_func", JO._scan), getattr(JO._gap, "py_func", JO._gap)
    saved = JO._scan, JO._gap
    try:
        JO._scan, JO._gap = py_scan, py_gap
        for p in PITCHES[::25]:
            assert JO.theta_hold(P, p) == NH.hold_opening(pitch=p)["theta"]
    finally:
        JO._scan, JO._gap = saved


def test_monotone_in_the_tilt_and_continuous_at_zero():
    P = NH.jaw_params()
    th = np.array([JO.theta_hold(P, p) for p in PITCHES])
    assert (np.diff(th) <= 1e-12).all() and th[0] == NH.hold_opening()["theta"]     # a larger tilt never closes the jaws further


def test_standalone_no_repo_imports():
    src = pathlib.Path(JO.__file__).read_text()
    mods = {n.module for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ImportFrom)} | {a.name for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Import) for a in n.names}
    assert not any(m and m.startswith("world_model") for m in mods)


def test_fast():
    import time
    P = NH.jaw_params()
    JO.theta_hold(P, 1.0)
    t = time.time()
    for p in PITCHES[::10]:
        JO.theta_hold(P, p)
    assert (time.time() - t) / len(PITCHES[::10]) < 5e-3
