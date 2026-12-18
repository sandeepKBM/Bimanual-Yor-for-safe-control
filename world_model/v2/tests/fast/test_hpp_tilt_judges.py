"""planners/hpp/server claw-tilt JUDGES (review 2026-12-15): the range tolerance never extends the user range, and the TIMED path's tilt is judged (range + constancy).  The server runs in the HPP
env (no pyhpp here), so the functions under test are read from its source."""
import ast
import pathlib

import pytest

from world_model.v2.planners import hpp_plan as HP

SRC = pathlib.Path(HP.__file__).parent / "hpp" / "server.py"
CFG = dict(range_deg=[-10.0, 30.0])
P = dict(grasp=dict(tilt=CFG))


@pytest.fixture(scope="module")
def S():
    want = {"tilt_cfg", "tilt_in_range", "recheck_tilt", "TILT_TOL_DEG"}
    tree = ast.parse(SRC.read_text())
    name = lambda n: n.targets[0].id if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) else getattr(n, "name", None)
    ns = {}
    exec(compile(ast.Module([n for n in tree.body if name(n) in want], []), str(SRC), "exec"), ns)
    return ns


def _t(left, right):
    return dict(left=dict(tilt_deg=left), right=dict(tilt_deg=right))


def test_user_range_is_exact_and_jg_uses_the_inner_range(S):
    f, tol = S["tilt_in_range"], S["TILT_TOL_DEG"]
    assert f(CFG, _t(30.0, -10.0)) and not f(CFG, _t(30.1, 0.0)) and not f(CFG, _t(0.0, -10.1))      # exact: the tolerance does not extend [-10, 30]
    assert not f(CFG, _t(30.0 + 1e-6, 0.0))
    assert f(CFG, _t(30.0 - tol, -10.0 + tol), inner=True)                                            # the JG acceptance: [lo + tol, hi - tol]
    for bad in (_t(30.1, 0.0), _t(30.0, 0.0), _t(29.9, 0.0), _t(0.0, -10.1), _t(0.0, -9.9)):
        assert not f(CFG, bad, inner=True), bad


def _tb(lo_l, hi_l, lo_r, hi_r):
    return dict(range_deg=[-10.0, 30.0], left=dict(min=lo_l, max=hi_l), right=dict(min=lo_r, max=hi_r))


def test_timed_path_tilt_is_judged(S):
    f = S["recheck_tilt"]
    sol = dict(tilt=dict(tilt_deg=dict(left=18.65, right=-8.40)))
    assert f(P, sol, _tb(18.64, 18.66, -8.41, -8.39)) == {}                                           # constant inside the tolerance
    assert f(P, sol, None) == {} and f(dict(grasp={}), sol, _tb(99, 99, 99, 99)) == {}                # no tilt block / crate locked: nothing to judge
    r = f(P, sol, _tb(18.0, 18.66, -8.41, -8.39))                                                     # left drifts 0.65 deg: constancy
    assert set(r) == {"left"} and "not the grasp" in r["left"]
    r = f(P, sol, _tb(18.64, 18.66, -8.41, 30.2))                                                     # right leaves the user range
    assert set(r) == {"right"} and "outside the range" in r["right"]
    r = f(P, dict(), _tb(18.64, 18.66, -8.41, -8.39))                                                 # no solved tilt: cannot be judged -> not ok
    assert set(r) == {"left", "right"}


def test_residual_labels_are_not_the_old_ones():
    from world_model.v2.runs import hpp_smoke
    src = pathlib.Path(hpp_smoke.__file__).read_text()
    assert "left vs right hand crate pose" not in src and "lever-arm" in src
    srv = SRC.read_text()
    assert "closed_chain_residual_note" in srv and "the meaning CHANGED" in srv
