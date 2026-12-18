"""test_hpp_video_clearance.py -- the GJK distance the HPP pick video's sim-truth clearance uses (runs/house/pick/hpp_video.py).  SIMULATION ONLY, CPU, no rendering.

    PYTHONPATH=. python -m pytest -q -p no:cacheprovider world_model/v2/tests/sim/test_hpp_video_clearance.py

Reference values are independent of GJK: closed-form point-to-box and sphere-to-sphere distance, and a constrained least-squares solve (scipy SLSQP) for polytope-to-polytope.
"""
import numpy as np
import pytest

from world_model.v2.runs.house.pick import hpp_video as HV


def _sup_points(P):
    return lambda dv: P[int(np.argmax(P @ dv))]


def _sup_box(c, R, half):
    return lambda dv: c + R @ (np.sign(R.T @ dv + 1e-300) * half)


def _rand_rot(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def test_point_to_rotated_box_closed_form():
    rng = np.random.default_rng(0)
    for _ in range(200):
        R, half, c = _rand_rot(rng), rng.uniform(0.02, 0.5, 3), rng.normal(size=3)
        p = c + rng.normal(size=3) * 0.8
        loc = R.T @ (p - c)
        ref = float(np.linalg.norm(np.maximum(np.abs(loc) - half, 0.0)))
        got = HV.gjk_distance(_sup_points(p[None, :]), _sup_box(c, R, half))
        assert got == pytest.approx(ref, abs=1e-7)


def test_sphere_to_sphere_closed_form():
    rng = np.random.default_rng(1)
    for _ in range(100):
        c1, c2, r1, r2 = rng.normal(size=3), rng.normal(size=3), rng.uniform(0.01, 0.3), rng.uniform(0.01, 0.3)
        sph = lambda c, r: (lambda dv: c + r * dv / np.linalg.norm(dv))
        ref = max(float(np.linalg.norm(c1 - c2)) - r1 - r2, 0.0)
        assert HV.gjk_distance(sph(c1, r1), sph(c2, r2)) == pytest.approx(ref, abs=1e-7)


def test_polytope_to_box_against_least_squares():
    from scipy.optimize import minimize
    rng = np.random.default_rng(2)
    for _ in range(25):
        R, half, c = _rand_rot(rng), rng.uniform(0.05, 0.3, 3), np.zeros(3)
        P = rng.normal(size=(12, 3)) * 0.1 + rng.normal(size=3) * 0.7
        got = HV.gjk_distance(_sup_points(P), _sup_box(c, R, half))
        # min over lam in simplex, point q in box of |P^T lam - q|
        x0 = np.r_[np.full(len(P), 1.0 / len(P)), np.zeros(3)]

        def f(x):
            return float(np.sum((P.T @ x[:len(P)] - (c + R @ x[len(P):])) ** 2))
        cons = [dict(type="eq", fun=lambda x: np.sum(x[:len(P)]) - 1.0)]
        bnds = [(0, 1)] * len(P) + [(-h, h) for h in half]
        r = minimize(f, x0, method="SLSQP", bounds=bnds, constraints=cons, options=dict(ftol=1e-14, maxiter=500))
        assert got == pytest.approx(float(np.sqrt(max(r.fun, 0.0))), abs=2e-4)


def test_intersecting_is_zero():
    P = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    assert HV.gjk_distance(_sup_points(P), _sup_box(np.array([0.2, 0.2, 0.2]), np.eye(3), np.full(3, 0.5))) == 0.0
