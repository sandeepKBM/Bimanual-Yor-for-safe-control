"""controllers/base_mpc: exact prediction, box rows hold for random states / references, brake fallback inside the box, closed loop on an ideal
double integrator (no catch-up above the box after a lag).  No sim."""
import math

import numpy as np
import pytest

from world_model.v2.controllers import base_mpc as M

BOX = M.CommandBox(v=0.5, a=0.5, w=1.0, alpha=1.0)


def test_prediction_matrices_are_exact():
    rng = np.random.default_rng(0)
    mpc = M.BaseMPC(BOX)
    a = rng.normal(size=M.N)
    p0, v0 = 0.3, -0.2
    p, v, P, V = p0, v0, [], []
    for k in range(M.N):
        p, v = p + M.DT_P * v + 0.5 * M.DT_P ** 2 * a[k], v + M.DT_P * a[k]
        P.append(p); V.append(v)
    assert np.allclose(p0 + mpc.tk * v0 + mpc.Sp @ a, P, atol=1e-12)
    assert np.allclose(v0 + mpc.Sv @ a, V, atol=1e-12)


def test_box_rows_hold_for_random_states():
    rng = np.random.default_rng(1)
    for _ in range(60):
        mpc = M.BaseMPC(BOX)
        v0 = np.r_[rng.uniform(-0.3, 0.3, 2), rng.uniform(-0.6, 0.6)]
        p0 = rng.uniform(-1, 1, 3)
        rp = p0 + rng.uniform(-2, 2, 3) * np.ones((M.N, 1))
        rv = rng.uniform(-1, 1, (M.N, 3))
        a0, info = mpc.plan(p0, v0, rp, rv)
        assert not info["fallback"]
        assert math.hypot(a0[0], a0[1]) <= BOX.a + 1e-6 and abs(a0[2]) <= BOX.alpha + 1e-6
        v1 = v0 + M.DT_P * a0
        assert math.hypot(v1[0], v1[1]) <= BOX.v + 1e-6 and abs(v1[2]) <= BOX.w + 1e-6


def test_outside_box_falls_back_to_brake():
    mpc = M.BaseMPC(BOX)
    v0 = np.array([2.0, 0.0, 3.0])                      # far above v / w: no feasible plan
    a0, info = mpc.plan(np.zeros(3), v0, np.zeros((M.N, 3)), np.zeros((M.N, 3)))
    assert info["fallback"] and mpc.n_fallback == 1
    assert math.hypot(a0[0], a0[1]) <= BOX.a + 1e-12 and abs(a0[2]) <= BOX.alpha + 1e-12
    assert a0[0] < 0 and a0[2] < 0


def test_box_refuses_non_positive():
    for bad in (dict(v=0.0), dict(a=-1.0), dict(w=float("nan")), dict(alpha=float("inf"))):
        with pytest.raises(ValueError):
            M.CommandBox(**dict(dict(v=0.5, a=0.5, w=1.0, alpha=1.0), **bad))


def _servo_line(stick=0.0, lag_s=0.0, tau=0.03):
    """a 1 m line: the MPC (velocity state = its own last command, position measured) drives a first-order velocity servo (time constant tau,
    MEASURED-like 0.03 s in sim) that does not move while |command| < stick (static friction) or for the first lag_s seconds."""
    mpc = M.BaseMPC(BOX)
    T, f = M.trap(1.0, BOX.v, BOX.a)
    p, v, vc, t, dmax = np.zeros(3), np.zeros(3), np.zeros(3), 0.0, 0.0
    while t < T + 4.0:
        sv = [f(x) for x in t + mpc.tk]
        rp = np.c_[[s for s, _ in sv], np.zeros(M.N), np.zeros(M.N)]
        rv = np.c_[[w for _, w in sv], np.zeros(M.N), np.zeros(M.N)]
        a0, _ = mpc.plan(p, vc, rp, rv)
        vn, _ = M.BaseMPC.twist_command(p, vc, a0)
        dmax = max(dmax, math.hypot(*(vn - vc)[:2]) / M.DT)
        vc = vn
        target = vc if (t >= lag_s and math.hypot(vc[0], vc[1]) >= stick) else np.zeros(3)
        v = v + (target - v) * M.DT / tau
        p = p + M.DT * v
        t += M.DT
    return p, v, vc, dmax


def test_closed_loop_servo_line_with_lag():
    """the commanded acceleration never leaves the box and the base reaches the goal after a 0.3 s lag (no catch-up spike of the command)."""
    p, v, vc, dmax = _servo_line(lag_s=0.3)
    assert dmax <= BOX.a * (1 + 1e-6)
    assert abs(p[0] - 1.0) < 0.02 and abs(v[0]) < 0.02          # the YOR MOVE_TO tolerance (swerve.POS_TOL_M)


def test_closed_loop_static_friction_starts():
    """a base that does not move below |command| 0.05 m/s: the command keeps ramping (its state is the command, not the measured velocity), the base
    starts and reaches the goal (the measured-velocity state of the first version stalled here in sim)."""
    p, v, vc, dmax = _servo_line(stick=0.05)
    assert dmax <= BOX.a * (1 + 1e-6)
    assert abs(p[0] - 1.0) < 0.02


def test_trap_profile():
    T, f = M.trap(-0.6, 0.5, 0.5)
    assert f(0.0) == (0.0, 0.0) and f(T)[0] == pytest.approx(-0.6) and abs(f(T)[1]) < 1e-12
    assert max(abs(f(t)[1]) for t in np.linspace(0, T, 200)) <= 0.5 + 1e-12
