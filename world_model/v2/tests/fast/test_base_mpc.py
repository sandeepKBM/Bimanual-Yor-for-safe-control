"""controllers/base_mpc: exact prediction, box rows hold for random states / references, brake fallback inside the box, closed loop on an ideal
double integrator (no catch-up above the box after a lag).  No sim."""
import copy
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


def test_rate_limit_keeps_the_commanded_acceleration_in_the_box():
    """review 12-03 G2: a gate that drops the speed to 5 % in one step is spread over steps at the box deceleration."""
    rng = np.random.default_rng(3)
    for _ in range(200):
        v_old = rng.uniform(-1, 1, 3)
        v_new = v_old * rng.uniform(0.0, 1.0)
        v = M.rate_limit(v_new, v_old, BOX)
        d = (v - v_old) / M.DT
        assert math.hypot(d[0], d[1]) <= BOX.a * (1 + 1e-9) and abs(d[2]) <= BOX.alpha * (1 + 1e-9)


def test_clip_to_box():
    a = M.clip_to_box(np.array([3.0, 4.0, -9.0]), BOX)
    assert math.isclose(math.hypot(a[0], a[1]), BOX.a) and a[2] == -BOX.alpha
    b = np.array([0.1, 0.0, 0.1])
    assert np.array_equal(M.clip_to_box(b, BOX), b)


class _SB:
    """the SwerveBase attributes MPCFollower reads."""
    def __init__(self, v, have):
        self._v, self._have_cmd, self.yaw_nom = np.asarray(v, float), have, None
        self.lim = type("L", (), dict(gate_e1=0.0))()

    def pose(self):
        return np.zeros(3)


def test_follower_starts_from_zero_after_stop():
    """review 12-03 G3: SwerveBase.stop() clears _have_cmd but keeps _v; the follower does not start from that stale command."""
    assert np.array_equal(M.MPCFollower(_SB([0.4, 0.0, 0.2], False), BOX).vcmd, np.zeros(3))
    assert np.allclose(M.MPCFollower(_SB([0.4, 0.0, 0.2], True), BOX).vcmd, [0.4, 0.0, 0.2])


def test_line_reference_inside_the_polygon():
    """review 12-03: the line reference peaks at cos(pi/K) v and cos(pi/K) a (inside the 8-gon rows in any direction)."""
    f = M.MPCFollower(_SB([0, 0, 0], False), BOX)
    T = f.drive_line(2.0, 0.3)
    vs = [abs(f.f(t)[1]) for t in np.linspace(0, T, 400)]
    assert max(vs) <= M.INSCRIBED * BOX.v * (1 + 1e-9)


def test_copy_keeps_solver_state_per_copy():
    """a snapshot copy (CarryEpisode.snapshot / restore) does not share the plan state with the episode it was copied from."""
    f = M.MPCFollower(_SB([0, 0, 0], False), BOX)
    f.drive_line(0.5)
    f.step(M.DT)
    c = copy.copy(f)
    a0, v0 = f.mpc.a_prev.copy(), f.vcmd.copy()
    for _ in range(5):
        c.step(M.DT)
    assert np.array_equal(f.mpc.a_prev, a0) and np.array_equal(f.vcmd, v0)
    assert c.mpc is not f.mpc and c.sb is f.sb


def test_track_commands_inside_the_box():
    """whole-body tracking: a reference far outside the box still gives a commanded acceleration inside it."""
    sb = _SB([0, 0, 0], False)
    f = M.MPCFollower(sb, BOX)
    tk = f.horizon()
    rp = np.c_[5.0 * tk, 2.0 * tk, 3.0 * tk]
    rv = np.tile([5.0, 2.0, 3.0], (len(tk), 1))
    v_old = f.vcmd.copy()
    for _ in range(20):
        f.track(rp, rv)
        d = (f.vcmd - v_old) / M.DT
        assert math.hypot(d[0], d[1]) <= BOX.a * (1 + 1e-6) and abs(d[2]) <= BOX.alpha * (1 + 1e-6)
        assert math.hypot(f.vcmd[0], f.vcmd[1]) <= BOX.v * (1 + 1e-6) and abs(f.vcmd[2]) <= BOX.w * (1 + 1e-6)
        v_old = f.vcmd.copy()


def test_box_refuses_a_level_and_bad_values():
    import pytest
    from world_model.v2.core import base_box as BX
    with pytest.raises(ValueError):
        BX.from_dict("L1")
    for bad in (dict(v=0.0, a=1, w=1, alpha=1), dict(v=float("nan"), a=1, w=1, alpha=1)):
        with pytest.raises(ValueError):
            BX.from_dict(bad)
    assert BX.from_dict(BX.as_dict(BX.box_of(0.5))) == BX.box_of(0.5)
    assert (BX.box_of(0.25).v, BX.box_of(0.25).w, BX.box_of(1.0).w) == (0.25, 0.5, 1.57)        # old L1 / L3 numbers at x = 0.25 / 1.0


def test_segment_time_is_the_follower_reference_time():
    """one law: the driver's nominal timeline (core/base_box.segment_time) equals the follower's reference duration."""
    from world_model.v2.core import base_box as BX
    for kind, amt in (("line", 0.4), ("line", -2.0), ("turn", math.pi), ("turn", -0.2)):
        f = M.MPCFollower(_SB([0, 0, 0], False), BOX)
        T = f.drive_line(amt) if kind == "line" else f.turn_in_place(amt)
        assert math.isclose(T, BX.segment_time(kind, amt, BOX), rel_tol=1e-12)


def _at_end(err_m, yaw_rad=0.0):
    """a follower past its reference end (t >= T) whose pose error is (err_m along x, yaw_rad)."""
    f = M.MPCFollower(_SB([0, 0, 0], False), BOX)
    f.goal = np.array([err_m, 0.0, yaw_rad])
    f.t = f.T = 1.0
    return f


def test_settle_ends_inside_the_settle_tolerance_once_stopped():
    """inside the settle tolerance: ends as soon as the speed window is full and the base stands still (USER 12-04 "go with c")."""
    from world_model.v2.robots.yor_base import swerve as SW
    f = _at_end(0.5 * SW.SETTLE_POS_M)
    nw = int(round(SW.SETTLE_WIN_S / M.DT))
    assert [f.done() for _ in range(nw)] == [False] * nw and f.done() and not f.timed_out


class _MovingSB(_SB):
    """drives back and forth between x = -1 cm and +1 cm at `speed`: always inside the 2 cm YOR tolerance, never at rest inside the settle tolerance."""
    def __init__(self, speed):
        super().__init__([0, 0, 0], False)
        self.k, self.speed = 0, speed

    def pose(self):
        self.k += 1
        d = (self.speed * self.k * M.DT) % 0.04
        return np.array([d if d <= 0.01 else (0.02 - d if d <= 0.03 else d - 0.04), 0.0, 0.0])


def test_settle_waits_while_the_base_moves():
    """inside the settle tolerance but still moving faster than SETTLE_V_MPS: holds until SETTLE_MAX_S, then ends (not a timeout)."""
    from world_model.v2.robots.yor_base import swerve as SW
    f = M.MPCFollower(_MovingSB(2 * SW.SETTLE_V_MPS), BOX)
    f.goal = np.zeros(3)
    f.t = f.T = 1.0
    n = 0
    while not f.done():
        f.wall += M.DT
        n += 1
    assert not f.timed_out and abs(n * M.DT - SW.SETTLE_MAX_S) <= M.DT + 1e-9


def test_a_base_that_drifts_out_of_the_tolerance_times_out():
    """a slow drift that leaves the YOR tolerance during the settle wait is a timeout at the wall cap, not a settled end."""
    from world_model.v2.robots.yor_base import swerve as SW

    class Drift(_MovingSB):
        def pose(self):
            self.k += 1
            return np.array([self.speed * self.k * M.DT, 0.0, 0.0])
    f = M.MPCFollower(Drift(2 * SW.SETTLE_V_MPS), BOX)
    f.goal = np.zeros(3)
    f.t = f.T = 1.0
    while not f.done():
        f.wall += M.DT
    assert f.timed_out and f.wall == pytest.approx(f.T + SW.SEG_TIMEOUT_S, abs=2 * M.DT)


def test_segments_chain_from_the_planned_goal():
    """a line starts from the previous segment's goal (sb.xy_nom), not the measured pose: end errors do not add up (USER 12-04 "go with c")."""
    sb = _SB([0, 0, 0], False)
    f = M.MPCFollower(sb, BOX)
    f.drive_line(0.5)
    assert np.allclose(sb.xy_nom, [0.5, 0.0])
    g = M.MPCFollower(sb, BOX)                     # the measured pose is still (0, 0): the next line starts at the planned (0.5, 0)
    g.drive_line(0.25)
    assert np.allclose(g.p0[:2], [0.5, 0.0]) and np.allclose(g.goal[:2], [0.75, 0.0])
    h = M.MPCFollower(sb, BOX)
    h.turn_in_place(1.0)
    assert np.allclose(h.p0[:2], [0.75, 0.0]) and np.allclose(sb.xy_nom, [0.75, 0.0])


def test_settle_holds_inside_the_yor_tolerance_until_the_cap():
    """inside the YOR tolerance but outside the settle tolerance: hold for SETTLE_MAX_S, then end (not a timeout)."""
    from world_model.v2.robots.yor_base import swerve as SW
    f = _at_end(0.5 * (SW.SETTLE_POS_M + SW.POS_TOL_M))
    n = 0
    while not f.done():
        f.wall += M.DT
        n += 1
    assert not f.timed_out and abs(n * M.DT - SW.SETTLE_MAX_S) <= M.DT + 1e-9


def test_settle_yaw_outside_settle_tolerance_holds():
    from world_model.v2.robots.yor_base import swerve as SW
    f = _at_end(0.0, 0.5 * (SW.SETTLE_YAW_RAD + SW.THETA_TOL_RAD))
    assert not f.done()


def test_outside_the_yor_tolerance_runs_to_the_wall_cap():
    from world_model.v2.robots.yor_base import swerve as SW
    f = _at_end(2.0 * SW.POS_TOL_M)
    f.wall = f.T + SW.SEG_TIMEOUT_S
    assert f.done() and f.timed_out


def test_inside_the_yor_tolerance_at_the_wall_cap_is_not_a_timeout():
    """still settling when the wall cap comes: the segment ends inside the YOR tolerance, not a timeout."""
    from world_model.v2.robots.yor_base import swerve as SW
    f = _at_end(0.5 * (SW.SETTLE_POS_M + SW.POS_TOL_M))
    f._tol_since = f.T + SW.SEG_TIMEOUT_S          # entered the tolerance just now
    f.wall = f.T + SW.SEG_TIMEOUT_S
    assert f.done() and not f.timed_out
