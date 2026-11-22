"""USER 11-22: route segments end on the pose (YOR MOVE_TO tolerances) with an unscaled reference clock and a wall cap (fake kinematic base, no MuJoCo)."""
import math

import numpy as np

from world_model.v2.robots.yor_base import drive as DR
from world_model.v2.robots.yor_base import swerve as SW
from world_model.v2.stack.checks import base_stop as BS
from world_model.v2.stack.planners import base_route as BR


class FakeSB:
    """kinematic stand-in: pose integrates the (rate-limited) body twist; `gate` is the align gate; `lag` scales the achieved twist (a sluggish base)."""

    def __init__(self, gate=1.0, lag=1.0):
        self.lim, self.gate, self.lag = SW.Limits(), gate, lag
        self.p, self._v, self.yaw_nom = np.zeros(3), np.zeros(3), None

    def pose(self):
        return self.p.copy()

    def align_gate(self, tw):
        return self.gate(self.p) if callable(self.gate) else self.gate

    def apply(self, tw, dt):
        v = np.asarray(tw, float) * self.lag
        c, s = math.cos(self.p[2]), math.sin(self.p[2])
        self.p = self.p + dt * np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])

    def stop(self):
        pass

    def wheel_slip(self):
        return np.zeros(4)

    def pre_steer(self, theta, dt):
        pass


class FakeEp:
    def __init__(self, sb, driver_cls=DR.BaseDriver):
        self.sb, self.k, self.step_hooks, self.flags = sb, 0, [], []
        self.bmon = object()                     # the carry episode has base monitors; the driver flags timeouts only then (drive.py)
        self.driver = driver_cls(self, sb)
        self.driver._record_acc = lambda ep: None            # instance-level (the MuJoCo velocity window needs a real model)

    def _step(self):
        for h in self.step_hooks:
            h(self)
        self.k += 1

    def base_flag(self, kind, t, **kw):
        self.flags.append((kind, kw))

    def mark_contents(self, *a):
        pass


def _follow(sb, kind, a, max_steps=4000):
    pf = SW.PathFollower(sb)
    (pf.drive_line if kind == "line" else pf.turn_in_place)(a)
    n = 0
    while not pf.done() and n < max_steps:
        sb.apply(pf.step(DR.DT), DR.DT)
        n += 1
    return pf, n


def test_constants_are_yor_and_tagged():
    assert SW.POS_TOL_M == 0.02 and SW.THETA_TOL_RAD == 0.03 and SW.SEG_TIMEOUT_S == 2.0
    assert SW.SEG_TIMEOUT_S == BS.SEG_TIMEOUT_S == BR.SEG_TIMEOUT_S
    src = open(SW.__file__).read()
    assert "YOR/robot/base.py:228-229" in src and "ASSUMED USER 11-22" in src


def test_follower_ends_inside_tolerance_only():
    sb = FakeSB(lag=0.85)                                   # lags: the reference runs ahead, the clock has expired before the pose is reached
    pf, n = _follow(sb, "line", 0.5)
    assert pf.t >= pf.T and pf.within_tol() and not pf.timed_out
    e, ey = pf.error()
    assert e < SW.POS_TOL_M and abs(ey) < SW.THETA_TOL_RAD
    assert n * DR.DT > pf.T                                 # it ran past the nominal profile time (the hold), no early end


def test_follower_not_done_after_clock_while_outside_tolerance():
    sb = FakeSB()
    pf = SW.PathFollower(sb)
    pf.drive_line(0.5)
    pf.t = pf.T + 1.0                                       # the clock is over but the base has not moved
    assert not pf.within_tol() and not pf.done() and not pf.timed_out


def test_clock_is_not_scaled_by_the_gate():
    """USER 11-22 (second ruling): the reference clock runs at wall rate whatever the gate (gate scaling deadlocked the L2 stalls)."""
    for g in (0.0, 0.5, 1.0):
        pf = SW.PathFollower(FakeSB(gate=g))
        pf.drive_line(0.5)
        for _ in range(20):
            pf.step(DR.DT)
        assert abs(pf.t - 20 * DR.DT) < 1e-12 and abs(pf.wall - 20 * DR.DT) < 1e-12


def test_follower_times_out_at_the_wall_cap():
    sb = FakeSB(gate=0.0)                                   # never aligns: the base never moves
    pf = SW.PathFollower(sb)
    pf.drive_line(0.3)
    n = 0
    while not pf.done():
        pf.step(DR.DT)
        n += 1
    assert pf.timed_out and abs(n * DR.DT - (pf.T + SW.SEG_TIMEOUT_S)) < 2 * DR.DT


def test_hold_after_clock_uses_hold_twist():
    sb = FakeSB()
    pf = SW.PathFollower(sb)
    pf.drive_line(0.3)
    pf.t = pf.T
    sb._v = np.zeros(3)
    tw = pf.step(DR.DT)
    sb2 = FakeSB()
    pf2 = SW.PathFollower(sb2)
    pf2.drive_line(0.3)
    assert np.allclose(tw, pf2.hold_twist(DR.DT))


def test_driver_t_max_bounds_duration_and_t_rel_is_nominal_and_monotone():
    sb = FakeSB(lag=0.9)
    ep = FakeEp(sb)
    route = [("line", 0.4), ("turn", math.radians(30)), ("line", -0.2)]
    T_max = ep.driver.start_route(route)
    T_nom = ep.driver.T_nom
    exp_nom = sum(SW.trap_profile(a, 0.25, 0.25)[0] if k == "line" else SW.trap_profile(a, 0.5, 0.5)[0] for k, a in route) + 3 * DR.GAP_S
    assert abs(T_nom - exp_nom) < 1e-9 and abs(T_max - (T_nom + 3 * SW.SEG_TIMEOUT_S)) < 1e-9
    seen = []
    el = ep.driver.drive_until_done(ep, lambda e, t: seen.append(t))
    assert ep.driver.T_run_s <= T_max + 1e-9 and el <= T_max + DR.END_SETTLE_S + 1e-9
    assert ep.driver.T_run_s > T_nom                         # the lagging base needed longer than the plan
    assert all(b >= a for a, b in zip(seen, seen[1:])) and seen and max(seen) <= T_nom + DR.END_SETTLE_S + 1e-9
    assert not ep.flags and not ep.driver.timeouts


def test_driver_branch_cadence_is_wall_clock():
    ep = FakeEp(FakeSB())
    ep.driver.start_route([("line", 0.3)])
    n = []
    ep.driver.drive_until_done(ep, lambda e, t: n.append(e.k))
    assert all(b - a == int(round(DR.BRANCH_PERIOD_S / DR.DT)) for a, b in zip(n, n[1:]))


def test_driver_timeout_flags_with_segment_index_and_aborts():
    ep = FakeEp(FakeSB(gate=lambda p: 0.0 if p[0] > 0.05 else 1.0))      # stalls in the second segment
    route = [("line", 0.1), ("line", 0.3), ("line", 0.2)]
    T_max = ep.driver.start_route(route)
    ep.driver.drive_until_done(ep)
    fl = [kw for k, kw in ep.flags if k == "route_unfinished"]
    assert len(fl) == 1 and fl[0]["why"] == "segment timeout" and fl[0]["seg"] == ep.driver.timeouts[0]["seg"]
    assert ep.driver.timeouts[0]["seg"] in (0, 1) and ep.driver.aborted_index == ep.driver.timeouts[0]["seg"]
    assert ep.driver.T_run_s <= T_max and not ep.driver.queue


def test_actual_index_in_segment_gap_and_nominal_t():
    ep = FakeEp(FakeSB())
    drv = ep.driver
    drv.start_route([("line", 0.2), ("line", 0.2)])
    assert drv.actual_index() == 0 and drv.nominal_t() == 0.0
    while drv.pf is None or drv.seg_idx < 0:
        ep._step()
    assert drv.actual_index() == 0
    while drv.pf is not None:
        ep._step()
    assert drv.actual_index() == 1 and drv.nominal_t() >= drv.nom_t1[0]       # rest gap: the NEXT segment is the interrupted one
    while drv.seg_idx < 1:
        ep._step()
    assert drv.actual_index() == 1 and drv.nom_t0[1] <= drv.nominal_t() <= drv.nom_t1[1] + 1e-9


def test_route_duration_is_an_upper_bound_of_the_driver():
    sb = FakeSB(lag=0.9)
    ep = FakeEp(sb)
    route = [("line", 0.4), ("turn", 40.0), ("line", 0.2)]
    levels = {"L1": (0.25, 0.25, 0.5, 0.5)}
    D = BR.route_duration(route, "L1", levels)
    T_max = ep.driver.start_route(DR.route_to_segments(route))
    assert abs(D - T_max) < 1e-9
    ep.driver.drive_until_done(ep)
    assert ep.driver.T_run_s <= D + 1e-9
    nominal = BS.segment_table(tuple(route), levels["L1"], BR.GAP_S)
    assert D > nominal[-1]["t1"] + BR.GAP_S
