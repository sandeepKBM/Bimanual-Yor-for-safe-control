"""USER 11-22: the driver ends route segments on the pose (YOR MOVE_TO tolerances), runs the reference clock at wall rate and caps a segment at T_seg + SEG_TIMEOUT_S (fake kinematic base and fake follower, no MuJoCo)."""
import math

import numpy as np

import world_model.v2.core.base_box as BX
from world_model.v2.robots.yor_base import drive as DR
from world_model.v2.robots.yor_base import swerve as SW
from world_model.v2.checks import base_stop as BS
from world_model.v2.backends import base_route as BR


class FakeSB:
    """kinematic stand-in: pose integrates the (rate-limited) body twist; `gate` is the align gate; `lag` scales the achieved twist (a sluggish base)."""

    def __init__(self, gate=1.0, lag=1.0):
        self.gate, self.lag = gate, lag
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


class FakeFollower:
    """route follower stand-in with the contract the driver uses (drive_line, turn_in_place, step, hold_twist, zero_twist, done, error, t, T, wall, timed_out): the core/base_box
    trapezoid reference of the command box plus a proportional pull on the reference pose (test-local gain), scaled by the base's align gate."""
    K = 2.0

    def __init__(self, sb, box):
        self.sb, self.box = sb, BX.from_dict(box)
        self.t = self.wall = self.T = 0.0
        self.timed_out, self.f, self.kind = False, None, None
        self.goal, self.p0, self.dir = sb.pose(), sb.pose(), np.array([1.0, 0.0])

    def drive_line(self, dist, rel_heading=0.0):
        p = self.sb.pose()
        self.kind, self.p0 = "line", p
        self.dir = np.array([math.cos(p[2] + rel_heading), math.sin(p[2] + rel_heading)])
        self.T, self.f = BX.trap(dist, *BX.segment_limits("line", self.box))
        self.goal = p.copy()
        self.goal[:2] = p[:2] + dist * self.dir
        return self.T

    def turn_in_place(self, dyaw):
        p = self.sb.pose()
        self.kind, self.p0 = "turn", p
        self.T, self.f = BX.trap(dyaw, *BX.segment_limits("turn", self.box))
        self.goal = p.copy()
        self.goal[2] = p[2] + dyaw
        return self.T

    def _twist(self, ref_p, ref_v):
        p = self.sb.pose()
        vw = ref_v[:2] + self.K * (ref_p[:2] - p[:2])
        c, s = math.cos(p[2]), math.sin(p[2])
        tw = np.array([c * vw[0] + s * vw[1], -s * vw[0] + c * vw[1], ref_v[2] + self.K * (ref_p[2] - p[2])])
        return tw * self.sb.align_gate(tw)

    def step(self, dt):
        s, v = self.f(self.t)
        if self.kind == "turn":
            tw = self._twist(self.p0 + np.array([0.0, 0.0, s]), np.array([0.0, 0.0, v]))
        else:
            tw = self._twist(np.append(self.p0[:2] + s * self.dir, self.p0[2]), np.append(v * self.dir, 0.0))
        self.t += dt                                        # the clock runs at wall rate whatever the gate
        self.wall += dt
        return tw

    def hold_twist(self, dt):
        return self._twist(self.goal, np.zeros(3))

    def zero_twist(self, dt):
        return np.zeros(3)

    def error(self):
        p = self.sb.pose()
        return float(np.linalg.norm(p[:2] - self.goal[:2])), float(SW._wrap(p[2] - self.goal[2]))

    def done(self):
        e, ey = self.error()
        if self.t >= self.T and e < SW.POS_TOL_M and abs(ey) < SW.THETA_TOL_RAD:
            return True
        if self.wall >= self.T + SW.SEG_TIMEOUT_S - 1e-9:
            self.timed_out = True
            return True
        return False

    def __copy__(self):
        c = FakeFollower.__new__(FakeFollower)
        c.__dict__.update(self.__dict__)
        return c


BOX = BX.box_of(0.25)


class FakeEp:
    def __init__(self, sb):
        self.sb, self.k, self.step_hooks, self.flags = sb, 0, [], []
        self.bmon = object()                     # the carry episode has base monitors; the driver flags timeouts only then (drive.py)
        self.driver = DR.BaseDriver(self, sb, FakeFollower)
        self.driver._record_acc = lambda ep: None            # instance-level (the MuJoCo velocity window needs a real model)

    def _step(self):
        for h in self.step_hooks:
            h(self)
        self.k += 1

    def base_flag(self, kind, t, **kw):
        self.flags.append((kind, kw))

    def mark_contents(self, *a):
        pass


def test_constants_are_yor_and_tagged():
    assert SW.POS_TOL_M == 0.02 and SW.THETA_TOL_RAD == 0.03 and SW.SEG_TIMEOUT_S == 2.0
    assert SW.SEG_TIMEOUT_S == BS.SEG_TIMEOUT_S == BR.SEG_TIMEOUT_S
    src = open(SW.__file__).read()
    assert "YOR/robot/base.py:228-229" in src and "ASSUMED USER 11-22" in src


def test_driver_t_max_bounds_duration_and_t_rel_is_nominal_and_monotone():
    sb = FakeSB(lag=0.9)
    ep = FakeEp(sb)
    route = [("line", 0.4), ("turn", math.radians(30)), ("line", -0.2)]
    T_max = ep.driver.start_route(route, BOX)
    T_nom = ep.driver.T_nom
    exp_nom = BX.route_duration(route, BOX, DR.GAP_S) + DR.PRE_STEER_MAX_S * sum(k in DR.PRE_STEER_KINDS for k, _ in route)   # + the pre-steer rest of each line
    assert (BOX.v, BOX.a, BOX.w, BOX.alpha) == (0.25, 0.25, 0.5, 0.5)
    assert exp_nom == sum(BX.trap(a, *BX.segment_limits(k, BOX))[0] for k, a in route) + 3 * DR.GAP_S + 2 * DR.PRE_STEER_MAX_S
    assert abs(T_nom - exp_nom) < 1e-9 and abs(T_max - (T_nom + 3 * SW.SEG_TIMEOUT_S)) < 1e-9
    seen = []
    el = ep.driver.drive_until_done(ep, lambda e, t: seen.append(t))
    assert ep.driver.T_run_s <= T_max + 1e-9 and el <= T_max + DR.END_SETTLE_S + 1e-9
    pre_unused = sum(DR.PRE_STEER_MAX_S - t for t in ep.driver.pre_times)    # T_nom counts each line's pre-steer rest at its max; FakeSB aligns at once
    assert ep.driver.T_run_s > T_nom - pre_unused                # the lagging base needed longer than the plan
    assert all(b >= a for a, b in zip(seen, seen[1:])) and seen and max(seen) <= T_nom + DR.END_SETTLE_S + 1e-9
    assert not ep.flags and not ep.driver.timeouts


def test_driver_branch_cadence_is_wall_clock():
    ep = FakeEp(FakeSB())
    ep.driver.start_route([("line", 0.3)], BOX)
    n = []
    ep.driver.drive_until_done(ep, lambda e, t: n.append(e.k))
    assert all(b - a == int(round(DR.BRANCH_PERIOD_S / DR.DT)) for a, b in zip(n, n[1:]))


def test_driver_timeout_flags_with_segment_index_and_aborts():
    ep = FakeEp(FakeSB(gate=lambda p: 0.0 if p[0] > 0.05 else 1.0))      # stalls in the second segment
    route = [("line", 0.1), ("line", 0.3), ("line", 0.2)]
    T_max = ep.driver.start_route(route, BOX)
    ep.driver.drive_until_done(ep)
    fl = [kw for k, kw in ep.flags if k == "route_unfinished"]
    assert len(fl) == 1 and fl[0]["why"] == "segment timeout" and fl[0]["seg"] == ep.driver.timeouts[0]["seg"]
    assert ep.driver.timeouts[0]["seg"] in (0, 1) and ep.driver.aborted_index == ep.driver.timeouts[0]["seg"]
    assert ep.driver.T_run_s <= T_max and not ep.driver.queue


def test_actual_index_in_segment_gap_and_nominal_t():
    ep = FakeEp(FakeSB())
    drv = ep.driver
    drv.start_route([("line", 0.2), ("line", 0.2)], BOX)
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
    segs = DR.route_to_segments(route)
    D_nom = BX.route_duration(segs, BOX, DR.GAP_S)
    T_max = ep.driver.start_route(segs, BOX)
    n_pre = sum(k in DR.PRE_STEER_KINDS for k, _ in segs)
    assert abs(D_nom + len(route) * SW.SEG_TIMEOUT_S + n_pre * DR.PRE_STEER_MAX_S - T_max) < 1e-9
    ep.driver.drive_until_done(ep)
    assert ep.driver.T_run_s <= T_max + 1e-9
    nominal = BS.segment_table(tuple(route), BOX, BR.GAP_S)
    assert T_max > nominal[-1]["t1"] + BR.GAP_S
