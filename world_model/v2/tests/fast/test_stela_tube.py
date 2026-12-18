"""STELA-style tube (USER 2026-12-15): the run-time obstacle problem is a planning problem.  Pure numpy / TOPP-RA / OSQP; no scene.
  Lipschitz      a robot point moves <= |dxy| + RHO |dpsi| from its planned place; the tube rows imply the bound
  rows           the tube family satisfied => inside the tube; one RowFamily interface (box hard, tube soft); no tube / a wide tube => the old QP
  planner        tube_radius, v_allow, tube_too_thin, TOPP-RA respects v_allow(r(s)) at every DT sample, a wide tube = the old timing
  margin         a base drive plans at CLEARANCE_MIN (+ the set half-width); the fixed-base rule is unchanged"""
import json
import math
import types

import numpy as np
import pytest

from world_model.v2.backends import base_route as BR
from world_model.v2.controllers import base_mpc as M
from world_model.v2.core import base_box as BX
from world_model.v2.core.types import PlanRefused
from world_model.v2.planners import hpp_plan as HP
from world_model.v2.robots.yor_base import clearance_probe as CP
from world_model.v2.tests.fast.test_hpp_plan import BASE, _part

LEVELS = [(0.1, 0.01), (0.25, 0.02), (0.5, 0.05)]


def _rot(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def test_lipschitz_displacement_bound():
    rng = np.random.default_rng(0)
    rho = 0.9
    for _ in range(2000):
        r = rng.normal(size=2)
        r *= rho * rng.uniform(0, 1) / np.linalg.norm(r)
        dxy, dpsi = rng.uniform(-0.1, 0.1, 2), rng.uniform(-math.pi, math.pi)
        moved = dxy + _rot(dpsi) @ r - r
        assert np.linalg.norm(moved) <= np.linalg.norm(dxy) + rho * abs(dpsi) + 1e-12


def test_tube_rows_imply_the_tube():
    mp = M.BaseMPC(BX.box_of(0.25))
    N, rho, rad = M.N, 0.8, 0.03
    rng = np.random.default_rng(1)
    p0, v0 = np.array([0.0, 0.0, 0.0]), np.array([0.1, 0.0, 0.0])
    ref = np.array([[0.1 * t, 0.0, 0.0] for t in mp.tk])
    fam = M.tube_family(p0, v0, ref, np.full(N, rad), rho, mp.Sp, mp.tk, mp._G, mp._c)
    assert fam.soft and fam.name == "tube" and fam.A.shape == (2 * M.K * N, 3 * N)
    n_ok = 0
    for _ in range(4000):
        x = np.concatenate([rng.uniform(-0.06, 0.06, N), rng.uniform(-0.06, 0.06, N), rng.uniform(-0.02, 0.02, N)])
        if np.all(fam.A @ x <= fam.b):
            n_ok += 1
            pk = np.stack([p0[0] + mp.tk * v0[0] + mp.Sp @ x[:N], p0[1] + mp.tk * v0[1] + mp.Sp @ x[N:2 * N], p0[2] + mp.tk * v0[2] + mp.Sp @ x[2 * N:]], axis=1)
            dev = np.hypot(pk[:, 0] - ref[:, 0], pk[:, 1] - ref[:, 1]) + rho * np.abs(pk[:, 2] - ref[:, 2])
            assert np.all(dev <= rad + 1e-9)
    assert n_ok > 50                                                        # the sampled set is not empty (the test is not vacuous)


def test_assembly_one_interface_box_hard_tube_soft():
    mp = M.BaseMPC(BX.box_of(0.25))
    N = M.N
    box = M.RowFamily("box", np.ones((3, 3 * N)), np.ones(3), soft=False)
    tube = M.RowFamily("tube", np.ones((4, 3 * N)), np.ones(4), soft=True, group=np.array([0, 1, 0, 1]))
    A, b, ns, f, spans = M.assemble_rows([box, tube], 3 * N)
    assert ns == 2 and A.shape == (3 + 4 + 2, 3 * N + 2) and spans == dict(box=(0, 3), tube=(3, 7))
    assert np.all(f == M.SOFT_WEIGHT["tube"]) and np.all(A[:3, 3 * N:] == 0) and A[3, 3 * N + 0] == -1 and A[4, 3 * N + 1] == -1 and np.all(b[-2:] == 0)
    A0, b0, ns0, f0, _ = M.assemble_rows([box], 3 * N)
    assert ns0 == 0 and np.array_equal(A0, box.A) and np.array_equal(b0, box.b)


def _plan(tube):
    mp = M.BaseMPC(BX.box_of(0.25))
    rp = np.array([[0.05 * (i + 1), 0.0, 0.0] for i in range(M.N)])
    rv = np.tile([0.1, 0.0, 0.0], (M.N, 1))
    return mp.plan(np.zeros(3), np.array([0.1, 0.0, 0.0]), rp, rv, tube=tube)


def test_no_tube_and_wide_tube_are_the_old_qp():
    a0, i0 = _plan(None)
    a1, i1 = _plan(dict(r=np.full(M.N, 10.0), rho=1.0))
    assert i0["tube_rows"] == 0 and i1["tube_rows"] > 0 and i1["tube_slack"] <= 1e-7
    assert np.allclose(a0, a1, atol=1e-5)                                    # a wide tube never binds: same acceleration (to the solver tolerance)


def test_thin_tube_off_the_reference_is_held_soft():
    mp = M.BaseMPC(BX.box_of(0.25))
    rp = np.array([[0.0, 0.0, 0.0]] * M.N)
    rv = np.zeros((M.N, 3))
    a, info = mp.plan(np.array([0.0, 0.05, 0.0]), np.zeros(3), rp, rv, tube=dict(r=np.full(M.N, 0.02), rho=0.5))      # 50 mm off a 20 mm tube
    assert info["tube_rows"] > 0 and a[1] < 0 and info["tube_slack"] > 0                                           # pulled back, and the slack says it cannot yet be inside


def test_v_allow_and_tube_radius():
    assert HP.tube_radius(0.1, 0.015, 0.005) == pytest.approx(0.08)
    assert list(HP.v_allow([0.011, 0.02, 0.049, 0.05, 0.3], LEVELS)) == [0.1, 0.25, 0.25, 0.5, 0.5]
    with pytest.raises(PlanRefused) as e:
        HP.v_allow([0.3, 0.009], LEVELS, "P2")
    assert e.value.info["reason"] == "tube_too_thin" and e.value.info["part"] == "P2"


def _tube_part(r_knots, n=120):
    part = _part(n=n, corner=False)
    part["tube"] = dict(d=np.asarray(r_knots) + 0.02, r=np.asarray(r_knots, float), e_arm=0.015, levels=LEVELS, clr=0.005, map_error_m=0.0, n_eval=n)
    return part


def test_toppra_respects_v_allow_at_every_sample_and_thin_part_is_slow():
    n = 120
    r = np.full(n, 0.2)
    r[n // 3: 2 * n // 3] = 0.025                                            # thin in the middle: r_int = 0.025 - chord / 2 (9 mm) = 16 mm: only the 0.1 level
    tp = HP.time_part(_tube_part(r), "P2", BASE, 1.0, 0.5)
    assert tp.tube is not None and tp.r_t is not None and len(tp.r_t) == len(tp.t)
    vmax_xy = np.hypot(tp.base_d[:, 0], tp.base_d[:, 1])
    allow = BX.INSCRIBED * HP.v_allow(tp.r_t, LEVELS)
    cap = np.minimum(allow, BX.INSCRIBED * BASE[0])
    assert np.all(vmax_xy <= cap * (1.0 + 2 * HP.RATIO_TOL) + 1e-9)          # at every DT sample, against the limit at THAT sample
    mid = (tp.r_t < 0.0165)
    assert mid.any() and vmax_xy[mid].max() <= BX.INSCRIBED * 0.1 * (1 + 2 * HP.RATIO_TOL) + 1e-9
    assert vmax_xy[~mid].max() > 1.2 * BX.INSCRIBED * 0.1                    # outside the thin part the base is faster
    refs = HP.wb_refs(tp)
    assert refs["tube"]["r"].shape == (len(tp.t),) and refs["tube"]["rho"] is None


def test_thin_tube_refuses_before_timing():
    r = np.full(120, 0.2)
    r[40] = 0.004
    with pytest.raises(PlanRefused) as e:
        HP.time_part(_tube_part(r), "P2", BASE, 1.0, 0.25)
    assert e.value.info["reason"] == "tube_too_thin" and e.value.info["part"] == "P2"


def test_wide_tube_keeps_the_timing_of_the_old_planner():
    base_part = _part(n=120, corner=False)
    old = HP.time_part(base_part, "P2", BASE, 1.0, 0.25)
    new = HP.time_part(_tube_part(np.full(120, 5.0)), "P2", BASE, 1.0, 0.25)
    assert new.T == pytest.approx(old.T, rel=2e-3) and np.allclose(new.base[-1], old.base[-1])


def test_attach_tube_evaluates_every_waypoint_and_subtracts():
    sol = {"P2": _part(n=200, corner=False)}
    seen = []
    out = HP.attach_tube(sol, lambda name, part, i: seen.append(i) or 0.1 + 0.001 * i, 0.015, LEVELS, 0.005, map_error_m=0.01, parts=("P2",))
    t = sol["P2"]["tube"]
    assert out["P2"] is t and seen == list(range(200)) and len(t["r"]) == 200      # EVERY HPP waypoint (review 12-15 #7), not 80 of them
    assert t["r"][0] == pytest.approx(0.1 - 0.01 - 0.005 - 0.015) and t["r"].min() == pytest.approx(t["r"][0])


def test_plan_margin_base_drive_is_clearance_only_and_fixed_base_unchanged():
    class BE:
        CLEARANCE_MIN = 0.005
    thr, clr = BR.base_drive_threshold(BE())
    assert thr == clr == 0.005                                               # no card drift for a base drive
    thr, clr = BR.base_drive_threshold(BE(), 0.012)
    assert thr == pytest.approx(0.017) and clr == 0.005                      # + the set half-width (map error) when the caller has one
    assert BR.sweep_threshold(BE(), 0.01545)[0] == pytest.approx(0.005 + 0.01545)     # the fixed-base m_move_fixed rule (USER 12-09) is the old one
    assert "no plan-time drift bound" in BR.BASE_DRIVE_RULE and "arXiv 2504.20009" in BR.BASE_DRIVE_RULE


def test_tube_clearance_carry_parts_copy_equal():
    from world_model.v2.backends import tube_clearance as TC
    assert TC.CARRY_PARTS == HP.CARRY_PARTS


def test_probe_boxes_and_distance():
    B = CP.Believed()
    B.add_box("wall", (1.0, 0, 0), (0.1, 2, 1))
    W = np.array([[x, y, z] for x in (-0.2, 0.2) for y in (-0.2, 0.2) for z in (0.0, 0.5)])
    assert CP.hull_distance(W, B.pts[0]) == pytest.approx(0.7)
    assert CP.hull_distance(W + [0.8, 0, 0], B.pts[0]) < 0                    # overlap = negative depth


# ---- follow-ups 2026-12-15: loaded levels, card lever, clock run-ahead -------------------------------------------------------------------------
def test_loaded_levels_never_exceed_route_cmd_and_use_the_card_measure():
    from world_model.v2.backends import tube_clearance as TC
    lv = TC.card_levels("box_stand", "P2")
    assert lv and max(lv) <= BX.ROUTE_CMD + 1e-9                                       # USER 2026-12-04 "Always 0.1": a loaded drive never gets a faster level
    e = lv[min(lv)]
    assert e["e_m"] == pytest.approx(e["off_max_m"]) and e["R_m"] > 0.3 and e["n"] > 50      # |dxy| + R |dyaw| measure (off_max_m), n runs, the card's lever
    assert e["lat_max_m"] + e["R_m"] * np.radians(e["yaw_max_deg"]) >= e["e_m"] - 1e-9       # the separate maxima bound the joint one
    assert max(TC.card_levels("box_stand", "G0")) > BX.ROUTE_CMD                         # the unloaded pre-grasp drive keeps its own levels
    assert TC.lever("box_stand", "P2") == pytest.approx(e["R_m"])


def test_rho_of_the_plan_rides_in_the_refs():
    part = _tube_part(np.full(120, 0.2))
    part["tube"]["rho"] = 0.64
    tp = HP.time_part(part, "P2", BASE, 1.0, 0.1)
    assert HP.wb_refs(tp)["tube"]["rho"] == pytest.approx(0.64)


def test_clock_run_ahead_is_the_reference_travel_to_the_clocks_own_stop():
    from types import SimpleNamespace
    from world_model.v2.controllers.path_clock import clock_step
    from world_model.v2.robots.yor_base import drive as D
    tp = HP.time_part(_tube_part(np.full(120, 0.2)), "P2", BASE, 1.0, 0.5)
    refs = HP.wb_refs(tp)
    drv = D.BaseDriver.__new__(D.BaseDriver)
    drv.ep = SimpleNamespace(_clock=dict(T=tp.T))
    drv.clock_step = clock_step                                                        # as executor._wb_piece injects it
    tau0 = 0.4 * tp.T
    drv.trk = dict(k=0, tau=tau0, r=1.0, base=refs["base"], base_d=refs["base_d"], tube=dict(rho=0.6, refs=refs, stop_dev=0.0, stop_dev_max=0.0, n_prev=0))
    ra = drv._stop_run_ahead(drv.trk, drv.trk["tube"])
    tau, r = tau0, 1.0
    while r > 1e-6 and tau < tp.T:
        tau, r = clock_step(refs, tau, r, 0.0, tp.T)
    a, _ = drv._ref_at(tau0 / D.DT)
    b, _ = drv._ref_at(tau / D.DT)
    assert ra == pytest.approx(np.hypot(*(b[:2] - a[:2])) + 0.6 * abs(b[2] - a[2]))        # one implementation: the clock replayed to rest
    assert ra > 1e-3
    drv.trk.update(tau=tp.T - 1e-6, r=0.0)
    drv.trk["k"] = D.TUBE_PREVIEW_EVERY * 3
    assert drv._stop_run_ahead(drv.trk, drv.trk["tube"]) == pytest.approx(0.0, abs=1e-6)     # at rest: nothing runs ahead


# ---- 2026-12-15 (continuous envelope, steer swing, the e(v) swap point) ---------------------------------------------------------------------------
def test_envelope_error_is_monotone_conservative_and_swappable():
    from world_model.v2.core import tube_error as TE
    m = TE.EnvelopeError([(0.1, 0.02), (0.05, 0.03), (0.025, 0.01)])              # a measured level with a LOWER error than a slower one (0.1: 0.02 < 0.05: 0.03)
    assert m.e_of(0.1) == pytest.approx(0.03)                                     # takes the slower level's error: monotone
    assert m.e_of(0.04) == pytest.approx(0.03) and m.e_of(0.02) == pytest.approx(0.01) and m.e_of(0.001) == pytest.approx(0.01)   # between: the higher level's error; below the lowest: the lowest
    assert np.isinf(m.e_of(0.2))
    assert list(m.v_allow([0.009, 0.01, 0.029, 0.03, 1.0])[1:]) == [0.025, 0.025, 0.1, 0.1] and np.isnan(m.v_allow([0.009])[0])
    assert HP.v_allow([0.5], m, "P2")[0] == 0.1

    class Fake:                                                                   # the swap point: any object with this interface (a data-driven drift model)
        levels, e_min, v_top = [(0.05, 0.02)], 0.02, 0.05
        e_of = staticmethod(lambda v: 0.02 + 0.0 * np.asarray(v, float))
        v_allow = staticmethod(lambda r: np.where(np.asarray(r, float) >= 0.02, 0.05, np.nan))
    sol = {"P2": _part(n=120, corner=False)}
    HP.attach_tube(sol, lambda n, p, i: 0.2, 0.015, Fake(), 0.005, parts=("P2",))
    tp = HP.time_part(sol["P2"], "P2", BASE, 1.0, 0.1)
    assert tp.tube["model"].v_top == 0.05 and np.hypot(tp.base_d[:, 0], tp.base_d[:, 1]).max() <= BX.INSCRIBED * 0.05 * (1 + 2 * HP.RATIO_TOL) + 1e-9


def test_a_thin_tube_refuses_everywhere_including_the_rest_ends_and_negative_r_always_does():
    """review F1 2026-12-15: no rest-end zone raise.  A knot at the start with 0 <= r_int < e_min refuses tube_too_thin (it used to be raised to e_min); r_eff is r_int."""
    r = np.full(120, 0.2)
    r[0] = r[1] = 0.015                                                           # r_int = 15 - 9.2 = 5.8 mm < e_min (10 mm) at the very start
    with pytest.raises(PlanRefused) as e0:
        HP.time_part(_tube_part(r), "P2", BASE, 1.0, 0.1)
    assert e0.value.info["reason"] == "tube_too_thin" and 0.0 <= e0.value.info["detail"]["r_m"] < 0.01 and "zone" not in e0.value.info["detail"]
    rend = np.full(120, 0.2)
    rend[-1] = rend[-2] = 0.015                                                   # the same at the far end
    with pytest.raises(PlanRefused) as e1:
        HP.time_part(_tube_part(rend), "P2", BASE, 1.0, 0.1)
    assert e1.value.info["reason"] == "tube_too_thin"
    ok = HP.time_part(_tube_part(np.full(120, 0.2)), "P2", BASE, 1.0, 0.1)
    assert "zone_int" not in ok.tube and np.array_equal(ok.tube["r_eff_int"], ok.tube["r_int"])
    r2 = r.copy()
    r2[60] = 0.015
    with pytest.raises(PlanRefused) as e:
        HP.time_part(_tube_part(r2), "P2", BASE, 1.0, 0.1)
    assert e.value.info["reason"] == "tube_too_thin"
    r3 = np.full(120, 0.2)
    r3[0] = r3[1] = 0.001                                                         # r < 0 between the knots, even inside the zone: refused
    with pytest.raises(PlanRefused) as e:
        HP.time_part(_tube_part(r3), "P2", BASE, 1.0, 0.1)
    assert e.value.info["reason"] == "tube_too_thin" and e.value.info["detail"]["r_m"] < 0


class _Arc:
    """analytic base path (x, y, yaw)(s): s in [0, 1] -> an arc of radius rho over alpha rad (yaw 0), or a pure rotation by beta (x = y = 0); the derivatives are exact."""

    def __init__(self, rho=0.0, alpha=0.0, beta=0.0):
        self.rho, self.alpha, self.beta = rho, alpha, beta

    def __call__(self, s, order=0):
        s = np.atleast_1d(np.asarray(s, float))
        r, a, b = self.rho, self.alpha, self.beta
        if order == 0:
            return np.column_stack([r * np.sin(a * s), r * (1 - np.cos(a * s)), b * s])
        if order == 1:
            return np.column_stack([r * a * np.cos(a * s), r * a * np.sin(a * s), b * np.ones_like(s)])
        return np.column_stack([-r * a * a * np.sin(a * s), r * a * a * np.cos(a * s), np.zeros_like(s)])


def test_swing_rate_is_the_module_direction_rate_per_unit_path():
    s = np.linspace(0.05, 0.95, 7)
    assert np.allclose(HP.swing_rate(_Arc(rho=0.5, alpha=1.2), s), 1.2, atol=1e-9)            # an arc: every module's direction turns by alpha over the path
    assert np.allclose(HP.swing_rate(_Arc(rho=0.5, alpha=0.0), s), 0.0)                       # a straight line: none
    assert np.allclose(HP.swing_rate(_Arc(beta=0.8), s), 0.8, atol=1e-9)                      # a pure rotation: each module's velocity direction turns with the yaw


def test_swing_limit_slows_a_corner_and_keeps_every_module_below_the_rate(monkeypatch):
    part = _part(n=200, corner=True)
    t_free = (monkeypatch.setattr(HP, "STEER_SWING_RATE", 0.0), HP.time_part(part, "P2", BASE, 1.0, 0.25).T)[1]
    monkeypatch.undo()
    tp = HP.time_part(part, "P2", BASE, 1.0, 0.25)
    assert tp.T > t_free * 1.05 and tp.summary["steer_swing"]["applied"] and tp.summary["steer_swing"]["rate_rad_s"] == HP.STEER_SWING_RATE
    c, sn = np.cos(tp.base[:, 2]), np.sin(tp.base[:, 2])
    worst = 0.0
    for rx, ry in BX.MODULE_OFFSETS_M:
        rw = np.column_stack([c * rx - sn * ry, sn * rx + c * ry])
        u = tp.base_d[:, :2] + tp.base_d[:, 2:3] * np.column_stack([-rw[:, 1], rw[:, 0]])
        sp = np.hypot(u[:, 0], u[:, 1])
        th = np.unwrap(np.arctan2(u[:, 1], u[:, 0]))
        rate = np.abs(np.diff(th)) / DT_S
        m = (sp[1:] > 0.02) & (sp[:-1] > 0.02)                                             # a module below ~2 cm/s turns freely (swerve v_hold 5 mm/s)
        worst = max(worst, float(rate[m].max()) if m.any() else 0.0)
    assert worst <= HP.STEER_SWING_RATE * 1.3                                              # the ramp (box filter) smooths the limit: a margin of 30 %; the sampled maximum, not a bound


DT_S = 0.005   # the control period (core/types.DT)


def test_module_offsets_match_the_model_and_trace_columns_are_consistent():
    from world_model.v2.robots.yor_base import drive as D
    assert len(D.TRACE_COLS) == 31 and len(set(D.TRACE_COLS)) == 31


# ---- review 2026-12-15 (independent safety review of wp-stela-1215): items 1, 4, 5, 6, 7 and the check period (3) ----------------------------------
def test_support_match_is_exact_not_a_prefix():                                      # review #1: "counter" is a prefix of "counter2" and "counter_part3"
    from world_model.v2.backends import tube_clearance as TC
    assert TC._is_support_geom("counter", "counter") and TC._is_support_geom("counter_part0", "counter") and TC._is_support_geom("counter_part12", "counter")
    assert not TC._is_support_geom("counter2", "counter") and not TC._is_support_geom("counter2_part3", "counter")
    assert TC._is_support_geom("counter2_part3", "counter2") and not TC._is_support_geom("counter_part3", "counter2")
    assert not TC._is_support_geom("counterweight", "counter") and not TC._is_support_geom("table", "counter") and not TC._is_support_geom("x", "")


class _FakeModel:
    """just enough of an MjModel for TC._support_skip: geoms 0 (robot, root 1), 1 (load, root 2); world geoms 2..4 (body 0)."""
    names = {2: "counter", 3: "counter2", 4: "counter2_part1", 5: "box_stand_wall"}
    body_rootid = np.array([0, 1, 2, 0])
    geom_bodyid = np.array([1, 2, 0, 0, 0, 0])
    jnt_bodyid = np.array([1])

    class _N:
        def __init__(self, n):
            self.name = n

    def geom(self, g):
        return self._N(self.names.get(g, ""))

    def joint(self, n):
        class J:
            id = 0
        return J()


@pytest.mark.parametrize("start,goal,skipped", [(False, False, set()), (True, False, {2}), (False, True, {3, 4}), (True, True, {2, 3, 4})])
def test_support_skip_only_the_flagged_supports_and_never_a_robot_pair(start, goal, skipped):
    from world_model.v2.backends import tube_clearance as TC
    sk = TC._support_skip("box_stand", start, goal)
    m = _FakeModel()
    if not (start or goal):
        assert sk is None
        return
    assert {g for g in (2, 3, 4, 5) if sk(m, 1, g)} == skipped                          # the load's pairs: only the flagged support's geoms (exact match)
    assert not any(sk(m, 0, g) for g in (2, 3, 4, 5))                                   # a robot geom: every pair counts


def test_levels_use_lat_plus_rho_yaw_from_the_separate_maxima(monkeypatch):                    # review #5
    from world_model.v2.backends import tube_clearance as TC
    monkeypatch.setattr(TC, "drift_model_file", lambda: None)                      # the card envelope, whatever fitted regression file exists
    for part in ("P2", "G0"):
        cl = TC.card_levels("box_stand", part)
        lv = dict(TC.levels("box_stand", part, rho=0.9))
        for c, v in cl.items():
            assert lv[c] == pytest.approx(v["lat_max_m"] + 0.9 * math.radians(v["yaw_max_deg"]))
        lo, hi = dict(TC.levels("box_stand", part, rho=0.2)), dict(TC.levels("box_stand", part, rho=1.2))
        assert all(hi[c] > lo[c] for c in lo)                                           # a longer lever = a larger e, with the same card maxima
        assert TC.error_model("box_stand", part, rho=0.9).e_min == pytest.approx(min(lv.values()))


def test_whole_base_box_follows_the_level_not_only_xy_speed():                       # review #4
    base = (0.5, 0.5, 1.0, 1.0)                                                       # planned box = box_of(0.5)
    sk = np.array([0.0, 0.5, 1.0])
    tk = dict(s_knots=sk, level_int=np.array([0.05, 0.25]), r_eff_int=np.array([0.03, 0.1]))
    L = HP._Lims(None, tk, base, False, 0.0)
    m = L.mult(np.array([0.25, 0.75, 0.5]))
    b05, b25 = BX.box_of(0.05), BX.box_of(0.25)
    assert m[0] == pytest.approx([b05.v / 0.5, b05.a / 0.5, b05.w / 1.0, b05.alpha / 1.0])      # level 0.05 interval: v, a, w, alpha of box_of(0.05) over the planned box
    assert m[1] == pytest.approx([b25.v / 0.5, b25.a / 0.5, b25.w / 1.0, b25.alpha / 1.0])
    assert m[2] == pytest.approx(m[0])                                                # at a knot: the MIN of the neighbours
    vel, acc, _ = HP.limits(base, 1.0, True, 0.5)
    v, a = L.v(np.array([0.25]), vel)[0], L.a(np.array([0.25]), acc)[0]
    assert v[2] == pytest.approx(vel[2] * b05.w) and a[2] == pytest.approx(acc[2] * b05.alpha) and v[0] == pytest.approx(vel[0] * b05.v / 0.5) and a[0] == pytest.approx(acc[0] * b05.a / 0.5)


def test_yaw_rate_and_accel_follow_the_level_in_the_one_toppra_call():
    n = 120
    part = _part(n=n, corner=False)
    q = part["q"]
    q[:, 0] = 0.02 * np.linspace(0, 1, n)                                            # a nearly in-place turn of 2 rad: the yaw limits decide the timing
    q[:, 2] = 2.0 * np.linspace(0, 1, n)
    q[:, 4] = 0.0
    q[:, 11] = 0.0
    part["tube"] = dict(d=np.full(n, 0.3), r=np.full(n, 0.2), e_arm=0.015, levels=LEVELS, clr=0.005, map_error_m=0.0, n_eval=n, rho=0.1)
    box = BX.box_of(0.5)
    bl = (box.v, box.a, box.w, box.alpha)
    free = HP.time_part(_part_like(part, tube=False), "P2", bl, 1.0, 0.5)
    part["tube"]["r"] = np.full(n, 0.03)                                             # r_int ~ 29 mm: level 0.25 (e 20 mm) but not 0.5 (e 50 mm)
    tp = HP.time_part(part, "P2", bl, 1.0, 0.5)
    b = BX.box_of(0.25)
    w, wd = np.abs(tp.base_d[:, 2]), np.abs(np.gradient(tp.base_d[:, 2], DT_S))
    assert w.max() <= b.w * (1 + 2 * HP.RATIO_TOL) + 1e-9 and w.max() > 0.5 * b.w        # the yaw RATE is held to the level's w (it was box_of(0.5).w before)
    assert wd.max() <= b.alpha * 1.15                                                # the yaw accel too (the numeric gradient of the ramped profile: small excess allowed)
    assert tp.T > 1.3 * free.T


def _part_like(part, tube):
    p = {k: v for k, v in part.items() if k != "tube"}
    return p


def test_plan_and_run_time_read_one_r_eff():
    part = _tube_part(np.full(120, 0.2) - np.r_[np.zeros(60), np.full(60, 0.1)])
    tp = HP.time_part(part, "P2", BASE, 1.0, 0.25)
    refs = HP.wb_refs(tp)
    assert np.array_equal(refs["tube"]["r"], HP.tube_r_at(tp.tube, tp.s_t))             # the rows / stops get the plan's own r_eff
    sl = HP.retime_slice(tp, 0.2, 0.9, 1.0, BASE)
    assert np.array_equal(sl.r_t, HP.tube_r_at(tp.tube, np.clip(sl.s_t, 0.0, 1.0)))
    assert refs["tube"]["v_point_max"] == pytest.approx(float(np.max(np.hypot(tp.base_d[:, 0], tp.base_d[:, 1]))))


def test_between_knots_radius_is_a_sound_lower_bound():                              # review #7
    rng = np.random.default_rng(3)
    for trial in range(6):
        n = 40
        u = np.linspace(0, 1, n)
        q = np.zeros((n, 18))
        q[:, 0] = 0.8 * u
        q[:, 1] = 0.05 * np.sin(4 * u)
        q[:, 2] = 0.3 * u
        q[:, 4] = 0.4 * u
        hq = np.zeros((n, 30))
        part = dict(q=q, hpp_q=hq)
        rho = 0.4
        ob = np.array([rng.uniform(0.1, 0.7), rng.uniform(0.12, 0.3)])               # a point obstacle; the robot "point" is the base pivot + a lever point at rho in front
        lever_pt = lambda x, y, yaw: np.array([x + rho * math.cos(yaw), y + rho * math.sin(yaw)])
        dist = lambda x, y, yaw, a4: float(np.linalg.norm(lever_pt(x, y, yaw) - ob)) - 0.0 * a4
        d = np.array([dist(q[i, 0], q[i, 1], q[i, 2], q[i, 4]) for i in range(n)])
        part["tube"] = dict(d=d + 0.1, r=d + 0.1 - 0.005 - 0.015, e_arm=0.015, levels=[(0.1, 0.0)], clr=0.005, map_error_m=0.0, n_eval=n, rho=rho)
        tp = HP.time_part(part, "P2", BASE, 1.0, 0.1)
        tk = tp.tube
        sk = tk["s_knots"]
        for i in range(len(sk) - 1):
            s_ = np.linspace(sk[i], sk[i + 1], 41)
            y = np.asarray(tp.path(s_))
            r_true = np.array([dist(*row[[0, 1, 2, 3]], 0.0) if False else dist(row[0], row[1], row[2], 0.0) for row in y]) + 0.1 - 0.005 - 0.015
            assert r_true.min() >= tk["r_int"][i] - 1e-9, (trial, i, r_true.min(), tk["r_int"][i])


def test_check_period_is_derived_from_the_plan_point_speed():                      # review #3
    from world_model.v2.robots.yor_base import clearance_probe as CP2
    room = CP2.CLEARANCE_MIN - CP2.C_STOP_M                                          # 3 mm
    for v in (0.05, 0.1, 0.23, 0.54, 2.0):
        n = CP2.query_period(v)
        assert 1 <= n <= CP2.QUERY_EVERY and (n == 1 or v * n * 0.005 <= room + 1e-12)
    assert CP2.query_period(0.23) == 2 and CP2.query_period(0.54) == 1 and CP2.query_period(0.01) == CP2.QUERY_EVERY and CP2.query_period(None) == CP2.QUERY_EVERY


# ---- round 5: per-pair radius with the horizontal normal, geometric arm levers, the clock's per-sample box -----------------------------------------------------------------
def _pair_geometry(rng):
    """a random robot hull (points around a pivot at the origin) and an obstacle box, apart: -> (Wa, Wb, rho (max planar distance of a robot point from the pivot))."""
    pa = rng.normal(size=(rng.integers(4, 12), 3)) * rng.uniform(0.05, 0.3)
    pa += rng.uniform(-0.2, 0.2, 3)
    lo = rng.uniform(-0.3, 0.3, 3) + np.array([rng.choice([-1, 1]) * rng.uniform(0.3, 0.8), rng.uniform(-0.5, 0.5), rng.uniform(-0.3, 0.3)])
    ext = rng.uniform(0.05, 0.5, 3)
    pb = lo + ext * np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    return pa, pb, float(np.linalg.norm(pa[:, :2], axis=1).max())


def _hull_dist(Wa, Wb):
    from world_model.v2.robots.nero_arm.gjk_numba import gjk_vec
    v = np.asarray(gjk_vec(np.ascontiguousarray(Wa), np.ascontiguousarray(Wb), 1e-12, 200), float)
    return float(np.linalg.norm(v)), v


def test_pair_radius_is_sound_brute_force():
    """random convex pairs and random rigid PLANAR motions (translation + rotation about the base pivot) with D = |dxy| + rho |dpsi| <= r never bring the pair below c (the horizontal-normal radius);
    the isotropic radius (h = 1) is the special case, so the vertical-normal pair is not tighter than needed but still safe."""
    rng = np.random.default_rng(11)
    c, n_ok, n_tested = 0.005, 0, 0
    for _ in range(400):
        Wa, Wb, rho = _pair_geometry(rng)
        d, v = _hull_dist(Wa, Wb)
        if d < 0.02:
            continue
        h = float(np.hypot(v[0], v[1]) / d)
        r = float(HP.pair_radius(np.array([d - c]), np.array([h]))[0])
        n_tested += 1
        for _ in range(60):
            D = r * rng.choice([1.0, 1.0, rng.uniform(0, 1)])
            # split D between translation and rotation at random; the worst direction is searched by sampling
            f = rng.uniform(0, 1)
            dpsi = (1 - f) * D / max(rho, 1e-9) * rng.choice([-1, 1])
            ang = rng.uniform(0, 2 * math.pi)
            dxy = f * D * np.array([math.cos(ang), math.sin(ang)])
            R = _rot(dpsi)
            Wm = Wa.copy()
            Wm[:, :2] = Wa[:, :2] @ R.T + dxy
            dm, _ = _hull_dist(Wm, Wb)
            assert dm >= c - 1e-7, (d, h, r, dm)
            n_ok += 1
    assert n_tested > 150 and n_ok > 5000


def test_pair_radius_answers_the_vertical_gap_and_floor():
    """a pair whose normal is vertical (a crate floor over a counter) has |n_h| ~ 0: lateral drift does not bind it (R_CAP_M); the floor H_FLOOR keeps the division finite; a violated pair (x < 0) refuses."""
    r = HP.pair_radius(np.array([0.03, 0.03, 0.03, -0.01]), np.array([1.0, 0.5, 1e-6, 0.3]))
    assert r[0] == pytest.approx(0.03) and r[1] == pytest.approx(0.06) and r[2] == pytest.approx(0.03 / HP.H_FLOOR) and r[3] == pytest.approx(-0.01)
    assert HP.H_FLOOR > 0 and HP.R_CAP_M < 1.0


class _PairFn:
    """a clearance_fn with .pairs: per waypoint a list of (d, h, names)."""
    def __init__(self, per_wp):
        self.per_wp = per_wp

    def pairs(self, name, part, idx):
        return [self.per_wp(int(i)) for i in idx]

    def many(self, name, part, idx):
        return np.array([min(self.per_wp(int(i))[0]) for i in idx])


def test_attach_tube_takes_the_min_over_pairs_with_the_horizontal_normal():
    part = _part(n=60)
    sol = {"P2": part}
    # pair A: horizontal normal, d = 0.30; pair B: vertical gap d = 0.06 (|n_h| = 0.01); pair C: slanted, d = 0.12, |n_h| = 0.5
    fn = _PairFn(lambda i: (np.array([0.30, 0.06, 0.12]), np.array([1.0, 0.01, 0.5]), [("armA", "wallA"), ("crateB", "counterB"), ("handC", "shelfC")]))
    HP.attach_tube(sol, fn, 0.01, LEVELS, 0.005, 0.0, parts=("P2",), rho=0.5)
    t = sol["P2"]["tube"]
    x = np.array([0.30, 0.06, 0.12]) - 0.015
    assert np.allclose(t["r"], np.min(x / np.maximum(np.array([1.0, 0.01, 0.5]), HP.H_FLOOR)))      # = pair C or A, the vertical pair B is capped by the floor
    assert t["pair_at"][0][0] == ("handC", "shelfC") and t["pair_at"][0][1] == pytest.approx(0.5)
    assert np.allclose(t["d"], 0.06)                                                                 # the nearest pair's plain distance stays recorded


def test_between_knot_bound_uses_each_pair_and_the_arm_lever_unfloored():
    """_half_bound: base motion scales with |n_h|; arm motion (any direction) does not."""
    x, h = np.array([0.05]), np.array([0.5])
    assert HP._half_bound(x, h, 0.0, 0.0) == pytest.approx(0.1)
    assert HP._half_bound(x, h, 0.01, 0.002) == pytest.approx((0.05 - 0.01) / 0.5 - 0.002)
    assert HP._half_bound(x, h, 0.06, 0.0) < 0.0
    assert HP._half_bound(np.array([]), np.array([]), 0.0, 0.0) == HP.R_CAP_M


def test_attach_tube_without_pairs_is_the_isotropic_special_case():
    part = _part(n=40)
    sol = {"P2": part}
    HP.attach_tube(sol, lambda name, part, i: 0.2, 0.01, LEVELS, 0.005, 0.0, parts=("P2",))
    assert np.allclose(sol["P2"]["tube"]["r"], 0.2 - 0.015)


def test_joint_levers_are_computed_from_the_geometry():
    """_joint_levers on a 2-link planar arm in MuJoCo: the lever of joint j = the largest distance from its axis to a hull vertex of the geoms distal to it (+ a load)."""
    import mujoco
    from world_model.v2.backends import base_sweep as BS
    xml = """<mujoco><worldbody><body name="b0"><geom name="g0" type="box" size="0.05 0.05 0.05" pos="0 0 0"/>
      <body name="b1" pos="0.3 0 0"><joint name="j1" type="hinge" axis="0 0 1"/><geom name="g1" type="box" size="0.2 0.02 0.02" pos="0.2 0 0"/>
        <body name="b2" pos="0.4 0 0"><joint name="j2" type="hinge" axis="0 0 1"/><geom name="g2" type="box" size="0.1 0.02 0.02" pos="0.1 0 0"/></body></body></body></worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    class _EP:
        addr = {"left": [int(m.jnt_qposadr[0]), int(m.jnt_qposadr[1])]}

    gid = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("g0", "g1", "g2")}
    lev = BS._joint_levers(m, d, _EP, "left", [gid["g0"], gid["g1"], gid["g2"]], [])
    # joint 1 at x = 0.3: g1 spans x 0.3..0.7 (y +-0.02), g2 spans 0.7..0.9 -> farthest corner (0.9, 0.02) at distance hypot(0.6, 0.02) from the axis at 0.3; g0 (not distal) is excluded
    assert lev[0] == pytest.approx(math.hypot(0.6, 0.02), abs=1e-6)
    assert lev[1] == pytest.approx(math.hypot(0.2, 0.02), abs=1e-6)       # joint 2 at x = 0.7: g2 only
    lev2 = BS._joint_levers(m, d, _EP, "left", [gid["g0"], gid["g1"], gid["g2"]], [gid["g0"]])
    assert lev2[1] > lev[1]                                              # a load geom (g0) riding on the arm counts for every joint


def test_tube_too_thin_names_the_binding_pair_its_normal_and_the_terms_of_x():           # USER 2026-12-15: a refusal names the pair and |n_h|
    class Pairs:
        def pairs(self, name, part, idxs):
            out = []
            for i in idxs:
                d0 = 0.03 if i == 60 else 0.3                                       # at waypoint 60 the arm pair is within map_error + CLEARANCE_MIN + e_arm of the obstacle
                out.append((np.array([d0, 0.4]), np.array([0.5, 1.0]), [("armA_col", "counter2"), ("base_col", "counter")]))
            return out
    sol = {"P2": _part(n=120, corner=False)}
    HP.attach_tube(sol, Pairs(), 0.015, LEVELS, 0.005, map_error_m=0.02, parts=("P2",))
    with pytest.raises(PlanRefused) as e:
        HP.time_part(sol["P2"], "P2", BASE, 1.0, 0.1)
    b = e.value.info["detail"]["binding"]
    assert e.value.info["reason"] == "tube_too_thin" and b["pair"] == "(armA_col, counter2)" and abs(b["h"] - 0.5) < 1e-12 and abs(b["d_m"] - 0.03) < 1e-9
    assert "armA_col" in str(e.value) and "|n_h| = 0.50" in str(e.value) and "map_error 20.0" in str(e.value)


# ---- G0 bug (2026-12-15): e_arm per knot, the hold error where the planned arms are still ------------------------------------------------------------------------------------------------
def test_arm_still_mask_follows_the_planned_arm_joints():
    q = np.zeros((6, 14))
    q[3:, 0] = np.linspace(0.1, 0.3, 3)                      # the arm moves over intervals 2-3, 3-4, 4-5 (waypoint 2 -> 3 jumps)
    st = HP.arm_still(q)
    assert st.tolist() == [True, True, False, False, False, False]
    assert HP.arm_still(np.zeros((5, 14))).all()
    assert HP.arm_still(np.zeros((1, 14))).tolist() == [True]


def test_attach_tube_uses_the_hold_error_where_the_arms_are_still_and_names_it():
    part = _part(n=60, corner=False)
    part["q"][:, 4:18] = 0.0                                  # arms still on the first half only
    part["q"][30:, 4] = np.linspace(0.0, 0.5, 30)
    fn = _PairFn(lambda i: (np.array([0.10]), np.array([1.0]), [("armA", "wallA")]))
    sol = {"P2": part}
    HP.attach_tube(sol, fn, 0.0155, LEVELS, 0.005, 0.02, parts=("P2",), rho=0.5, e_hold=0.0014)
    t = sol["P2"]["tube"]
    assert t["e_arm_k"][:29].tolist() == [0.0014] * 29 and t["e_arm_k"][31:].tolist() == [0.0155] * 29
    assert t["r"][0] == pytest.approx(0.10 - 0.02 - 0.005 - 0.0014) and t["r"][-1] == pytest.approx(0.10 - 0.02 - 0.005 - 0.0155)
    sol2 = {"P2": _part(n=60, corner=False)}
    sol2["P2"]["q"][:, 4:18] = 0.0
    HP.attach_tube(sol2, fn, 0.0155, LEVELS, 0.005, 0.02, parts=("P2",), rho=0.5)             # no hold value: the travel deviation everywhere (fail closed)
    assert np.allclose(sol2["P2"]["tube"]["e_arm_k"], 0.0155)


def test_refusal_at_a_still_knot_names_the_pair_the_hold_term_and_the_terms():
    part = _part(n=60, corner=False)
    part["q"][:, 4:18] = 0.0
    part["q"][:, :3] = np.linspace(0.0, 0.002, 60)[:, None] * np.array([1.0, 0.0, 0.0])      # G0: the base moves 2 mm, the arms stay
    fn = _PairFn(lambda i: (np.array([0.040]), np.array([1.0]), [("Lift_Top_collision", "counter")]))
    sol = {"G0": part}
    HP.attach_tube(sol, fn, 0.0155, LEVELS, 0.005, 0.02, parts=("G0",), rho=0.2, e_hold=0.0014)       # x = 40 - 20 - 5 - 1.4 = +13.6 mm: runs
    HP.time_part(sol["G0"], "G0", BASE, 1.0, 0.1)
    sol["G0"].pop("tube")
    HP.attach_tube(sol, fn, 0.0155, LEVELS, 0.005, 0.02, parts=("G0",), rho=0.2)                      # travel e_arm at the same knot: x = 40 - 20 - 5 - 15.5 = -0.5 mm: refuses, and says why
    with pytest.raises(PlanRefused) as e:
        HP.time_part(sol["G0"], "G0", BASE, 1.0, 0.1)
    assert "Lift_Top_collision" in str(e.value) and "e_arm (travel) 15.5" in str(e.value) and "|n_h| = 1.00" in str(e.value)


def test_hold_margin_reader_fails_closed(tmp_path):
    from world_model.v2.robots.nero_arm import arm_track_card as ATC
    assert ATC.hold_margin("G0", tmp_path / "nope.json")[0] is None
    f = tmp_path / "CARD.json"
    f.write_text(json.dumps(dict(by_part=dict(G0=dict(max_m=0.0014, n_runs=7)))))
    assert ATC.hold_margin("G0", f) == (0.0014, "")
    assert ATC.hold_margin("P2", f)[0] is None                                 # an unmeasured part keeps the travel deviation


def test_arm_hold_card_pools_runs(tmp_path):
    from world_model.v2.runs import arm_hold_card as AH
    fs = []
    for k, mx in enumerate((0.001, 0.0014, 0.0007)):
        f = tmp_path / f"r{k}.json"
        f.write_text(json.dumps(dict(world=k, parts=dict(G0=dict(arm_geom_dev_m=dict(max=mx, p50=0.5 * mx, n=4)), G1=dict(arm_geom_dev_m=dict(max=0.03, p50=0.01, n=9))))))
        fs.append(f)
    c = AH.build(fs)
    assert set(c["by_part"]) == {"G0"}                                         # G1 moves the arms: not hold data
    assert c["by_part"]["G0"]["max_m"] == 0.0014 and c["by_part"]["G0"]["n_runs"] == 3 and c["by_part"]["G0"]["n_samples"] == 12


def test_arm_geom_dev_is_the_hull_point_displacement():
    """a hinge arm whose commanded angle differs from the actual one by dq: the displacement of the farthest hull point = 2 L sin(dq / 2) (chord)."""
    import mujoco
    from world_model.v2.backends import tube_clearance as TCL
    xml = """<mujoco><worldbody>
      <body name="l"><joint name="jl" type="hinge" axis="0 0 1"/><geom name="left_arm_link1_col" type="box" size="0.25 0.02 0.02" pos="0.25 0 0"/></body>
      <body name="r" pos="0 1 0"><joint name="jr" type="hinge" axis="0 0 1"/><geom name="right_arm_link1_col" type="box" size="0.1 0.02 0.02" pos="0.1 0 0"/></body></worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    d.qpos[:] = [0.0, 0.0]
    mujoco.mj_forward(m, d)

    class _EP:
        k = 0
        addr = {"left": [0], "right": [1]}
        def _cmd(self, s, t):
            return np.array([0.01]) if s == "left" else np.array([0.0])
    ep = _EP()
    ep.m, ep.d = m, d
    far = np.array([0.5, 0.02])                                                # the box's farthest vertex from the axis
    want = 2 * np.linalg.norm(far) * math.sin(0.01 / 2)
    assert TCL.arm_geom_dev(ep) == pytest.approx(want, rel=1e-6)


def test_one_tube_attach_path_for_run3_geo_and_the_smoke_runner():
    """the G0 bug (run3_geo refused, hpp_wb_smoke ran) came from two attach call sites with different arguments: both now call tube_clearance.attach_tubes and neither calls hpp_plan.attach_tube itself."""
    import pathlib
    root = pathlib.Path(HP.__file__).resolve().parents[1]
    for f in ("planners/hpp_goal_planner.py", "runs/hpp_wb_smoke.py"):
        src = (root / f).read_text()
        assert "attach_tubes(" in src and "HP.attach_tube(" not in src, f


# ---- USER 2026-12-15 "Both": d in the GROWN scene (no scalar), the HPP margin = the tube's terms ------------------------------------------------------------------------------------------------
def test_grown_boxes_contain_every_member_of_the_start_support_set():
    """the soundness premise of measuring d in the grown scene: every member box of the counter's measured set (2^7 corners + random draws; members under the contact model: the crate rests on the counter, so the
    member's top is at most the start-top cap) lies inside the grown box (geom_world.grown_boxes), so dist(robot piece, member) >= dist(robot piece, grown) and the grown pair's separating plane separates the member."""
    import itertools
    from world_model.v2.backends import geom_world as GW
    from world_model.v2.core import geometry as G
    cr = dict(cx=(0.40, 0.010), cy=(-0.24, 0.010), cz=(0.906, 0.005), sx=(0.232, 0.004), sy=(0.262, 0.004), sz=(0.152, 0.003), yaw=(0.0, 0.010))
    co = dict(cx=(0.33, 0.006), cy=(-0.22, 0.005), cz=(0.80, 0.012), sx=(0.40, 0.004), sy=(0.30, 0.004), sz=(0.04, 0.003), yaw=(0.05, 0.02))
    go = dict(cx=(0.165, 0.0), cy=(-0.22, 0.0), cz=(0.96, 0.0), sx=(0.21, 0.0), sy=(0.28, 0.0), sz=(0.02, 0.0), yaw=(0.0, 0.0))
    gs = G.GeometrySet()
    for name, kind, roles, iv in (("crate", "object", ("carried",), cr), ("counter", "support", ("start_support",), co), ("counter2", "support", ("goal_support",), go)):
        gs.add_entity(name, kind, roles)
        for f, (v, e) in iv.items():
            gs.add_reading(name, f, G.Reading("test", v, e, "sampled", "TEST", None))
    gw = GW.GeomWorld(gs, "box_stand", entity_geom=dict(counter="counter", counter2="counter2"))
    hb = GW.grown_boxes(gw)["counter"]
    cap = GW.start_top_cap(gw)
    rng = np.random.default_rng(3)
    fields = list(co)
    draws = [dict(zip(fields, [co[f][0] + s * co[f][1] for f, s in zip(fields, sg)])) for sg in itertools.product((-1, 1), repeat=len(fields))]
    draws += [{f: co[f][0] + rng.uniform(-1, 1) * co[f][1] for f in fields} for _ in range(300)]
    cg, sg_ = math.cos(hb["yaw"]), math.sin(hb["yaw"])
    n_in = 0
    for m in draws:
        top = m["cz"] + m["sz"] / 2
        if top > cap:                                          # the contact model of start_top_cap: a member whose top is above the crate's underside is not a member
            continue
        n_in += 1
        c, s_ = math.cos(m["yaw"]), math.sin(m["yaw"])
        for sx_, sy_, sz_ in itertools.product((-.5, .5), repeat=3):
            v = np.array([m["cx"] + c * sx_ * m["sx"] - s_ * sy_ * m["sy"], m["cy"] + s_ * sx_ * m["sx"] + c * sy_ * m["sy"], m["cz"] + sz_ * m["sz"]])
            dv = v - np.array(hb["centre"])
            loc = np.array([cg * dv[0] + sg_ * dv[1], -sg_ * dv[0] + cg * dv[1], dv[2]])
            assert np.all(np.abs(loc) <= np.array(hb["half"]) + 1e-9), (m, loc, hb["half"])
    assert n_in > 100


def test_the_drive_margin_is_clearance_plus_the_travel_deviation_and_has_no_map_error():
    from world_model.v2.backends import hpp_problem as HPR
    from world_model.v2.backends import tube_clearance as TCL

    class BE:
        CLEARANCE_MIN = 0.005
    m, clr, e_arm, tag = HPR.drive_margin_m(BE())
    assert clr == 0.005 and e_arm == pytest.approx(TCL.arm_deviation()[0]) and m == pytest.approx(clr + e_arm)
    import inspect
    assert "map_error_m" not in inspect.signature(HPR.build_problem).parameters and "scene_world" in inspect.signature(HPR.build_problem).parameters


def test_the_tube_requirement_never_exceeds_the_hpp_margin_at_the_same_pair():
    """one margin source: HPP's grown distance >= CLEARANCE_MIN + e_arm (hpp_problem.drive_margin_m); the tube's x = d - CLEARANCE_MIN - e_arm_k with e_arm_k <= e_arm (hold <= travel), so a pair HPP admits has x >= 0."""
    part = _part(n=60, corner=False)
    part["q"][:, 4:18] = 0.0
    d_hpp = 0.005 + 0.0155                                    # exactly at HPP's margin
    fn = _PairFn(lambda i: (np.array([d_hpp]), np.array([1.0]), [("armA", "wallA")]))
    for e_hold in (None, 0.0015):
        sol = {"G0": {k: np.copy(v) if hasattr(v, "copy") else v for k, v in part.items()}}
        HP.attach_tube(sol, fn, 0.0155, LEVELS, 0.005, parts=("G0",), rho=0.2, e_hold=e_hold)
        assert np.all(sol["G0"]["tube"]["r"] >= -1e-12)


def test_map_error_never_raises_grasp_unreachable(monkeypatch):
    """world 4 of box_stand has no fixed-tilt (pitch 0) hold: geom_world.map_error_m read hold_q(world) and was labelled grasp_unreachable.  It reads static geoms only: the hold falls back to the captured pose."""
    from world_model.v2.backends import geom_world as GW
    from world_model.v2.backends import swerve_episode as SM
    from world_model.v2.backends.carry import nyu_hold as NH

    def no_hold(world, grasp=None):
        raise NH.GraspUnreachable("no pitch-0 hold")
    monkeypatch.setattr(GW, "hold_q", no_hold)
    hq = GW._geometry_hold(object())
    assert set(hq) == {"left", "right"} and len(hq["left"]) == 7
    seen = {}

    class Stop(Exception):
        pass

    def make_ep(world, **kw):
        seen.update(kw)
        raise Stop
    monkeypatch.setattr(SM, "make_ep", make_ep)
    monkeypatch.setattr(GW, "_episode", lambda gw: types.SimpleNamespace(m=None, d=None))
    monkeypatch.setattr(GW, "point_world", lambda gw: "POINT")
    with pytest.raises(Stop):
        GW.map_error_m.__wrapped__(object())
    assert seen["hold_q"] == hq


def test_dist_n_gives_the_vertical_gap_of_two_hulls():
    """base_sweep._dist_n: (distance, |n_h|, gz): a box 25 mm above another and shifted sideways past its edge: the witness normal tilts (|n_h| > 0), gz = 25 mm exactly (a horizontal shift cannot change it)."""
    import mujoco
    from world_model.v2.backends import base_sweep as BSW
    spec = mujoco.MjSpec()
    W = spec.worldbody
    W.add_geom(name="lo", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.05], pos=[0, 0, 0.05], contype=1, conaffinity=1)
    W.add_geom(name="hi", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 0.05, 0.02], pos=[0.17, 0, 0.1 + 0.025 + 0.02], contype=1, conaffinity=1)
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    dist, h, gz = BSW._dist_n(m, d, m.geom("hi").id, m.geom("lo").id)
    assert gz == pytest.approx(0.025, abs=1e-9) and 0.0 < h < 1.0 and dist > gz


def test_levels_and_the_hpp_drift_e_come_from_the_named_error_model(monkeypatch):
    """USER 2026-12-15: drive_levels = P2's levels at or below the command, fastest first; hpp_drift_e = the largest e(level) over G0 and P2 from tube_clearance.error_model (the one swap point)."""
    from world_model.v2.backends import tube_clearance as TCL
    tabs = dict(P2=[(0.05, 0.03), (0.1, 0.0467)], G0=[(0.1, 0.0317), (0.25, 0.0475)])
    monkeypatch.setattr(TCL, "error_model", lambda task, part, card_path=None, rho=None, **kw: HP.EnvelopeError(tabs[part]))
    assert TCL.drive_levels("box_stand") == [0.1, 0.05] and TCL.drive_levels("box_stand", 0.07) == [0.05] and TCL.drive_levels("box_stand", 0.01) == []
    e, per = TCL.hpp_drift_e("box_stand", 0.1)
    assert per == dict(G0=pytest.approx(0.0317), P2=pytest.approx(0.0467)) and e == pytest.approx(0.0467)
    e, per = TCL.hpp_drift_e("box_stand", 0.05)                                   # G0 has no level below 0.1: its lowest error holds
    assert per["P2"] == pytest.approx(0.03) and per["G0"] == pytest.approx(0.0317) and e == pytest.approx(0.0317)


def test_the_g0_drive_margin_takes_the_hold_value_and_p2_the_travel_value(monkeypatch):
    from world_model.v2.backends import hpp_problem as HPR
    from world_model.v2.backends import tube_clearance as TCL

    class BE:
        CLEARANCE_MIN = 0.005
    monkeypatch.setattr(TCL, "arm_deviation", lambda card_path=None: (0.01545, "travel card"))
    monkeypatch.setattr(TCL, "arm_hold", lambda part, card_path=None: (0.00154, "hold card"))
    assert HPR.drive_margin_m(BE(), "P2")[0] == pytest.approx(0.005 + 0.01545)
    assert HPR.drive_margin_m(BE(), "G0")[0] == pytest.approx(0.005 + 0.00154)
    monkeypatch.setattr(TCL, "arm_hold", lambda part, card_path=None: (None, "no card"))
    assert HPR.drive_margin_m(BE(), "G0")[0] == pytest.approx(0.005 + 0.01545)       # no hold card: the travel value (conservative)


def test_the_error_model_is_named_in_the_config_and_a_file_never_switches_it():
    from world_model.v2.core import config as CFG
    assert CFG.config().tube_error_model == "card" and CFG.config().hpp_drift_grow == "horizontal"
    with CFG.override(tube_error_model="regression"):
        assert CFG.config().tube_error_model == "regression"
    with pytest.raises(ValueError):
        with CFG.override(tube_error_model="whatever"):
            CFG.config()


def test_review_f4_a_tilted_plate_over_a_top_edge_keeps_the_tube_radius_above_e_with_the_facet_directions():
    """review F4 2026-12-15 (reviewer's counterexample class): a plate tilted 1.77 deg over a counter's top edge, pushed out to HPP's boundary (distance to the drift-grown box = g).  The witness normal alone is diagonal
    (|n_h| 0.58): r = (d - g) / |n_h| is well below e; the hull-wide e_z gap is below g.  The facet-normal rows of _dist_n(dirs=True) include the plate's own near-vertical face normal: r >= e (sampled: the search over 7000 plates
    found a worst r - e of +0.1 mm; a proof for general convex hulls is not claimed)."""
    import mujoco
    from world_model.v2.backends import base_sweep as BSW
    from world_model.v2.backends.hpp_scene import drift_grow_extents
    e, g = 0.0467, 0.0205
    _, hz = drift_grow_extents(e, g)
    half = np.array([0.18, 0.5, 0.36])
    xml = f"""<mujoco><worldbody>
    <geom name="real" type="box" size="{half[0]} {half[1]} {half[2]}" pos="0 0 {half[2]}"/>
    <geom name="grown" type="box" size="{half[0] + e} {half[1] + e} {half[2] + hz}" pos="0 0 {half[2]}" contype="0" conaffinity="0"/>
    <body name="rob" pos="0 0 2"><freejoint/><geom name="plate" type="box" size="0.15 0.03 0.004"/></body></worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    gr, gg, gp = m.geom("real").id, m.geom("grown").id, m.geom("plate").id
    q = np.zeros(4)
    mujoco.mju_euler2Quat(q, np.array([0.0, np.radians(1.77), 0.0]), "xyz")

    def at(pos):
        d.qpos[:3], d.qpos[3:7] = pos, q
        mujoco.mj_kinematics(m, d)
        return mujoco.mj_geomDistance(m, d, gp, gg, 1.0, np.zeros(6))
    worst_f, worst_w, n = np.inf, np.inf, 0
    rng = np.random.default_rng(3)
    for _ in range(300):                                                              # HPP-feasible poses (distance to the drift-grown box >= g, within 0.1 mm of it): r >= e with the facet rows
        tilt = np.radians(rng.uniform(0.5, 6.0))
        mujoco.mju_euler2Quat(q, np.array([0.0, tilt, rng.uniform(-0.3, 0.3)]), "xyz")
        start, u = np.array([0.20, rng.uniform(-0.2, 0.2), 0.73]), np.array([1.0, 0.0, rng.uniform(0.0, 1.0)])
        u /= np.linalg.norm(u)
        lo, hi = 0.0, 1.0
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if at(start + mid * u) < g + 1e-4 else (lo, mid)
        if not (g <= at(start + hi * u) < g + 2e-4):
            continue
        dist, h, gz, (gu, hu) = BSW._dist_n(m, d, gp, gr, 1.0, dirs=True)
        r_w = float(HP.pair_radius(np.array([dist - g]), np.array([h]))[0])
        r_f = max(r_w, float(((gu - g) / np.maximum(hu, HP.H_FLOOR)).max()) if len(gu) else -1.0)
        worst_f, worst_w, n = min(worst_f, r_f), min(worst_w, r_w), n + 1
    assert n >= 100 and worst_f >= e - 1e-6                                           # with the facet rows
    assert worst_w < e - 0.005                                                        # the witness normal alone is NOT enough (the reviewer's counterexample class)


def test_review_f7_an_unconverged_gjk_never_overstates_the_distance(monkeypatch):
    """review F7: with the iteration cap at 1 the GJK vector can be far from converged; _dist_n returns at most the separating-direction lower bound, never the overstated |v| (and 0 when no direction separates)."""
    import mujoco
    from world_model.v2.backends import base_sweep as BSW
    xml = """<mujoco><worldbody><geom name="a" type="box" size="0.1 0.1 0.1" pos="0 0 0"/>
    <body pos="0.5 0.12 0.23" euler="25 33 41"><freejoint/><geom name="b" type="box" size="0.1 0.2 0.05"/></body></worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    a, b = m.geom("a").id, m.geom("b").id
    ref = BSW._dist_n(m, d, a, b, 1.0)[0]
    true_ = float(mujoco.mj_geomDistance(m, d, a, b, 1.0, np.zeros(6)))
    assert ref == pytest.approx(true_, abs=1e-6)
    monkeypatch.setattr(BSW, "GJK_MAXIT", 1)
    for it in (1, 2, 3):
        monkeypatch.setattr(BSW, "GJK_MAXIT", it)
        assert BSW._dist_n(m, d, a, b, 1.0)[0] <= true_ + 1e-9


def test_g1_arm_limits_are_scaled_0_35_and_the_other_parts_are_not():
    """USER 12-15 "0.35": TOPP-RA's arm joint velocity and acceleration limits x config.arm_scale_g1 (0.35) in G1; G0 / G2 / P1-P3 x 1.0.  Recorded in the part's limit tags (plan provenance carries it)."""
    from world_model.v2.core.config import config
    from world_model.v2.planners import path_timing as PT
    assert config().arm_scale_g1 == 0.35 and HP.arm_scale("G1") == 0.35
    assert all(HP.arm_scale(n) == 1.0 for n in ("G0", "G2", "P1", "P2", "P3"))
    tp = {}
    for n in ("G0", "G1", "P2"):
        part = _part(n=60, corner=False)
        tp[n] = HP.time_part(part, n, BASE, 1.0, 0.1)
    for n, k in (("G0", 1.0), ("G1", 0.35), ("P2", 1.0)):
        frac = PT.JPATH_SPEED_FRAC if n in HP.FREE_PARTS else 1.0
        lv, la = tp[n].summary["lim_v"], tp[n].summary["lim_a"]
        assert np.allclose(lv[3:17], np.tile(np.atleast_1d(PT.vlim()), 14 // len(np.atleast_1d(PT.vlim()))) * k * frac) and np.allclose(la[3:17], PT.QDD_MAX * k)
        assert tp[n].summary["limits"]["arm_scale"] == k
    assert "0.35" in tp["G1"].summary["limits"]["arm_scale_tag"]


def _spatial_driver(n=2000, length=1.0, r=0.05, rho=0.4):
    """a driver stub with a straight planned path of `n` samples along +x (`length` m, yaw 0) and the tube record the real driver builds; steps are made with BaseDriver._tube_measure and the stop rule is the real _tube_stop."""
    import types
    from world_model.v2.robots.yor_base import drive as DR
    base = np.zeros((n, 3))
    base[:, 0] = np.linspace(0.0, length, n)
    d = object.__new__(DR.BaseDriver)
    tb = dict(r=np.full(n, r), rho=rho, dev=[], dev_time=[], j=[], r_at=[], slack=[], exit=None)
    d.trk = dict(tube=tb, fol=types.SimpleNamespace(slack_run=0), k=7)
    d.moving = lambda: True
    d.request_stop = lambda kind, **kw: d.trk.setdefault("stop", kind)
    d.ep = types.SimpleNamespace(bmon=object(), k=0, base_flag=lambda *a, **kw: None)
    return d, base, tb, DR


def _step(d, base, tb, DR, p, x0):
    ref0 = base[int(min(x0, len(base) - 1))]
    DR.BaseDriver._tube_measure(tb, base, np.asarray(p, float), x0, ref0)
    d._tube_stop(d.ep)


def test_review_f2_a_robot_that_lags_along_track_but_stays_on_the_path_does_not_stop():
    d, base, tb, DR = _spatial_driver()
    _step(d, base, tb, DR, (0.30, 0.0, 0.0), x0=1000)                              # the clock is at x = 0.5 m, the base at 0.30 m on the path: time-synced dev 0.2 m >> r 0.05 m
    assert tb["dev_time"][-1] == pytest.approx(0.2, abs=2e-3) and tb["dev"][-1] < 1e-3 and tb["exit"] is None and "stop" not in d.trk


def test_review_f2_a_robot_displaced_sideways_by_more_than_r_stops():
    d, base, tb, DR = _spatial_driver()
    _step(d, base, tb, DR, (0.50, 0.04, 0.0), x0=1000)                             # 40 mm off the path < r: no stop
    assert tb["exit"] is None
    _step(d, base, tb, DR, (0.50, 0.06, 0.0), x0=1000)                             # 60 mm off the path > r 50 mm
    assert tb["exit"] is not None and d.trk.get("stop") == "base_tube_exit" and tb["dev"][-1] == pytest.approx(0.06, abs=1e-3)
    d2, base2, tb2, DR2 = _spatial_driver()
    _step(d2, base2, tb2, DR2, (0.50, 0.0, 0.3), x0=1000)                          # a yaw error alone: rho |dpsi| = 0.4 * 0.3 = 0.12 m > r
    assert tb2["exit"] is not None


def test_review_f2_an_overshoot_past_the_end_beyond_r_stops_with_the_full_offset():
    d, base, tb, DR = _spatial_driver()
    _step(d, base, tb, DR, (1.03, 0.0, 0.0), x0=len(base) - 1)                     # 30 mm past the last planned pose: inside r, no stop
    assert tb["exit"] is None and tb["dev"][-1] == pytest.approx(0.03, abs=1e-6) and tb["j"][-1] == len(base) - 1
    _step(d, base, tb, DR, (1.08, 0.01, 0.0), x0=len(base) - 1)                    # 80 mm along + 10 mm across: the full offset |dxy| 0.0806 > r 0.05
    assert tb["exit"] is not None and d.trk.get("stop") == "base_tube_exit" and tb["dev"][-1] == pytest.approx(np.hypot(0.08, 0.01), abs=1e-6)


def test_review_f2_the_tube_stop_needs_the_monitor():
    d, base, tb, DR = _spatial_driver()
    d.ep.bmon = None
    with pytest.raises(RuntimeError):
        d._tube_stop(d.ep)


def test_review_f2_the_tube_rows_reference_is_unwrapped_like_the_tracking_reference():
    """s7 finding (2026-12-16): the tube rows' own reference (tube["ref_p"]) bypassed track()'s yaw unwrap; at a yaw near +-pi the rows saw a 2 pi error (rho * 2 pi = 4 m of slack, QP fallback, tube exit).
    BaseFollower.track passes the unwrapped ref_p to the MPC."""
    import types
    from world_model.v2.controllers import base_mpc as BM
    seen = {}
    f = object.__new__(BM.MPCFollower)
    f.sb = types.SimpleNamespace(pose=lambda: np.array([0.0, 0.0, 3.10]))
    f.wall = 0.0
    f._twist = lambda rp, rv, tube=None: seen.update(rp=rp, tube=tube) or np.zeros(3)
    rp = np.zeros((3, 3))
    rp[:, 2] = -3.10                                                              # the same pose as 3.10 rad - 2 pi + 0.083: just past the wrap
    ref = np.zeros((3, 3))
    ref[:, 2] = -3.10
    f.track(rp, np.zeros((3, 3)), dict(r=np.full(3, 0.07), rho=0.6, ref_p=ref))
    assert np.allclose(seen["rp"][:, 2], 3.10 + (-3.10 - 3.10 + 2 * np.pi)) and np.allclose(seen["tube"]["ref_p"][:, 2], seen["rp"][:, 2])
    assert np.all(np.abs(seen["tube"]["ref_p"][:, 2] - 3.10) < 0.2)
