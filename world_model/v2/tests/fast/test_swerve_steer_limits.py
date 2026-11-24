"""steer-limit fix (USER 11-22): target inside the joint range, steer hold below v_hold, th_cmd never leaves the range."""
import numpy as np
import mujoco

from world_model.v2.robots.nero_arm import build_variant as BV
from world_model.v2.robots.yor_base import swerve as SW

PI = np.pi


def _sb():
    m = mujoco.MjModel.from_xml_string(BV.variant_xml(base="swerve"))
    d = mujoco.MjData(m)
    return m, d, SW.SwerveBase(m, d)


def _set_steer(m, d, sb, th):
    for i, q in enumerate(sb.steer_q):
        d.qpos[q] = th[i]
    mujoco.mj_forward(m, d)


def test_target_inside_range_random():
    rng = np.random.default_rng(0)
    mg = SW.Limits().steer_margin
    for _ in range(5000):
        t = rng.uniform(-PI, PI)
        th_now = rng.choice([-1, 1]) * rng.uniform(PI - 0.3, PI) if rng.random() < 0.6 else rng.uniform(-PI, PI)
        a, sg, e = SW._steer_target(t, th_now, mg)
        assert abs(a) <= PI - mg + 1e-12
        assert abs(e - (a - th_now)) < 1e-12
        assert sg in (1.0, -1.0)
        # the target is a direction of the wheel axis: t (sgn +1) or t+pi (sgn -1)
        assert abs(np.sin(a - t - (0 if sg > 0 else PI))) < 1e-9 or abs(a) == PI - mg
        if abs(SW._wrap(t - th_now)) < PI - mg and abs(th_now) <= PI - mg:   # both candidates reachable inside -> reversal keeps travel <= pi/2
            pass


def test_reversal_travel_le_half_pi_when_range_allows():
    rng = np.random.default_rng(1)
    mg = SW.Limits().steer_margin
    n = 0
    for _ in range(5000):
        t, th_now = rng.uniform(-PI, PI), rng.uniform(-PI + mg, PI - mg)
        ds = [float(SW._wrap(c - th_now)) for c in (t, t + PI)]
        if all(abs(th_now + d) <= PI - mg for d in ds):
            _, _, e = SW._steer_target(t, th_now, mg)
            assert abs(e) <= PI / 2 + 1e-9
            n += 1
    assert n > 500


def test_module_cmd_targets_inside_range_near_limit():
    m, d, sb = _sb()
    rng = np.random.default_rng(2)
    mg = sb.lim.steer_margin
    for _ in range(300):
        _set_steer(m, d, sb, rng.choice([-1, 1], 4) * rng.uniform(PI - 0.2, PI, 4))
        tw = np.array([*rng.uniform(-0.25, 0.25, 2), rng.uniform(-0.5, 0.5)])
        th, _ = sb.module_cmd(tw)
        assert np.all(np.abs(th) <= PI - mg + 1e-12)


def test_tiny_twist_holds_steer():
    m, d, sb = _sb()
    th0 = np.array([-0.9, 0.7, -2.5, 3.0])
    _set_steer(m, d, sb, th0)
    for tw in ([0.002, 0.0, 0.0], [-0.0015, 0.001, 0.0], [0.0, 0.002, 0.0]):
        th, qd = sb.module_cmd(np.array(tw))
        assert np.allclose(th, th0)
        assert np.all(np.abs(qd) * sb.R_wheel <= 0.0025)
    th, qd = sb.module_cmd(np.array([0.0, 0.0, 0.0]))                  # below v_floor: stopped
    assert np.allclose(th, th0) and np.all(qd == 0.0)


def test_th_cmd_never_leaves_range_scripted():
    """report case: FL steer sits at -181 deg while the target keeps running to -222 deg (old: th_cmd = prev + clip(wrap(th-prev)))."""
    m, d, sb = _sb()
    mg = sb.lim.steer_margin
    _set_steer(m, d, sb, np.full(4, np.radians(-178.0)))
    dt = 0.005
    # backward-line-like direction that wants the module near -180, then the next turn
    seq = [np.array([-0.2, -0.05, 0.0])] * 400 + [np.array([-0.2, -0.12, 0.0])] * 400 + [np.array([0.0, 0.0, 0.4])] * 400 + [np.array([-0.2, 0.0, 0.0])] * 400
    for tw in seq:
        sb.apply(tw, dt)
        assert np.all(np.abs(sb.th_cmd) <= PI - mg + 1e-12)
    # old behaviour for reference: unwrapped accumulation drifts past pi
    prev, mx = np.radians(-181.0), 4.0 * dt
    for _ in range(100):
        prev = prev + np.clip(SW._wrap(np.radians(-222.0 + 360 * 0) - prev), -mx, mx)
    assert abs(prev) > PI                                              # the old law left the range; the new one cannot
    # new law from the same state
    new = np.radians(-178.0)
    tgt, _, _ = SW._steer_target(np.radians(-222.0), new, mg)
    assert abs(tgt) <= PI - mg
    for _ in range(100):
        new = np.clip(new + np.clip(tgt - new, -mx, mx), -(PI - mg), PI - mg)
    assert abs(new) <= PI - mg


def test_pre_steer_clamped():
    m, d, sb = _sb()
    _set_steer(m, d, sb, np.full(4, PI - 0.01))
    for _ in range(300):
        sb.pre_steer(-PI / 2, 0.005)
        assert np.all(np.abs(sb.th_cmd) <= PI - sb.lim.steer_margin + 1e-12)
    assert np.allclose(sb.th_cmd, -PI / 2, atol=1e-6)


def test_align_gate_reversed_wheel_aligned():
    m, d, sb = _sb()
    _set_steer(m, d, sb, np.zeros(4))
    assert sb.align_gate(np.array([-0.2, 0.0, 0.0])) == 1.0
