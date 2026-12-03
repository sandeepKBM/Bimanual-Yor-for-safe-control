"""closed-form a_max inverses of the base rows (checks/base_motion a_torque / a_claw_dynamic / a_open_content_base, checks/base_tip a_tip):
round trip against the row itself (margin 0 at the bound, passes at 0.99 x, refuses at 1.01 x), on the fake backends of test_base_motion plus seeded random draws.  No sim."""
import numpy as np
import pytest

from world_model.v2.core.worlds.objects import Contents
from world_model.v2.checks import base_motion as BM
from world_model.v2.checks import base_tip as T
from world_model.v2.checks.base_tip import Accel
from world_model.v2.tests.fast.test_base_motion import C, CD, Fake, FakeClaw

NDRAW = 25


def _accs(kind, v, w=0.0, alpha=0.0):
    return {"line": Accel(a_lin=v, alpha=alpha, w=w)} if kind == "line" else {"turn": Accel(alpha=v, w=w)} if kind == "alpha" else {"turn": Accel(alpha=alpha, w=v)}


def _roundtrip(row_of, bound, scale, w, alpha, tol):
    """row_of(accs) -> Row.  bound = {"line","alpha","w"} from the inverse; margin tolerance tol is absolute."""
    for kind, key, fixed in (("line", "line", dict(w=w, alpha=alpha)), ("alpha", "alpha", dict(w=w)), ("w", "w", dict(alpha=alpha))):    # line: JOINT (USER 2026-12-03)
        b = bound[key]
        assert np.isfinite(b) and b > 0.0, (kind, b)
        r = row_of(_accs(kind, b, **fixed))
        assert r.ok is True and -1e-12 * scale <= r.margin <= tol * scale, (kind, r.margin)      # passes AT the returned bound (back-off), margin ~ 0
        assert row_of(_accs(kind, 0.99 * b, **fixed)).ok, kind
        r2 = row_of(_accs(kind, 1.01 * b, **fixed))
        assert not r2.ok and r2.margin < 0.0, kind


def test_a_torque_roundtrip_fake_and_random():
    env = Fake()
    b = BM.a_torque(env, C, w=1.0, alpha=0.2)
    _roundtrip(lambda a: BM.torque_row(env, C, a), b, 1.0, 1.0, 0.2, 1e-6)
    rng = np.random.default_rng(11)
    for i in range(NDRAW):
        env = Fake()
        env.t0, env.g, env.ga, env.gw = (rng.normal(size=7), rng.normal(size=(7, 2)), rng.normal(size=7), rng.normal(size=7))
        env.tau_lim = rng.uniform(6.0, 14.0, 7)
        env.F_cap = rng.uniform(15.0, 40.0)
        lo = rng.uniform(0.5, 1.5)
        c = Contents(lo, lo + rng.uniform(0.0, 1.0), np.zeros((1, 3)))
        w = rng.uniform(0.0, 1.5)
        a0 = BM.a_torque(env, c, w=w)["alpha"]
        assert a0 > 0.0
        alpha = rng.uniform(0.05, 0.9) * min(a0, 5.0)
        b = BM.a_torque(env, c, w=w, alpha=alpha)
        _roundtrip(lambda a: BM.torque_row(env, c, a), b, 1.0, w, alpha, 1e-6)


def test_a_torque_refused_at_zero_is_minus_inf():
    env = Fake()
    env.F_cap = 5.0                                     # static claw u = 2 > 1 (test_binding_and_refusal)
    assert not BM.torque_row(env, C, {"line": Accel(a_lin=0.0)}).ok
    b = BM.a_torque(env, C)
    assert b["line"] == -np.inf and b["alpha"] == -np.inf and b["w"] == -np.inf


def test_a_claw_dynamic_roundtrip_fake_and_random():
    env = FakeClaw(yc=0.03)
    b = BM.a_claw_dynamic(env, CD, w=1.0, alpha=0.5)
    _roundtrip(lambda a: BM.claw_dynamic_row(env, CD, a), b, 25.0, 1.0, 0.5, 1e-6)
    rng = np.random.default_rng(12)
    for i in range(NDRAW):
        env = FakeClaw(yc=rng.uniform(-0.05, 0.05), k=-rng.uniform(0.2, 1.0), gy=rng.uniform(0.15, 0.3))
        env.F_cap = rng.uniform(20.0, 40.0)
        m = rng.uniform(0.5, 2.0)
        c = Contents(m, m + rng.uniform(0.0, 0.5), np.zeros((1, 3)))
        w = rng.uniform(0.0, 1.5)
        a0 = BM.a_claw_dynamic(env, c, w=w)["alpha"]
        alpha = rng.uniform(0.05, 0.9) * a0
        b = BM.a_claw_dynamic(env, c, w=w, alpha=alpha)
        _roundtrip(lambda a: BM.claw_dynamic_row(env, c, a), b, env.F_cap, w, alpha, 1e-6)
    env = FakeClaw(yc=0.06)
    assert BM.a_claw_dynamic(env, Contents(5.0, 5.0, np.zeros((1, 3))))["line"] == -np.inf       # heavy: refused at zero (test_claw_dynamic_monotone...)


def test_a_open_content_base_roundtrip_fake_and_random():
    mug = BM.MugGeom(D=0.08, H=0.095, fill_h_max=0.085, mu=0.5, zc_max=0.0475)
    corners = np.array([[0.3, 0.4], [-0.3, 0.4]])
    assert BM.a_open_content_base(mug, corners)["line"] == pytest.approx(BM.G * 2 * 0.01 / 0.08)        # spill binds: A_lim = G min(l)
    b = BM.a_open_content_base(mug, corners, w=0.4, alpha=0.3)
    _roundtrip(lambda a: BM.open_content_base_row(mug, corners, a), b, BM.G, 0.4, 0.3, 1e-6)
    rng = np.random.default_rng(13)
    for i in range(NDRAW):
        D = rng.uniform(0.06, 0.1)
        H = rng.uniform(0.08, 0.12)
        mug = BM.MugGeom(D=D, H=H, fill_h_max=rng.uniform(0.6, 0.95) * H, mu=rng.uniform(0.3, 0.7), zc_max=rng.uniform(0.03, 0.06))
        corners = rng.uniform(-0.6, 0.6, (rng.integers(1, 5), 2))
        w = rng.uniform(0.0, 0.7)
        a0 = BM.a_open_content_base(mug, corners, w=w)["alpha"]
        alpha = rng.uniform(0.05, 0.9) * a0
        b = BM.a_open_content_base(mug, corners, w=w, alpha=alpha)
        _roundtrip(lambda a: BM.open_content_base_row(mug, corners, a), b, BM.G, w, alpha, 1e-6)


def test_a_tip_roundtrip_random():
    rng = np.random.default_rng(14)
    none = Contents(0.0, 0.0, np.zeros((1, 3)))
    for i in range(NDRAW):
        poly = T.Polygon(-rng.uniform(0.08, 0.2), rng.uniform(0.08, 0.2), -rng.uniform(0.1, 0.25), rng.uniform(0.1, 0.25))
        mm = T.MassModel(np.array([rng.uniform(5.0, 20.0)]), np.array([[rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), rng.uniform(0.3, 0.8)]]), np.eye(3), np.zeros(3))
        a = T.a_tip(mm, 0.0, [0, 0, 0], poly)
        assert a > 0.0
        assert abs(T.tip_row(mm, none, {"line": poly}, {"line": T.Accel(a_lin=a)}).margin) <= 1e-9
        assert T.tip_row(mm, none, {"line": poly}, {"line": T.Accel(a_lin=0.99 * a)}).ok
        assert not T.tip_row(mm, none, {"line": poly}, {"line": T.Accel(a_lin=1.01 * a)}).ok


def test_negative_fixed_components_use_magnitude():
    env, mug, corners = Fake(), BM.MugGeom(D=0.08, H=0.095, fill_h_max=0.085, mu=0.5, zc_max=0.0475), np.array([[0.3, 0.4]])
    envc = FakeClaw(yc=0.03)
    for f, row in ((lambda **k: BM.a_torque(env, C, **k), lambda a: BM.torque_row(env, C, a)),
                   (lambda **k: BM.a_claw_dynamic(envc, CD, **k), lambda a: BM.claw_dynamic_row(envc, CD, a)),
                   (lambda **k: BM.a_open_content_base(mug, corners, **k), lambda a: BM.open_content_base_row(mug, corners, a))):
        assert f(w=-0.8, alpha=-0.2) == f(w=0.8, alpha=0.2)
        b = f(w=-0.8, alpha=-0.2)
        assert row({"turn": Accel(alpha=b["alpha"], w=0.8)}).ok and row({"turn": Accel(alpha=0.2, w=b["w"])}).ok


def test_open_content_negative_limit_is_minus_inf():
    mug = BM.MugGeom(D=0.08, H=0.095, fill_h_max=0.085, mu=-0.1, zc_max=0.0475)
    corners = np.array([[0.3, 0.4]])
    b = BM.a_open_content_base(mug, corners)
    assert b == dict(line=-np.inf, alpha=-np.inf, w=-np.inf)
    assert not BM.open_content_base_row(mug, corners, {"line": Accel(a_lin=0.0)}).ok


def test_curved_spread_is_rejected():
    class Curved(Fake):
        def spread(self, vertex, alpha, w2):
            return {"left": np.full(7, 0.01 * (alpha ** 2 + w2 ** 2))}      # k (alpha^2 + w2^2) agrees with its affine fit at (0,0), (1,0), (0,1), (1,1): caught only by the (2,0) / (0,2) probes
    with pytest.raises(ValueError):
        BM.a_torque(Curved(), C)

    class CurvedClaw(FakeClaw):
        def claw_spread(self, vertex, alpha, w2):
            return 0.5 * (alpha ** 2 + w2 ** 2)
    with pytest.raises(ValueError):
        BM.a_claw_dynamic(CurvedClaw(), CD)


def test_a_tip_box_roundtrip_random():
    """the tip row's turn inverse (a_tip_box): margin 0 at the bound, passes at 0.99 x, refuses at 1.01 x, for line, alpha at fixed w, w at fixed alpha;
    off-centre masses so n . Szr != 0 on some edge."""
    rng = np.random.default_rng(7)
    poly = T.Polygon(-0.25, 0.3, -0.22, 0.2)
    for _ in range(NDRAW):
        k = 4
        mm = T.MassModel(rng.uniform(2.0, 20.0, k), np.c_[rng.uniform(-0.1, 0.12, k), rng.uniform(-0.08, 0.08, k), rng.uniform(0.1, 1.2, k)],
                         np.eye(3), np.array([0.05, 0.0, 0.8]))
        cont = Contents(0.5, 3.0, np.array([[0.03, -0.02, 0.05], [-0.03, 0.02, 0.10]]))
        polys = {"line": poly, "turn": poly}
        w, alpha = 0.6, 0.4
        b = T.a_tip_box(mm, cont, polys, w=w, alpha=alpha)
        _roundtrip(lambda accs: T.tip_row(mm, cont, {k_: polys[k_] for k_ in accs}, accs), b, 1.0, w, alpha, 1e-6)


def test_a_tip_box_line_equals_a_tip():
    mm = T.MassModel(np.array([10.0]), np.array([[0.02, 0.0, 0.5]]), np.eye(3), np.zeros(3))
    cont = Contents(0.0, 0.0, np.array([[0.0, 0.0, 0.0]]))
    poly = T.Polygon(-0.1, 0.1, -0.15, 0.15)
    assert T.a_tip_box(mm, cont, {"line": poly})["line"] == pytest.approx(T.a_tip(mm, 0.0, [0, 0, 0], poly), rel=1e-8)


def test_a_tip_box_refuses_outside():
    mm = T.MassModel(np.array([10.0]), np.array([[0.5, 0.0, 0.5]]), np.eye(3), np.zeros(3))      # COM outside the polygon
    cont = Contents(0.0, 0.0, np.array([[0.0, 0.0, 0.0]]))
    b = T.a_tip_box(mm, cont, {"line": T.Polygon(-0.1, 0.1, -0.15, 0.15)})
    assert b["line"] == -np.inf


# ---- JOINT boxes (USER 2026-12-03 "Joint rows (Rec.)"): every entry is read with the other two components acting at the same time ----------------------
def _roundtrip_joint(row_of, inv, w, alpha, a_lin, scale, tol=1e-6):
    """inv(w, alpha, a_lin) -> entries; each entry, with the other two fixed, gives margin ~0 on the joint row, passes at 0.99 x, refuses at 1.01 x."""
    b = inv(w, alpha, a_lin)
    cases = (("line", lambda x: {"line": Accel(a_lin=x, alpha=alpha, w=w)}, b["line"]),
             ("alpha", lambda x: {"turn": Accel(a_lin=a_lin, alpha=x, w=w)}, b["alpha"]),
             ("w", lambda x: {"turn": Accel(a_lin=a_lin, alpha=alpha, w=x)}, b["w"]))
    for name, acc, x in cases:
        if not (np.isfinite(x) and x > 0.0):
            continue
        r = row_of(acc(x))
        assert r.ok and -1e-12 * scale <= r.margin <= tol * scale, (name, x, r.margin)
        assert row_of(acc(0.99 * x)).ok, name
        assert not row_of(acc(1.01 * x)).ok, name


def test_joint_inverses_roundtrip_random():
    rng = np.random.default_rng(21)
    for i in range(NDRAW):
        env = Fake()
        env.t0, env.g, env.ga, env.gw = (rng.normal(size=7), rng.normal(size=(7, 2)), rng.normal(size=7), rng.normal(size=7))
        env.tau_lim = rng.uniform(6.0, 14.0, 7)
        env.F_cap = rng.uniform(15.0, 40.0)
        lo = rng.uniform(0.5, 1.5)
        c = Contents(lo, lo + rng.uniform(0.0, 1.0), np.zeros((1, 3)))
        b0 = BM.a_torque(env, c)
        w, alpha, a_lin = rng.uniform(0.1, 0.5) * min(b0["w"], 2.0), rng.uniform(0.1, 0.4) * min(b0["alpha"], 5.0), rng.uniform(0.1, 0.4) * min(b0["line"], 5.0)
        _roundtrip_joint(lambda a: BM.torque_row(env, c, a), lambda w_, al, al_: BM.a_torque(env, c, w=w_, alpha=al, a_lin=al_), w, alpha, a_lin, 1.0)

        cl = FakeClaw(yc=rng.uniform(-0.05, 0.05), k=-rng.uniform(0.2, 1.0), gy=rng.uniform(0.15, 0.3))
        cl.F_cap = rng.uniform(20.0, 40.0)
        m = rng.uniform(0.5, 2.0)
        cc = Contents(m, m + rng.uniform(0.0, 0.5), np.zeros((1, 3)))
        b0 = BM.a_claw_dynamic(cl, cc)
        w, alpha, a_lin = rng.uniform(0.1, 0.5) * min(b0["w"], 2.0), rng.uniform(0.1, 0.4) * min(b0["alpha"], 5.0), rng.uniform(0.1, 0.4) * min(b0["line"], 5.0)
        _roundtrip_joint(lambda a: BM.claw_dynamic_row(cl, cc, a), lambda w_, al, al_: BM.a_claw_dynamic(cl, cc, w=w_, alpha=al, a_lin=al_), w, alpha, a_lin, cl.F_cap)

        D, H = rng.uniform(0.06, 0.1), rng.uniform(0.08, 0.12)
        mug = BM.MugGeom(D=D, H=H, fill_h_max=rng.uniform(0.6, 0.95) * H, mu=rng.uniform(0.3, 0.7), zc_max=rng.uniform(0.03, 0.06))
        corners = rng.uniform(-0.6, 0.6, (rng.integers(1, 5), 2))
        b0 = BM.a_open_content_base(mug, corners)
        w, alpha, a_lin = rng.uniform(0.1, 0.5) * min(b0["w"], 2.0), rng.uniform(0.1, 0.4) * min(b0["alpha"], 5.0), rng.uniform(0.1, 0.4) * b0["line"]
        _roundtrip_joint(lambda a: BM.open_content_base_row(mug, corners, a), lambda w_, al, al_: BM.a_open_content_base(mug, corners, w=w_, alpha=al, a_lin=al_), w, alpha, a_lin, BM.G)

        poly = T.Polygon(-0.25, 0.3, -0.22, 0.2)
        k = 4
        mm = T.MassModel(rng.uniform(2.0, 20.0, k), np.c_[rng.uniform(-0.1, 0.12, k), rng.uniform(-0.08, 0.08, k), rng.uniform(0.1, 1.2, k)],
                         np.eye(3), np.array([0.05, 0.0, 0.8]))
        ct = Contents(0.5, 3.0, np.array([[0.03, -0.02, 0.05], [-0.03, 0.02, 0.10]]))
        polys = {"line": poly, "turn": poly}
        b0 = T.a_tip_box(mm, ct, polys)
        w, alpha, a_lin = rng.uniform(0.1, 0.5) * min(b0["w"], 2.0), rng.uniform(0.1, 0.4) * min(b0["alpha"], 5.0), rng.uniform(0.1, 0.4) * min(b0["line"], 5.0)
        _roundtrip_joint(lambda accs: T.tip_row(mm, ct, {k_: polys[k_] for k_ in accs}, accs), lambda w_, al, al_: T.a_tip_box(mm, ct, polys, w=w_, alpha=al, a_lin=al_), w, alpha, a_lin, 1.0)


def test_joint_row_is_tighter_than_separate_kinds():
    """the U3 case of the review: a box that passes line-only and turn-only can refuse when all components act at once (here on the tip row)."""
    poly = T.Polygon(-0.25, 0.3, -0.22, 0.2)
    mm = T.MassModel(np.array([20.0, 5.0]), np.array([[0.0, 0.0, 0.3], [0.1, 0.05, 1.1]]), np.eye(3), np.array([0.05, 0.0, 0.8]))
    ct = Contents(1.0, 2.0, np.array([[0.0, 0.0, 0.05]]))
    b0 = T.a_tip_box(mm, ct, {"line": poly, "turn": poly})
    a, al, w = 0.8 * b0["line"], 0.8 * b0["alpha"], 0.0
    assert T.tip_row(mm, ct, {"line": poly}, {"line": Accel(a_lin=a)}).ok
    assert T.tip_row(mm, ct, {"turn": poly}, {"turn": Accel(alpha=al, w=w)}).ok
    assert not T.tip_row(mm, ct, {"line": poly}, {"line": Accel(a_lin=a, alpha=al, w=w)}).ok
