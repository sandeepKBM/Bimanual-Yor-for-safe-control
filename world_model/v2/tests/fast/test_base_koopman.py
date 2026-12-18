"""Koopman (EDMD with control) predictor of the base (backends/base_koopman): the lift, the fit on a synthetic linear system (A, B recovered), shapes, the split, the pose integration.  Pure numpy, no physics."""
import numpy as np
import pytest

from world_model.v2.backends import base_drift_model as DM
from world_model.v2.backends import base_koopman as K
from world_model.v2.robots.yor_base import drive as DR

ALL = K.LiftSpec(prod=True, quad=True, mv=True, rbf=True, wheel=True, delay=True)


def _series(n=400, seed=0, A=None, B=None, lead=1, steer_random=True):
    """a synthetic part: body velocity vb_{k+1} = A vb_k + B cmd_{k+lead} exactly (lead 1: the command of row k+1 drives the step k -> k+1); the other coordinates are random / constant."""
    rng = np.random.default_rng(seed)
    A = np.diag([0.8, 0.7, 0.6]) if A is None else A
    B = np.diag([0.2, 0.3, 0.4]) if B is None else B
    cmd = rng.normal(0, 0.05, (n, 3))
    vb = np.zeros((n, 3))
    for k in range(n - 1):
        u = cmd[k + lead] if k + lead < n else np.zeros(3)
        vb[k + 1] = A @ vb[k] + B @ u
    steer = rng.uniform(-np.pi, np.pi, (n, 4)) if steer_random else np.zeros((n, 4))
    dt = K.DT_S
    pose = np.r_[np.zeros((1, 3)), K.integrate_pose(np.zeros((1, 3)), vb[None, 1:], dt)[0]]
    return dict(n=n, t=np.arange(n) * dt, pose=pose, vb=vb, steer=steer, rate=rng.normal(0, 0.1, (n, 4)), wheel=rng.normal(0, 0.1, (n, 4)), gate=np.ones(n), cmd=cmd, load=np.full(n, 2.0),
                ref_p=pose.copy(), ref_v=np.zeros((n, 3)))


def test_lift_dimension_and_state_prefix():
    s = _series()
    for spec in (K.LiftSpec(), K.LiftSpec(prod=True), K.LiftSpec(prod=True, quad=True, mv=True), K.LiftSpec(prod=True, rbf=True), ALL):
        X = K.state_matrix(s, spec, 1)
        assert X.shape == (s["n"], spec.nx)
        Z = K.psi(spec, X)
        assert Z.shape == (s["n"], spec.dim)
        assert np.array_equal(Z[:, :spec.nx], X)
    assert K.LiftSpec().nx == K.NX_BASE == 17 and K.STATE_NAMES[K.GATE] == "gate" and K.STATE_NAMES[K.LOAD] == "load"


def test_lift_products_and_rbf_values():
    spec = K.LiftSpec(prod=True, quad=True, mv=True, rbf=True)
    x = np.zeros((1, K.NX_BASE))
    x[0, :3] = (0.1, -0.2, 0.3)
    x[0, K.COS] = np.cos([0.0, 0.5, 1.0, 1.5])
    x[0, K.SIN] = np.sin([0.0, 0.5, 1.0, 1.5])
    x[0, K.LOAD] = 3.0
    z = K.psi(spec, x)[0]
    nx = K.NX_BASE
    assert z[nx + 0] == pytest.approx(0.1 * 1.0)                               # vx * cos0
    assert z[nx + 7] == pytest.approx(0.1 * np.sin(1.5))                       # vx * sin3
    assert z[nx + 8] == pytest.approx(-0.2 * 1.0)                              # vy * cos0
    assert z[nx + 24] == pytest.approx(0.1 ** 2)                               # vx^2
    assert z[nx + 30] == pytest.approx(3.0 * 0.1)                              # load * vx
    r = z[nx + 33:]
    assert r.shape == (12,) and np.all(r >= 0) and np.all(r <= 1.0 + 1e-12)
    # wheel 0 points along +x and the body moves along +x with a little lateral part: the RBF at centre 0 of wheel 0 is the largest of the three
    x2 = np.zeros((1, K.NX_BASE)); x2[0, :2] = (0.1, 0.0); x2[0, K.COS] = 1.0
    r2 = K.psi(K.LiftSpec(rbf=True), x2)[0, K.NX_BASE:].reshape(3, 4)
    assert r2[1, 0] == pytest.approx(1.0) and r2[0, 0] < r2[1, 0] and r2[2, 0] < r2[1, 0]


def test_fit_recovers_a_linear_system():
    A, B = np.diag([0.8, 0.7, 0.6]), np.diag([0.2, 0.3, 0.4])
    sers = [_series(seed=s) for s in range(4)]
    m = K.fit(sers, K.LiftSpec(), 1, 1e-10)
    assert np.allclose(m.A[:3, :3], A, atol=1e-6) and np.allclose(m.B[:3], B, atol=1e-6)
    assert np.abs(m.A[:3, 3:]).max() < 1e-6                                    # nothing else drives the velocity
    assert m.A[K.LOAD, K.LOAD] == 1.0 and np.abs(m.A[K.LOAD, :K.LOAD]).max() == 0.0 and np.all(m.B[K.LOAD] == 0.0)     # the load row is frozen
    # the wrong alignment (lead 0) cannot fit this system: its one-step error is far larger
    m0 = K.fit(sers, K.LiftSpec(), 0, 1e-10)
    Z, Zn, U = K.transitions(sers, K.LiftSpec(), 1)
    e1 = np.abs(m.step(Z, U)[:, :3] - Zn[:, :3]).max()
    Z0, Zn0, U0 = K.transitions(sers, K.LiftSpec(), 0)
    e0 = np.abs(m0.step(Z0, U0)[:, :3] - Zn0[:, :3]).max()
    assert e1 < 1e-8 < 1e-3 < e0


def test_ridge_shrinks_and_fit_path_matches_fit():
    sers = [_series(seed=s) for s in range(2)]
    path = K.fit_path(sers, K.LiftSpec(prod=True), 1, [1e-8, 1e-2, 1.0])
    one = K.fit(sers, K.LiftSpec(prod=True), 1, 1e-2)
    assert np.allclose(path[1e-2].A, one.A) and np.allclose(path[1e-2].B, one.B)
    assert np.linalg.norm(path[1.0].B) < np.linalg.norm(path[1e-8].B)


def test_rollout_and_pose_shapes_and_exact_prediction():
    sers = [_series(seed=s) for s in range(3)]
    m = K.fit(sers, K.LiftSpec(), 1, 1e-10)
    s = _series(seed=9)
    H = 20
    k0 = K.windows(s, H, 5, 1)
    assert len(k0) > 10 and (k0 + H <= s["n"] - 1).all() and (k0 >= 1).all()
    X = m.rollout(K.state_matrix(s, m.spec, 1)[k0], s["cmd"][k0[:, None] + 1 + np.arange(H)[None, :]])
    assert X.shape == (len(k0), H, m.spec.nx)
    P = K.predict_pose(m, s, k0, H)
    assert P.shape == (len(k0), 3)
    dxy, dyaw, tube = K.pose_error(P, s["pose"][k0 + H])
    assert tube.max() < 1e-6                                                    # exact linear system, exact multi-step prediction
    Pd = K.predict_pose_di(s, k0, H, 1)
    assert Pd.shape == (len(k0), 3) and K.pose_error(Pd, s["pose"][k0 + H])[2].max() > 1e-5     # the double integrator ignores the lag: it is wrong here
    mr = K.fit(sers, K.LiftSpec(prod=True), 1, 1e-10, mode="relift")
    Zs = mr.lift(K.state_matrix(s, mr.spec, 1)[k0])
    Zn = mr.step_state(Zs, s["cmd"][k0 + 1])
    assert Zn.shape == Zs.shape and np.allclose(Zn[:, K.LOAD], Zs[:, K.LOAD])


def test_pose_integration_inverts_the_logged_body_velocity():
    """series_from_trace builds the body velocity from a logged (world finite-difference) trace; integrating it returns the logged pose."""
    dt = K.DT_S
    n = 200
    t = np.arange(n) * dt
    yaw = 0.3 + 0.2 * np.sin(t)
    x = 0.05 * t + 0.01 * np.cos(t)
    y = 0.02 * t
    pose = np.stack([x, y, yaw], 1)
    v = np.zeros((n, 3))
    v[1:] = np.diff(pose, axis=0) / dt
    cols = {c: np.zeros(n) for c in DR.TRACE_COLS}
    cols.update(t_s=t, x=x, y=y, yaw=yaw, vx=v[:, 0], vy=v[:, 1], wz=v[:, 2], ref_x=x, ref_y=y, ref_yaw=yaw, load_kg=np.full(n, 1.5))
    tr = dict(cols=list(DR.TRACE_COLS), rows=np.stack([cols[c] for c in DR.TRACE_COLS], 1).tolist())
    s = K.series_from_trace(tr)
    assert s["n"] == n and s["vb"].shape == (n, 3) and s["steer"].shape == (n, 4) and np.all(s["load"] == 1.5)
    P = K.integrate_pose(pose[1:2], s["vb"][None, 2:], dt)[0]
    assert np.abs(P[:, :2] - pose[2:, :2]).max() < 1e-5 and np.abs(K.wrap(P[:, 2] - pose[2:, 2])).max() < 1e-9
    # a pure yaw rate in the body frame: world velocity of the pivot centre is zero
    assert np.abs(K.integrate_pose(np.zeros((1, 3)), np.tile([0.0, 0.0, 0.5], (1, 10, 1)), dt)[0, -1, :2]).max() == 0.0


def test_split_matches_the_drift_model_and_is_by_drive():
    ids = [f"R-X-{i}-w{i % 5}" for i in range(400)]
    assert all(K.split_of(i) == DM.split_of(i) for i in ids)
    frac = {s: np.mean([K.split_of(i) == s for i in ids]) for s in ("train", "cal", "test")}
    assert 0.5 < frac["train"] < 0.7 and 0.1 < frac["cal"] < 0.3 and 0.1 < frac["test"] < 0.3
    assert K.split_of("a") == K.split_of("a")


def test_save_load_roundtrip(tmp_path):
    m = K.fit([_series(seed=1)], K.LiftSpec(prod=True, rbf=True), 1, 1e-4)
    m.save(tmp_path / "m.npz")
    m2 = K.KoopmanModel.load(tmp_path / "m.npz")
    assert m2.spec == m.spec and m2.lead == 1 and np.array_equal(m2.A, m.A) and np.array_equal(m2.B, m.B) and np.array_equal(m2.b, m.b)


def test_moving_windows_flag_rest():
    s = _series(n=100)
    s["cmd"][:] = 0.0
    s["cmd"][50:60] = 0.01
    k0 = np.arange(1, 60, 5)
    mv = K.moving(s, k0, 5, 1)
    assert not mv[0] and mv[-1] and mv.sum() > 0
