"""backends/base_koopman.py -- an EDMD-with-control Koopman predictor of the YOR swerve base, fitted on the logged drive traces (USER 2026-12-15 "Both, regression first ... koopman ??").  Pure numpy (no physics).

Method: Korda & Mezic 2018, "Linear predictors for nonlinear dynamical systems: Koopman operator meets model predictive control" (Automatica 93).  State x = body-frame velocity (vx, vy, w), the 4 steer angles as
(cos, sin), the 4 steer rates, the alignment gate, the load mass (+ optional measured wheel speeds, + the delayed input); input u = the commanded body twist (robot frame, the base MPC's output).  Lifted observables
psi(x) = [x, products of the velocities with the steer cos / sin, quadratic velocity terms, load x velocity, RBFs on the steer misalignment (the lateral share of the body velocity in each wheel frame)].
Fit z_{k+1} = A z_k + B u_{k+lead} + b by ridge least squares on the TRAIN drives (regressors standardised, penalty lam * n; lam ASSUMED, chosen on the CALIBRATION drives by multi-step pose error, never on train);
the load row is frozen (a constant of the drive).  Prediction: z_0 = psi(x_0), z_{k+1} = A z_k + B u + b, x_hat = z[:nx] (the C of Korda's Eq.).  mode "relift" re-lifts the predicted state each step (a nonlinear NARX
variant, not a linear predictor; kept as an ablation).  The pose is integrated from the predicted body velocity exactly as the logged body velocity integrates to the logged pose (midpoint yaw).

Time: the trace rows are DT_S = 0.025 s apart (drive.TRACE_EVERY * DT).  Row k holds the measured velocity of the interval (k-1, k], the pose at k and the command applied over the control step ending at k, so
the transition k -> k+1 is driven by the command at row k+1 (lead = 1, the physical alignment: the command is computed at k from the state at k); lead = 0 (the row-k command) is a fit option, chosen on calibration.
Not integrated in controllers/base_mpc or the planner (a controller change; the owner decides after backends/../runs/koopman_eval.py).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

VERSION = "base_koopman/1"
DT_S = 0.025          # MODEL s: the trace period (robots/yor_base/drive.TRACE_EVERY * DT = 5 * 0.005)
RHO_M = 0.638         # m, P2 (USER): the tube measure |dxy| + RHO |dyaw|
SPLIT_MOD, SPLIT_TRAIN, SPLIT_CAL = 10, 6, 8      # the SAME split as backends/base_drift_model (sha256(drive id) mod 10: <6 train, <8 cal, else test)
RBF_EPS = 0.01        # ASSUMED m/s: smoothing of the speed in the steer-misalignment ratio
RBF_CENTERS = (-0.6, 0.0, 0.6)    # ASSUMED: RBF centres on the misalignment ratio in [-1, 1]
RBF_WIDTH = 0.4       # ASSUMED
MOVE_EPS = 1e-3       # MODEL: a command above this (m/s or rad/s) is motion (windows with none are rest windows)

NX_BASE = 17
VB, COS, SIN, RATE, GATE, LOAD = slice(0, 3), slice(3, 7), slice(7, 11), slice(11, 15), 15, 16
STATE_NAMES = ("vx", "vy", "w", *(f"cos{i}" for i in range(4)), *(f"sin{i}" for i in range(4)), *(f"srate{i}" for i in range(4)), "gate", "load")


def split_of(drive_id: str) -> str:
    """"train" | "cal" | "test": the split of backends/base_drift_model.split_of (by DRIVE)."""
    h = int(hashlib.sha256(str(drive_id).encode()).hexdigest(), 16) % SPLIT_MOD
    return "train" if h < SPLIT_TRAIN else "cal" if h < SPLIT_CAL else "test"


def wrap(a):
    return (np.asarray(a, float) + np.pi) % (2 * np.pi) - np.pi


# ---- the series of one logged drive part ----------------------------------------------------------------------------------------------
def series_from_trace(trace, load_kg=None) -> dict:
    """trace = dict(cols, rows) of robots/yor_base/drive (TRACE_COLS) -> dict of (n, .) arrays: t, pose (x, y, yaw), vb (body-frame velocity of the interval ending at the row; row 0 = 0), steer, rate, wheel, gate, cmd
    (robot-frame twist), load, ref_p, ref_v (world; NaN rows forward / back filled, velocity 0 there)."""
    rows = np.asarray(trace["rows"], float).reshape(-1, len(trace["cols"]))
    c = {k: rows[:, i] for i, k in enumerate(trace["cols"])}
    n = len(rows)
    t = c["t_s"]
    pose = np.stack([c["x"], c["y"], c["yaw"]], 1)
    vw = np.stack([c["vx"], c["vy"], c["wz"]], 1)
    dt = np.r_[DT_S, np.diff(t)]
    yaw_prev = np.r_[pose[0, 2], pose[:-1, 2]]
    ym = yaw_prev + 0.5 * vw[:, 2] * dt
    co, si = np.cos(ym), np.sin(ym)
    vb = np.stack([co * vw[:, 0] + si * vw[:, 1], -si * vw[:, 0] + co * vw[:, 1], vw[:, 2]], 1)
    ref_p = np.stack([c["ref_x"], c["ref_y"], c["ref_yaw"]], 1)
    ref_v = np.stack([c["ref_vx"], c["ref_vy"], c["ref_wz"]], 1)
    bad = ~np.isfinite(ref_p).all(1)
    if bad.any() and not bad.all():
        idx = np.where(~bad)[0]
        j = idx[np.clip(np.searchsorted(idx, np.arange(n)), 0, len(idx) - 1)]
        jb = idx[np.clip(np.searchsorted(idx, np.arange(n), side="right") - 1, 0, len(idx) - 1)]
        pick = np.where(np.abs(j - np.arange(n)) <= np.abs(jb - np.arange(n)), j, jb)
        ref_p = np.where(bad[:, None], ref_p[pick], ref_p)
        ref_v = np.where(bad[:, None], 0.0, ref_v)
    ref_v = np.where(np.isfinite(ref_v), ref_v, 0.0)
    cmd = np.stack([c["cmd_vx"], c["cmd_vy"], c["cmd_wz"]], 1)
    cmd = np.where(np.isfinite(cmd), cmd, 0.0)
    load = c["load_kg"] if load_kg is None else np.full(n, float(load_kg))
    return dict(n=n, t=t, pose=pose, vb=vb, steer=np.stack([c[f"steer{i}"] for i in range(4)], 1), rate=np.stack([c[f"steer_rate{i}"] for i in range(4)], 1),
                wheel=np.stack([c[f"wheel_w{i}"] for i in range(4)], 1), gate=c["gate"], cmd=cmd, load=load, ref_p=ref_p, ref_v=ref_v)


# ---- the lift ---------------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class LiftSpec:
    prod: bool = False      # velocity x (cos, sin of the 4 steers): 24
    quad: bool = False      # velocity pair products: 6
    mv: bool = False        # load x velocity: 3
    rbf: bool = False       # RBFs on the steer misalignment of each wheel: 4 x len(RBF_CENTERS)
    wheel: bool = False     # the 4 measured wheel speeds join the state
    delay: bool = False     # the previous input joins the state

    @property
    def nx(self) -> int:
        return NX_BASE + 4 * self.wheel + 3 * self.delay

    @property
    def name(self) -> str:
        s = "+".join(k for k in ("prod", "quad", "mv", "rbf", "wheel", "delay") if getattr(self, k))
        return s or "state"

    @property
    def dim(self) -> int:
        return self.nx + 24 * self.prod + 6 * self.quad + 3 * self.mv + 4 * len(RBF_CENTERS) * self.rbf


def state_matrix(ser, spec: LiftSpec, lead: int) -> np.ndarray:
    """(n, nx) state rows of one series.  The delay coordinates at row k = the input of the transition k-1 -> k = cmd[k-1+lead] (row 0 / out of range: 0)."""
    n = ser["n"]
    X = [ser["vb"], np.cos(ser["steer"]), np.sin(ser["steer"]), ser["rate"], ser["gate"][:, None], ser["load"][:, None]]
    if spec.wheel:
        X.append(ser["wheel"])
    if spec.delay:
        idx = np.arange(n) - 1 + lead
        ok = (idx >= 0) & (idx < n)
        X.append(np.where(ok[:, None], ser["cmd"][np.clip(idx, 0, n - 1)], 0.0))
    return np.concatenate(X, 1)


def psi(spec: LiftSpec, X: np.ndarray) -> np.ndarray:
    """(m, nx) -> (m, dim): the observables.  The state is the first nx columns (the readout C is the selector)."""
    X = np.atleast_2d(X)
    m = len(X)
    vb, cs, load = X[:, VB], X[:, 3:11], X[:, LOAD:LOAD + 1]
    out = [X]
    if spec.prod:
        out.append((vb[:, :, None] * cs[:, None, :]).reshape(m, -1))
    if spec.quad:
        out.append(np.stack([vb[:, 0] ** 2, vb[:, 1] ** 2, vb[:, 2] ** 2, vb[:, 0] * vb[:, 1], vb[:, 0] * vb[:, 2], vb[:, 1] * vb[:, 2]], 1))
    if spec.mv:
        out.append(load * vb)
    if spec.rbf:
        co, si = X[:, COS], X[:, SIN]
        lat = -vb[:, :1] * si + vb[:, 1:2] * co                     # lateral velocity of the body in each wheel frame (the w x r share is not included: geometry-free)
        lon = vb[:, :1] * co + vb[:, 1:2] * si
        q = lat / np.sqrt(lat ** 2 + lon ** 2 + RBF_EPS ** 2)       # in [-1, 1]: the steer misalignment (0 = the wheel rolls along the body velocity)
        out.append(np.concatenate([np.exp(-((q - ck) / RBF_WIDTH) ** 2) for ck in RBF_CENTERS], 1))
    return np.concatenate(out, 1)


# ---- the model --------------------------------------------------------------------------------------------------------------------------
@dataclass
class KoopmanModel:
    spec: LiftSpec
    lead: int
    lam: float
    A: np.ndarray       # (d, d)
    B: np.ndarray       # (d, 3)
    b: np.ndarray       # (d,)
    mode: str = "lifted"        # "lifted" (linear predictor, Korda) | "relift" (re-lift the predicted state each step)
    n_fit: int = 0

    def lift(self, X):
        return psi(self.spec, X)

    def step(self, Z, U):
        """one step of the linear predictor: (m, d), (m, 3) -> (m, d)."""
        return Z @ self.A.T + U @ self.B.T + self.b

    def step_state(self, Z, U):
        """one step in the model's mode -> the next lifted vector (relift: re-lifted from the predicted state, the load and the delayed input exact)."""
        Zn = self.step(Z, U)
        if self.mode == "lifted":
            return Zn
        X = Zn[:, :self.spec.nx].copy()
        X[:, LOAD] = Z[:, LOAD]
        if self.spec.delay:
            X[:, -3:] = U
        return psi(self.spec, X)

    def rollout(self, X0, U):
        """X0 (m, nx) initial states, U (m, H, 3) inputs (the input of step h is U[:, h]) -> predicted states (m, H, nx) (the state after each step)."""
        Z = psi(self.spec, X0)
        out = []
        for h in range(U.shape[1]):
            Z = self.step_state(Z, U[:, h])
            out.append(Z[:, :self.spec.nx])
        return np.stack(out, 1)

    def save(self, path):
        np.savez(path, version=VERSION, spec=np.array([self.spec.prod, self.spec.quad, self.spec.mv, self.spec.rbf, self.spec.wheel, self.spec.delay]), lead=self.lead, lam=self.lam, A=self.A, B=self.B,
                 b=self.b, mode=self.mode, n_fit=self.n_fit)

    @staticmethod
    def load(path):
        d = np.load(path, allow_pickle=False)
        return KoopmanModel(LiftSpec(*[bool(x) for x in d["spec"]]), int(d["lead"]), float(d["lam"]), d["A"], d["B"], d["b"], str(d["mode"]), int(d["n_fit"]))


def transitions(ser_list, spec: LiftSpec, lead: int):
    """-> Z (m, d) at row k, Zn (m, d) at row k+1, U (m, 3) = cmd[k+lead], over the rows k >= 1 of every series with k+1 and k+lead inside the series."""
    Zs, Zn, Us = [], [], []
    for s in ser_list:
        n = s["n"]
        k = np.arange(1, n - 1)
        k = k[k + lead <= n - 1]
        if len(k) == 0:
            continue
        P = psi(spec, state_matrix(s, spec, lead))
        Zs.append(P[k])
        Zn.append(P[k + 1])
        Us.append(s["cmd"][k + lead])
    return np.concatenate(Zs), np.concatenate(Zn), np.concatenate(Us)


def fit_path(ser_list, spec: LiftSpec, lead: int, lams, mode="lifted") -> dict:
    """ridge EDMD with control on the series (TRAIN drives): {lam: KoopmanModel}.  Standardised regressors [z; u], penalty lam * n, intercept free; the load row is frozen to the identity."""
    Z, Zn, U = transitions(ser_list, spec, lead)
    R = np.concatenate([Z, U], 1)
    n, p = R.shape
    mu = R.mean(0)
    sd = R.std(0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    Rs = (R - mu) / sd
    ybar = Zn.mean(0)
    G = Rs.T @ Rs / n
    Cm = Rs.T @ (Zn - ybar) / n
    d = Z.shape[1]
    out = {}
    for lam in lams:
        W = np.linalg.solve(G + lam * np.eye(p), Cm) / sd[:, None]      # (p, d) in raw coordinates
        bb = ybar - mu @ W
        A, B = W[:d].T.copy(), W[d:].T.copy()
        A[LOAD], B[LOAD], bb[LOAD] = 0.0, 0.0, 0.0
        A[LOAD, LOAD] = 1.0
        out[float(lam)] = KoopmanModel(spec, lead, float(lam), A, B, bb, mode, n)
    return out


def fit(ser_list, spec: LiftSpec, lead: int, lam: float, mode="lifted") -> KoopmanModel:
    return fit_path(ser_list, spec, lead, [lam], mode)[float(lam)]


# ---- pose integration, windows, errors ----------------------------------------------------------------------------------------------------
def integrate_pose(p0, vb, dt=DT_S):
    """p0 (m, 3), body-frame velocities vb (m, H, 3) of the intervals -> poses (m, H, 3) after each interval (midpoint yaw, as series_from_trace inverts it)."""
    m, H, _ = vb.shape
    P = np.empty((m, H, 3))
    x, y, yaw = p0[:, 0].astype(float), p0[:, 1].astype(float), p0[:, 2].astype(float)
    for h in range(H):
        ym = yaw + 0.5 * vb[:, h, 2] * dt
        co, si = np.cos(ym), np.sin(ym)
        x = x + (co * vb[:, h, 0] - si * vb[:, h, 1]) * dt
        y = y + (si * vb[:, h, 0] + co * vb[:, h, 1]) * dt
        yaw = yaw + vb[:, h, 2] * dt
        P[:, h] = np.stack([x, y, yaw], 1)
    return P


def windows(ser, H: int, stride: int, lead: int) -> np.ndarray:
    """start rows k0 (>= 1) of the windows of H steps: rows k0 .. k0+H and the inputs cmd[k0+lead .. k0+H-1+lead] inside the series."""
    k = np.arange(1, ser["n"] - H, stride)
    return k[k + H - 1 + lead <= ser["n"] - 1]


def moving(ser, k0, H: int, lead: int) -> np.ndarray:
    """True where the command of the window is motion (any component above MOVE_EPS)."""
    mag = np.abs(ser["cmd"]).max(1)
    c = np.r_[0.0, np.cumsum(mag > MOVE_EPS)]
    lo, hi = k0 + lead, k0 + H + lead
    return (c[np.minimum(hi, ser["n"])] - c[lo]) > 0


def window_batch(ser, k0, H: int, lead: int):
    """-> p0 (m, 3), vb_true (m, 3) at k0, true pose after H steps (m, 3), U (m, H, 3)."""
    idx = k0[:, None] + lead + np.arange(H)[None, :]
    return ser["pose"][k0], ser["pose"][k0 + H], ser["cmd"][idx]


def pose_error(p_hat, p_true):
    """-> (|dxy| (m,), |dyaw| (m,), tube = |dxy| + RHO |dyaw|)."""
    dxy = np.linalg.norm(p_hat[:, :2] - p_true[:, :2], axis=1)
    dyaw = np.abs(wrap(p_hat[:, 2] - p_true[:, 2]))
    return dxy, dyaw, dxy + RHO_M * dyaw


def predict_pose(model: KoopmanModel, ser, k0, H: int):
    """Koopman open-loop pose after H steps from the row-k0 state with the logged commands -> (m, 3)."""
    X0 = state_matrix(ser, model.spec, model.lead)[k0]
    U = ser["cmd"][k0[:, None] + model.lead + np.arange(H)[None, :]]
    X = model.rollout(X0, U)
    return integrate_pose(ser["pose"][k0], X[:, :, :3])[:, -1]


def predict_pose_di(ser, k0, H: int, lead: int):
    """the base MPC's own prediction: the pose integrates the COMMANDED velocity (a double integrator whose velocity state is the command, controllers/base_mpc) -> (m, 3)."""
    U = ser["cmd"][k0[:, None] + lead + np.arange(H)[None, :]]
    return integrate_pose(ser["pose"][k0], U)[:, -1]
