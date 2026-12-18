"""backends/base_drift_model.py -- a data-driven drift model of the YOR base tracker (USER 2026-12-15 "regression first"): the tube deviation dev = |dxy| + RHO |dyaw| against the time reference, predicted from the
PLAN side only, with an upper bound by split conformal on held-out DRIVES.  Pure numpy (no physics): the drives are logged by data/base_drift_data.py (the per-step trace of robots/yor_base/drive.TRACE_COLS).

What it answers.  `DriftModel.envelope(part, geometry, load_kg)` is an object with the core/tube_error.EnvelopeError interface (e_of(v), v_allow(r), e_min, v_top, levels): the planner reads e(v) of a path
segment at the speed v it considers.  backends/tube_clearance.error_model returns it when the fitted file exists (core/results.base_drift_model_file), else the card envelope.

Features of one WINDOW of the reference (W_S long, stride STRIDE_S), all from the reference twist and the load mass, never from the measured pose:
    one, v (max |ref v_xy|), w (max |ref yaw rate|), dth (summed |change of the travel direction| / W: counts the jump across a stop), a (max |d ref v_xy / dt|), alpha (max |d ref yaw rate / dt|),
    m*v (load kg x v), track (1 = the whole-body tracker of an HPP part, 0 = the route follower), v^2.  dev_hat = beta . feature, beta >= 0 (NNLS).
The deviation is the RUN-TIME measure (drive.py tube): dev = |dxy| + RHO_run |dyaw| of the measured pose against the TIME reference (not the nearest planned pose), RHO_run = max(plan lever, geometry lever).
Query at speed v for a path segment with geometry (ypm = max yaw change per metre of travel, kdir = max travel-direction change per metre) and the plan's command box (v is the candidate xy speed; the box's yaw rate
w and the accelerations follow the planner's whole-box rule (_Lims.mult: the plan box limited to box_of(v)): v = v, w = min(v ypm, min(2v, YAW_CAP), w_box), dth = v kdir, a = min(v, a_box), alpha = min(min(2v, YAW_CAP), alpha_box).
The upper bound is dev_hat + q, q = the conformal quantile (COVERAGE) of the per-drive worst residual max_w (dev - dev_hat) over the calibration drives.
Split: sha256(drive id) mod 10: 0-5 train, 6-7 calibration, 8-9 test (by DRIVE, not by step).  Everything here is MEASURED in sim (truth pose), n and the tags are carried in the model file.
"""
from __future__ import annotations

import hashlib
import json
import math
import os

import numpy as np

from world_model.v2.core import base_box as BX
from world_model.v2.core import tube_error as TE
from world_model.v2.core.types import PlanRefused

VERSION = "base_drift_model/2"
FEATURES = ("one", "v", "w", "dth", "a", "alpha", "m_v", "track", "v2")
W_S = 1.0               # ASSUMED s: window length of the reference features
STRIDE_S = 0.5          # ASSUMED s: window stride
V_MOVE = 1e-3           # MODEL m/s: a reference speed above this is moving (travel direction defined)
COVERAGE = 0.95         # ASSUMED: the conformal coverage level (the max residual is reported next to it)
DEFAULT_BOX_CMD = BX.ROUTE_CMD     # MODEL: the box of a loaded drive (core/base_box.box_of(ROUTE_CMD)): the query default when the planner gives no box
V_GRID = tuple(round(0.005 * i, 6) for i in range(1, 21))      # the levels of the envelope: 5 mm/s .. 0.1 m/s (= BX.ROUTE_CMD, the cap of a loaded drive)
SPLIT_MOD = 10
SPLIT_TRAIN, SPLIT_CAL = 6, 8      # hash mod 10: < 6 train, < 8 calibration, else test
TRACE_COLS = ("t_s", "ref_x", "ref_y", "ref_yaw", "ref_vx", "ref_vy", "ref_wz", "x", "y", "yaw")       # the columns read (names as in robots/yor_base/drive.TRACE_COLS; the first ten)


def split_of(drive_id: str) -> str:
    """"train" | "cal" | "test" of a drive id (sha256 mod 10): the held-out split is by DRIVE."""
    h = int(hashlib.sha256(str(drive_id).encode()).hexdigest(), 16) % SPLIT_MOD
    return "train" if h < SPLIT_TRAIN else "cal" if h < SPLIT_CAL else "test"


def _wrap(a):
    return (np.asarray(a, float) + np.pi) % (2 * np.pi) - np.pi


def columns(trace) -> dict:
    """{name: (n,) array} of a run record's trace dict (cols, rows)."""
    rows = np.asarray(trace["rows"], float).reshape(-1, len(trace["cols"]))
    return {c: rows[:, i] for i, c in enumerate(trace["cols"])}


def deviation(cols, rho) -> np.ndarray:
    """dev(t) = |dxy| + rho |wrap(dyaw)| of the measured pivot-centre pose against the reference (NaN where the reference is NaN)."""
    return np.hypot(cols["x"] - cols["ref_x"], cols["y"] - cols["ref_y"]) + float(rho) * np.abs(_wrap(cols["yaw"] - cols["ref_yaw"]))


def spatial_deviation(cols, rho) -> dict:
    """the spatial / path metric of the card (the run-time check against the nearest planned pose, USER 12-15 "Both"): per row, against the reference pose NEAREST to the measured pose (the reference samples of the whole drive are the planned poses):
       nn   = min_k (|dxy_k| + rho |dyaw_k|)                     (nearest in the combined measure; <= the time-synced deviation at every row)
       lat  = |component of dxy_k* perpendicular to the path tangent| + rho |dyaw_k*|,   k* = the reference sample nearest in xy (the card's lat: perpendicular to the route) 
       end_off = |xy| distance of the last row to the last reference pose [m].
    -> dict(nn (n,), lat (n,), end_off).  NaN rows (no reference) stay NaN."""
    rx, ry, ryaw = (np.asarray(cols[k], float) for k in ("ref_x", "ref_y", "ref_yaw"))
    x, y, yaw = (np.asarray(cols[k], float) for k in ("x", "y", "yaw"))
    ok = np.isfinite(rx) & np.isfinite(ry) & np.isfinite(ryaw)
    n = len(x)
    nn, lat = np.full(n, np.nan), np.full(n, np.nan)
    if ok.sum() < 2:
        return dict(nn=nn, lat=lat, end_off=float("nan"))
    RX, RY, RYAW = rx[ok], ry[ok], ryaw[ok]
    tx, ty = np.gradient(RX), np.gradient(RY)
    tn = np.hypot(tx, ty)
    for i in np.where(np.isfinite(x) & np.isfinite(y) & np.isfinite(yaw))[0]:
        dx, dy = x[i] - RX, y[i] - RY
        d = np.hypot(dx, dy)
        dyaw = np.abs(_wrap(yaw[i] - RYAW))
        nn[i] = float(np.min(d + float(rho) * dyaw))
        k = int(np.argmin(d))
        perp = d[k] if tn[k] < 1e-9 else abs(dx[k] * ty[k] - dy[k] * tx[k]) / tn[k]
        lat[i] = float(perp + float(rho) * dyaw[k])
    last = np.where(ok)[0][-1]
    return dict(nn=nn, lat=lat, end_off=float(np.hypot(x[last] - rx[last], y[last] - ry[last])))


def feature_vector(v, w, dth, a, alpha, load_kg, track) -> np.ndarray:
    v, w, dth, a, alpha = np.broadcast_arrays(*(np.asarray(x, float) for x in (v, w, dth, a, alpha)))
    return np.stack([np.ones_like(v), v, w, dth, a, alpha, float(load_kg) * v, float(track) * np.ones_like(v), v * v], axis=-1)


def reference_windows(cols, load_kg, track, w_s=W_S, stride_s=STRIDE_S):
    """-> (features (n, 8), t0 (n,), index slices): the window features of a trace's REFERENCE (plan side only).  Windows without any reference motion are dropped."""
    t = cols["t_s"]
    vx, vy, wz = cols["ref_vx"], cols["ref_vy"], cols["ref_wz"]
    ok = np.isfinite(vx) & np.isfinite(vy) & np.isfinite(wz) & np.isfinite(cols["ref_x"])
    if ok.sum() < 3:
        return np.zeros((0, len(FEATURES))), np.zeros(0), []
    sp = np.hypot(vx, vy)
    acc, ang = np.zeros_like(sp), np.zeros_like(sp)
    dt = np.where(np.diff(t) > 0, np.diff(t), np.inf)
    acc[1:] = np.where(ok[1:] & ok[:-1], np.hypot(np.diff(vx), np.diff(vy)) / dt, 0.0)
    ang[1:] = np.where(ok[1:] & ok[:-1], np.abs(np.diff(wz)) / dt, 0.0)
    X, T0, S = [], [], []
    for t0 in np.arange(t[0], t[-1] - 1e-9, stride_s):
        i0, i1 = np.searchsorted(t, t0, "left"), np.searchsorted(t, t0 + w_s, "left")
        if i1 - i0 < 3 or not ok[i0:i1].any():
            continue
        s = slice(i0, i1)
        m = ok[s] & (sp[s] > V_MOVE)
        v = float(np.nanmax(np.where(ok[s], sp[s], 0.0)))
        w = float(np.nanmax(np.where(ok[s], np.abs(wz[s]), 0.0)))
        if v < V_MOVE and w < V_MOVE:
            continue
        th = np.arctan2(vy[s][m], vx[s][m])
        dth = float(np.abs(_wrap(np.diff(th))).sum() / w_s) if m.sum() > 1 else 0.0
        a = float(np.nanmax(np.where(ok[s], acc[s], 0.0)))
        al = float(np.nanmax(np.where(ok[s], ang[s], 0.0)))
        X.append(feature_vector(v, w, dth, a, al, load_kg, track))
        T0.append(t0)
        S.append(s)
    return (np.array(X) if X else np.zeros((0, len(FEATURES)))), np.array(T0), S


def drive_windows(trace, load_kg, track, rho):
    """-> (X (n, 8), y (n,)): window features and the max deviation inside each window of one logged drive (windows with no valid deviation dropped)."""
    cols = columns(trace)
    X, _, S = reference_windows(cols, load_kg, track)
    dev = deviation(cols, rho)
    y = np.array([np.nanmax(dev[s]) if np.isfinite(dev[s]).any() else np.nan for s in S])
    k = np.isfinite(y)
    return X[k], y[k]


def nnls(X, y):
    from scipy.optimize import nnls as _nnls
    return _nnls(np.asarray(X, float), np.asarray(y, float))[0]


def conformal_quantile(scores, coverage=COVERAGE):
    """split-conformal quantile: the ceil((n+1) coverage)-th smallest score; (value, attained) with attained False when that rank exceeds n (the max is returned: the coverage level is NOT reached)."""
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    if n == 0:
        return float("nan"), False
    k = math.ceil((n + 1) * coverage)
    return float(s[min(k, n) - 1]), k <= n


def fit(drives, coverage=COVERAGE, meta=None, train_only=()) -> dict:
    """drives = {drive_id: (X, y)} (drive_windows output).  Fit beta on the TRAIN drives (NNLS), the conformal q on the CAL drives (per-drive worst residual), report the TEST drives.  -> the model dict (JSON-able).
    train_only = drive ids that always go to the train part whatever their hash (e.g. other regimes' drives that must not calibrate or test the bound)."""
    parts = {"train": [], "cal": [], "test": []}
    for k, (X, y) in sorted(drives.items()):
        if len(y):
            parts["train" if k in train_only else split_of(k)].append((k, X, y))
    if not parts["train"] or not parts["cal"]:
        raise ValueError(f"fit: need train and cal drives, have {len(parts['train'])} / {len(parts['cal'])}")
    Xtr = np.concatenate([p[1] for p in parts["train"]])
    ytr = np.concatenate([p[2] for p in parts["train"]])
    beta = nnls(Xtr, ytr)
    worst = lambda grp: np.array([float(np.max(y - X @ beta)) for _, X, y in grp])
    wc, wt = worst(parts["cal"]), worst(parts["test"])
    q, attained = conformal_quantile(wc, coverage)
    q = max(q, 0.0)
    rep = dict(n_windows_train=int(len(ytr)), train_rmse_m=float(np.sqrt(np.mean((Xtr @ beta - ytr) ** 2))))
    if parts["test"]:
        cover = [bool(np.max(y - X @ beta) <= q) for _, X, y in parts["test"]]
        rep.update(n_test=len(cover), test_coverage=float(np.mean(cover)), test_worst_resid_max_m=float(wt.max()), test_worst_resid_p95_m=float(np.quantile(wt, 0.95)),
                   test_bound_over_dev_p50=float(np.median([np.max(X @ beta + q) / max(np.max(y), 1e-9) for _, X, y in parts["test"]])))
    return dict(version=VERSION, features=list(FEATURES), beta=[float(b) for b in beta], q_m=q, coverage=float(coverage), coverage_attained=bool(attained), cal_resid_max_m=float(wc.max()),
                n_train=len(parts["train"]), n_cal=len(parts["cal"]), n_test=len(parts["test"]), report=rep,
                constants=dict(W_S=W_S, STRIDE_S=STRIDE_S, V_MOVE=V_MOVE, DEFAULT_BOX_CMD=DEFAULT_BOX_CMD, SPLIT=f"sha256 mod {SPLIT_MOD}: <{SPLIT_TRAIN} train, <{SPLIT_CAL} cal"),
                tags=dict(data="MEASURED in sim: truth pose, drive trace of data/base_drift_data.py", window_len_stride="ASSUMED", coverage="ASSUMED", query_box="MODEL core/base_box.box_of(ROUTE_CMD) unless the planner gives the box", bound="sampled: split conformal over drives, exchangeability across the designed drives is ASSUMED"),
                **(meta or {}))


def path_geometry(base_xyyaw, s_geom=0.1) -> dict:
    """geometry of a planned base path (N, 3: x, y, yaw) for the query: ypm = max |yaw change| per metre of travel and kdir = max |travel-direction change| per metre, over arc-length windows of s_geom metres
    (ASSUMED = the distance covered in W_S at the top speed 0.1).  A window with no travel has ypm = inf (a turn in place: the query uses the box yaw rate)."""
    P = np.asarray(base_xyyaw, float)
    if len(P) < 2:
        return dict(ypm=0.0, kdir=0.0)
    ds = np.hypot(np.diff(P[:, 0]), np.diff(P[:, 1]))
    s = np.concatenate([[0.0], np.cumsum(ds)])
    yaw = np.unwrap(P[:, 2])
    mv = ds > 1e-6
    hd = np.unwrap(np.arctan2(np.diff(P[:, 1])[mv], np.diff(P[:, 0])[mv])) if mv.any() else np.zeros(0)
    ypm = kdir = 0.0
    for i in range(len(P)):
        j = int(np.searchsorted(s, s[i] + s_geom, "left"))
        j = min(j, len(P) - 1)
        L = s[j] - s[i]
        dy = abs(yaw[j] - yaw[i])
        ypm = max(ypm, dy / L if L > 1e-6 else (math.inf if dy > 1e-6 else 0.0))
    if len(hd) > 1:
        sm = np.cumsum(ds[mv])
        for i in range(len(hd)):
            j = min(int(np.searchsorted(sm, sm[i] + s_geom, "left")), len(hd) - 1)
            L = sm[j] - sm[i]
            if L > 1e-6:
                kdir = max(kdir, abs(hd[j] - hd[i]) / L)
    return dict(ypm=float(ypm), kdir=float(kdir))


class DriftEnvelope(TE.EnvelopeError):
    """the EnvelopeError interface over the regression's upper bound on the V_GRID levels (monotone by accumulate)."""

    def __init__(self, model, geometry, load_kg, track, box=None, note=""):
        v = np.array(model.v_grid, float)
        b = BX.box_of(DEFAULT_BOX_CMD) if box is None else BX.from_dict(box)
        # the planner's whole-box rule (planners/hpp_plan._Lims.mult): at the allowed level x the yaw rate / accelerations are those of the plan box limited to box_of(x): a <= x, w <= min(2x, YAW_CAP), alpha <= min(2x, YAW_CAP)
        cap = np.minimum(2.0 * v, BX.YAW_CAP)
        w = np.minimum(np.minimum(v * float(geometry["ypm"]), cap), float(b.w))
        dth = v * float(geometry["kdir"])
        X = feature_vector(v, w, dth, np.minimum(v, float(b.a)), np.minimum(cap, float(b.alpha)), load_kg, track)
        e = np.maximum(X @ model.beta + model.q_m, 0.0)
        super().__init__(list(zip(v.tolist(), e.tolist())))
        self.geometry, self.load_kg, self.track, self.note, self.version = dict(geometry), float(load_kg), bool(track), note, model.version
        self.box = BX.as_dict(b)


class DriftModel:
    def __init__(self, d: dict):
        if d.get("version") != VERSION or list(d.get("features", [])) != list(FEATURES):
            raise PlanRefused(f"base drift model: version / features {d.get('version')} do not match {VERSION}", reason="missing_card")
        self.d, self.version, self.beta, self.q_m = d, d["version"], np.array(d["beta"], float), float(d["q_m"])
        self.v_grid = tuple(d.get("v_grid", V_GRID))
        self.tasks, self.parts = tuple(d.get("tasks", ())), tuple(d.get("parts", ("P1", "P2", "P3")))
        self.load_max_kg = float(d.get("load_max_kg", 0.0))

    def covers(self, task, part) -> bool:
        return task in self.tasks and part in self.parts

    def envelope(self, part, geometry=None, load_kg=None, box=None) -> DriftEnvelope:
        """geometry None = the worst geometry of the training data (self.d["geometry_max"]); load_kg None = the largest trained load (conservative); box = the plan's command box (core/base_box dict / CommandBox:
        the plan box the yaw rate / accelerations are limited by, as planners/hpp_plan._Lims scales them with the level v), None = box_of(ROUTE_CMD)."""
        g = geometry if geometry is not None else self.d["geometry_max"]
        return DriftEnvelope(self, g, self.load_max_kg if load_kg is None else float(load_kg), True, box, note="geometry=" + ("given" if geometry is not None else "training max"))


def save(model: dict, path) -> None:
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(model, f, indent=1)
    os.replace(tmp, path)


def load(path) -> DriftModel:
    with open(path) as f:
        return DriftModel(json.load(f))
