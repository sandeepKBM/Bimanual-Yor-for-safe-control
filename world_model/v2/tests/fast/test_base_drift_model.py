"""Base-drift regression (USER 2026-12-15 "regression first"): features from the plan side only, monotone in v, split conformal on synthetic data, the one swap point (tube_clearance.error_model).  Pure numpy."""
import json

import numpy as np
import pytest

from world_model.v2.backends import base_drift_model as DM
from world_model.v2.backends import tube_clearance as TC
from world_model.v2.core import tube_error as TE
from world_model.v2.robots.yor_base import drive as DR


def _trace(vmax=0.1, T=12.0, dt=0.025, turn=False, lag=0.01, load=2.5, seed=0):
    """a synthetic drive: trapezoid reference along x (or a turn in place), measured = reference delayed by `lag` s plus noise; the TRACE_COLS layout of drive.TRACE_COLS."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, T, dt)
    a = vmax                                                       # box_of: a = v
    v = np.minimum(np.minimum(a * t, vmax), np.maximum(a * (T - 2.0 - t), 0.0))
    s = np.cumsum(v) * dt
    n = len(t)
    z = np.zeros(n)
    sl = np.interp(t - lag, t, s)
    cols = {c: z.copy() for c in DR.TRACE_COLS}
    cols["t_s"] = t
    if turn:
        cols["ref_yaw"], cols["ref_wz"] = s, v
        cols["yaw"] = sl + rng.normal(0, 1e-4, n)
    else:
        cols["ref_x"], cols["ref_vx"] = s, v
        cols["x"] = sl + rng.normal(0, 1e-4, n)
    cols["load_kg"] = z + load
    return dict(cols=list(DR.TRACE_COLS), rows=np.stack([cols[c] for c in DR.TRACE_COLS], 1).tolist())


def test_features_use_only_the_reference_and_the_load():
    tr = _trace()
    c = DM.columns(tr)
    X, t0, S = DM.reference_windows(c, 2.5, 0)
    assert X.shape[1] == len(DM.FEATURES) and len(X) == len(t0) == len(S) and len(X) > 10
    i = {k: n for n, k in enumerate(DM.FEATURES)}
    assert X[:, i["v"]].max() == pytest.approx(0.1, rel=1e-3)
    assert X[:, i["a"]].max() == pytest.approx(0.1, rel=0.1)                     # the ramp: a = v = 0.1 m/s^2
    assert X[:, i["alpha"]].max() == 0.0                                           # no yaw motion
    assert X[:, i["dth"]].max() == pytest.approx(0.0, abs=1e-9)                  # a straight line: the travel direction never changes
    assert np.allclose(X[:, i["m_v"]], 2.5 * X[:, i["v"]]) and np.all(X[:, i["track"]] == 0)
    tr2 = json.loads(json.dumps(tr))                                             # changing the MEASURED pose must not change a single feature
    r = np.asarray(tr2["rows"])
    r[:, DR.TRACE_COLS.index("x")] += 5.0
    X2, _, _ = DM.reference_windows(DM.columns(dict(tr2, rows=r.tolist())), 2.5, 0)
    assert np.array_equal(X, X2)
    tt = _trace(turn=True)
    Xt, _, _ = DM.reference_windows(DM.columns(tt), 0.0, 0)
    assert Xt[:, i["w"]].max() == pytest.approx(0.1, rel=1e-3) and Xt[:, i["v"]].max() == 0.0
    assert Xt[:, i["alpha"]].max() == pytest.approx(0.1, rel=0.1)                  # the yaw ramp: alpha = w = 0.1 rad/s^2


def test_direction_change_across_a_stop_is_counted():
    t = np.arange(0, 6, 0.025)
    cols = {c: np.zeros(len(t)) for c in DR.TRACE_COLS}
    cols["t_s"] = t
    cols["ref_vx"] = np.where(t < 2.5, 0.1, 0.0)                                  # +x, rest, then +y
    cols["ref_vy"] = np.where(t > 2.8, 0.1, 0.0)
    X, _, _ = DM.reference_windows(cols, 0.0, 0)
    assert X[:, DM.FEATURES.index("dth")].max() == pytest.approx(np.pi / 2 / DM.W_S, rel=1e-6)


def test_deviation_measure_is_dxy_plus_rho_dyaw():
    c = {k: np.zeros(3) for k in DR.TRACE_COLS}
    c["x"], c["yaw"] = np.array([0.03, 0.0, 0.0]), np.array([0.0, 0.1, 2 * np.pi + 0.1])      # yaw wrapped
    d = DM.deviation(c, 0.6)
    assert d == pytest.approx([0.03, 0.06, 0.06])


def test_envelope_is_monotone_in_v_and_has_the_swap_interface():
    beta = np.array([0.001, 0.2, 0.05, 0.03, 0.1, 0.04, 0.002, 0.004, 0.5])
    model = DM.DriftModel(dict(version=DM.VERSION, features=list(DM.FEATURES), beta=beta.tolist(), q_m=0.005, tasks=["box_stand"], load_max_kg=4.5, geometry_max=dict(ypm=3.0, kdir=1.0)))
    env = model.envelope("P2")
    assert isinstance(env, TE.EnvelopeError)
    v = np.array(DM.V_GRID)
    e = env.e_of(v)
    assert np.all(np.diff(e) >= -1e-15) and env.v_top == pytest.approx(0.1) and env.e_min == pytest.approx(e[0])
    r = np.linspace(env.e_min, e[-1] * 1.2, 30)
    va = env.v_allow(r)
    assert np.all(np.diff(va) >= 0) and np.all(env.e_of(va) <= r + 1e-12) and np.isnan(env.v_allow([env.e_min * 0.5])[0])
    assert np.isinf(env.e_of(0.2))
    flat = model.envelope("P2", dict(ypm=0.0, kdir=0.0), 0.0)                     # a straight, empty drive is never worse than the worst geometry with the full load
    assert np.all(flat.e_of(v) <= env.e_of(v) + 1e-12)
    big, small = model.envelope("P2", box=dict(v=0.1, a=0.2, w=0.4, alpha=0.8)), model.envelope("P2", box=dict(v=0.1, a=0.025, w=0.05, alpha=0.1))     # the plan's yaw rate / accelerations stay at the box
    assert np.all(big.e_of(v) >= small.e_of(v)) and big.e_of(0.1) > small.e_of(0.1) and big.box["alpha"] == 0.8
    one = DM.DriftModel(dict(version=DM.VERSION, features=list(DM.FEATURES), beta=[0, 0, 0, 0, 1, 0, 0, 0, 0], q_m=0.0, tasks=["box_stand"], load_max_kg=0.0, geometry_max=dict(ypm=0.0, kdir=0.0)))
    e = one.envelope("P2", box=dict(v=0.1, a=0.05, w=0.2, alpha=0.2))                 # only the xy-acceleration feature: the whole-box rule a(v) = min(v, a_box)
    assert e.e_of(0.025) == pytest.approx(0.025) and e.e_of(0.1) == pytest.approx(0.05)
    heavy, light = model.envelope("P2", dict(ypm=0.5, kdir=0.1), 4.5), model.envelope("P2", dict(ypm=0.5, kdir=0.1), 0.5)
    assert np.all(heavy.e_of(v) >= light.e_of(v))
    assert model.covers("box_stand", "P2") and not model.covers("box_shelf", "P2") and not model.covers("box_stand", "G0")


def test_conformal_quantile_and_coverage_on_synthetic_data():
    q, ok = DM.conformal_quantile(np.arange(1, 20), 0.95)                          # n = 19: rank ceil(20 * 0.95) = 19 = n -> attained, the max
    assert q == 19 and ok
    q, ok = DM.conformal_quantile(np.arange(1, 11), 0.95)                          # n = 10: rank 11 > n: the max is returned and the level is NOT attained
    assert q == 10 and not ok
    assert np.isnan(DM.conformal_quantile([], 0.9)[0])
    rng = np.random.default_rng(1)
    hits, trials = 0, 400
    for k in range(trials):                                                        # exchangeable scores: a fresh score is <= the quantile with prob >= coverage
        s = rng.normal(size=50)
        qk, _ = DM.conformal_quantile(s, 0.9)
        hits += rng.normal() <= qk
    assert hits / trials >= 0.9 - 0.04


def test_fit_recovers_a_linear_law_and_the_bound_covers_held_out_drives():
    rng = np.random.default_rng(3)
    beta = np.array([0.002, 0.15, 0.04, 0.02, 0.05, 0.03, 0.001, 0.003, 0.0])
    drives = {}
    for k in range(400):
        n = int(rng.integers(8, 20))
        X = DM.feature_vector(rng.uniform(0.01, 0.1, n), rng.uniform(0, 0.2, n), rng.uniform(0, 0.5, n), rng.uniform(0, 0.1, n), rng.uniform(0, 0.4, n), rng.uniform(0, 4.5), float(rng.integers(0, 2)))
        drives[f"d{k}"] = (X, np.maximum(X @ beta + rng.normal(0, 0.002, n), 0.0))
    m = DM.fit(drives, 0.95)
    assert m["n_train"] > 150 and m["n_cal"] > 50 and m["n_test"] > 50 and m["coverage_attained"]
    assert np.all(np.array(m["beta"]) >= 0)
    assert m["report"]["test_coverage"] >= 0.9                                      # held-out drives: per-drive worst residual below q at about the coverage level
    assert m["cal_resid_max_m"] >= m["q_m"] - 1e-12
    assert DM.split_of("d1") == DM.split_of("d1") and {DM.split_of(f"x{i}") for i in range(200)} == {"train", "cal", "test"}


def test_path_geometry():
    s = np.linspace(0, 1, 50)
    line = np.stack([s, 0 * s, 0 * s], 1)
    assert DM.path_geometry(line) == pytest.approx(dict(ypm=0.0, kdir=0.0))
    th = np.linspace(0, np.pi / 2, 100)
    arc = np.stack([np.sin(th), 1 - np.cos(th), th], 1)                              # a unit-radius arc, yaw follows the tangent
    g = DM.path_geometry(arc)
    assert g["ypm"] == pytest.approx(1.0, rel=0.1) and g["kdir"] == pytest.approx(1.0, rel=0.1)
    spin = np.stack([0 * s, 0 * s, s], 1)                                            # a turn in place: yaw changes with no travel
    assert DM.path_geometry(spin)["ypm"] == np.inf


def test_error_model_swap_point(tmp_path, monkeypatch):
    from world_model.v2.core import results as RES
    card = TE.EnvelopeError([(0.1, 0.0355)])
    monkeypatch.setattr(TC, "levels", lambda task, part, card_path=None, rho=None: [(0.1, 0.0355)])
    monkeypatch.setattr(RES, "base_drift_model_file", lambda: str(tmp_path / "MODEL.json"))
    assert TC.error_model("box_stand", "P2").levels == card.levels                  # no fitted file: the card envelope
    beta = [0.001, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    mj = dict(version=DM.VERSION, features=list(DM.FEATURES), beta=beta, q_m=0.0, tasks=["box_stand"], parts=["P1", "P2", "P3"], load_max_kg=4.5, geometry_max=dict(ypm=1.0, kdir=0.1))
    DM.save(mj, str(tmp_path / "MODEL.json"))
    assert TC.error_model("box_stand", "P2").levels == card.levels                  # the file EXISTS but the config does not name it: the card (USER 2026-12-15, a results file never switches the model)
    from world_model.v2.core import config as CFG
    with CFG.override(tube_error_model="regression"):
        e = TC.error_model("box_stand", "P2")
    assert isinstance(e, DM.DriftEnvelope) and e.e_of(0.1) == pytest.approx(0.001 + 0.02)
    with CFG.override(tube_error_model="regression"):
        assert TC.error_model("box_stand", "P2", path_xyyaw=np.stack([np.linspace(0, 1, 20), 0 * np.linspace(0, 1, 20), 0 * np.linspace(0, 1, 20)], 1)).geometry["ypm"] == 0.0
        assert TC.error_model("box_stand", "P2", card_path="/x").levels == card.levels       # a given card path forces the card
        assert TC.error_model("box_stand", "G0").levels == card.levels                       # G0 is outside the trained part kinds
        assert TC.error_model("box_shelf", "P2").levels == card.levels                       # a task the model does not cover
        (tmp_path / "MODEL.json").write_text("{not json")
        assert TC.error_model("box_stand", "P2").levels == card.levels                       # an unreadable file is not used: the card answers


def test_trace_columns_are_the_ones_the_model_reads():
    assert list(DM.TRACE_COLS) == list(DR.TRACE_COLS[:len(DM.TRACE_COLS)])


def test_route_follower_reference_is_logged():
    """the route follower's time reference (MPCFollower.ref_now) matches the trapezoid it follows, at the start and the end of a line and a turn."""
    from world_model.v2.controllers import base_mpc as M
    from world_model.v2.core import base_box as BX
    f = object.__new__(M.MPCFollower)
    f.kind, f.p0, f.dir = None, np.array([1.0, 2.0, 0.5]), np.array([np.cos(0.5), np.sin(0.5)])
    assert f.ref_now() is None
    f.kind, f.T, f.t = "line", *BX.trap(0.4, 0.1, 0.1)
    f.f = BX.trap(0.4, 0.1, 0.1)[1]
    (p0, v0), (p1, v1) = f.ref_now(0.0), f.ref_now(1e9)
    assert p0 == pytest.approx([1.0, 2.0, 0.5]) and v0 == pytest.approx([0.0, 0.0, 0.0])
    assert p1[:2] == pytest.approx(np.array([1.0, 2.0]) + 0.4 * f.dir) and v1 == pytest.approx([0, 0, 0], abs=1e-9)
    f.kind, f.T = "turn", BX.trap(1.0, 0.2, 0.2)[0]
    f.f = BX.trap(1.0, 0.2, 0.2)[1]
    assert f.ref_now(1e9)[0] == pytest.approx([1.0, 2.0, 1.5])


def test_data_design_decouples_the_box_and_labels_stops():
    from world_model.v2.data import base_drift_data as D
    J = D.all_jobs()
    assert len({j["drive_id"] for j in J}) == len(J)                                  # unique ids (the resume key)
    B = np.array([[j["box"][k] for k in ("v", "a", "w", "alpha")] for j in J if j["design"] == "decoupled"])
    C = np.corrcoef(B.T)
    assert np.abs(C - np.eye(4)).max() < 0.25                                          # the drawn box columns are not tied to each other
    assert all(j["box"]["v"] == j["cmd"] for j in J) and len(D.smoke_jobs()) == 5
    assert D.labels_of(["base_tube_exit", "claw_payload"]) == dict(flags=["base_tube_exit", "claw_payload"], stopped=True)
    assert D.labels_of(["claw_payload"])["stopped"] is False and D.labels_of(None)["flags"] == []
    from world_model.v2.core import base_box as BX
    with D._box_patch(dict(v=0.1, a=0.025, w=0.4, alpha=0.8)):
        b = BX.box_of(0.7)
        assert (b.v, b.a, b.w, b.alpha) == (0.1, 0.025, 0.4, 0.8)
    assert BX.box_of(0.7).v == 0.7                                                     # restored


def test_fit_train_only_ids_never_calibrate_or_test():
    rng = np.random.default_rng(3)
    ids = [f"d{i}" for i in range(200)]
    drives = {}
    for k in ids:
        X = np.column_stack([np.ones(30), rng.uniform(0, 0.1, 30), np.zeros((30, len(DM.FEATURES) - 2))])
        drives[k] = (X, 0.01 + 0.5 * X[:, 1] + rng.normal(0, 0.002, 30))
    m = DM.fit(drives, 0.9, train_only=set(ids[:100]))
    base = DM.fit({k: drives[k] for k in ids[100:]}, 0.9)
    assert m["n_cal"] == base["n_cal"] and m["n_test"] == base["n_test"] and m["n_train"] == base["n_train"] + 100


def test_tubeon_jobs_are_tube_on_inside_the_prior_with_one_plan_each(tmp_path, monkeypatch):
    from world_model.v2.core import tasks as TK
    from world_model.v2.data import base_drift_tubeon as TU
    lo, hi = TK.prior_box("box_stand")
    assert all(lo <= kg <= hi for kg in TU.KG_LEVELS)
    for lbl, w, nom in (("n0", 0, 1), ("w1", 1, 0)):
        d = tmp_path / f"box_stand_w{w:02d}_clean"
        d.mkdir()
        (d / "solution.json").write_text(json.dumps({"parts": {k: {} for k in ("G0", "G1", "G2", "P1", "P2", "P3")}}))
    monkeypatch.setattr(TU.RES, "BASE_DRIFT_TUBEON_PLAN_SETS", {TU.PLAN_SET: ((str(tmp_path), False),)})
    J = TU.jobs()
    assert len(J) == 2 * len(TU.KG_LEVELS) * len(TU.BD.SPEEDS) and all(j["tube"] == 1 and j["src"] == "track" for j in J) and len({j["drive_id"] for j in J}) == len(J)


def test_spatial_deviation_is_zero_on_the_path_and_never_above_the_time_synced_one():
    t = np.arange(0, 10, 0.05)
    cols = dict(t_s=t, ref_x=0.1 * t, ref_y=np.zeros_like(t), ref_yaw=np.zeros_like(t), x=0.1 * (t - 1.0), y=np.zeros_like(t), yaw=np.zeros_like(t))       # 1 s behind on the path
    cols["x"] = 0.1 * np.clip(t - 1.0, 0, None)
    sp, dv = DM.spatial_deviation(cols, 0.6), DM.deviation(cols, 0.6)
    assert np.nanmax(sp["nn"]) < 1e-9 and np.nanmax(sp["lat"]) < 1e-9 and dv.max() > 0.09          # on the path: spatial 0, time-synced 0.1 m
    cols["y"] = np.full_like(t, 0.02)
    sp2 = DM.spatial_deviation(cols, 0.6)
    assert abs(np.nanmax(sp2["lat"]) - 0.02) < 1e-9 and np.all(sp2["nn"][np.isfinite(sp2["nn"])] <= DM.deviation(cols, 0.6)[np.isfinite(sp2["nn"])] + 1e-12)
