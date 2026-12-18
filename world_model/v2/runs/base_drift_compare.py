"""runs/base_drift_compare.py -- refit the base drift bound on the tube-ON tracked drives and compare two predictors at the same coverage (USER 2026-12-15 "Fix the model first").

Data: the tube-on carry drives of data/base_drift_tubeon.py (folder core/results.BASE_DRIFT_TUBEON_DIR), split by DRIVE (sha256(drive_id) mod 10: train 0-5, cal 6-7, test 8-9); the tube-off drives of
data/base_drift_data.py (folder core/results.BASE_DRIFT_DIR) only ever go to TRAIN, so the conformal calibration and the test are tube-on TRACKED drives only.
Predictors (the same cal / test drives, the same coverage COVERAGE):
  (a) the window regression (backends/base_drift_model): beta on the train windows, q = conformal quantile of the per-drive worst window residual.  Two trainings: `on` = tube-on train drives only,
      `all` = tube-on + tube-off train drives.  Two bounds from each: the window bound dev_hat(window) + q (what error_model wires) and the drive-max bound max(dev_hat) + q_max (q_max = the conformal
      quantile of max_t dev - max(dev_hat) over the cal drives), the one comparable with (b).
  (b) a Koopman closed-loop predictor (backends/base_koopman, model.npz of runs/koopman_eval, fitted on the tube-off train split: never on a tube-on drive): the existing BaseMPC tracks the drive's logged
      reference against the Koopman plant (runs/koopman_eval.closed_loop); predicted max deviation per drive = max over its base parts; q = conformal quantile of (measured max - predicted max) over the
      cal drives.
Guarantee type of both bounds: sampled (split conformal under exchangeability of the DESIGNED drives, ASSUMED); the test coverage is the check.  MEASURED in sim, truth pose.
Run: python -m world_model.v2.runs.base_drift_compare [--procs N] [--write] [--limit N]."""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from world_model.v2.backends import base_drift_model as DM
from world_model.v2.backends import base_koopman as K
from world_model.v2.core import results as RES

COVERAGE = DM.COVERAGE
KOOP_MODEL = RES.BASE_KOOPMAN_MODEL
CARD_E_MM = 46.7             # MEASURED: the card's tracking error at 0.1, loaded P2 (the number the coordinator compares with)


def _cq(res, coverage):
    q, att = DM.conformal_quantile(np.asarray(res, float), coverage)
    return max(float(q), 0.0), bool(att)


def _items(out, limit=None):
    """every ok drive of a folder -> [dict(id, split, parts={pn: (trace, load_kg, rho, track)}, meta)]."""
    items = []
    fs = sorted((Path(out) / "drives").glob("*.json"))
    for f in (fs[:limit] if limit else fs):
        d = json.loads(f.read_text())
        if d["meta"].get("status") != "ok":
            continue
        parts = {pn: (p["trace"], float(p["load_kg"]), float(p["rho_m"]), int(p["track"])) for pn, p in d["parts"].items() if p.get("trace")}
        if parts:
            items.append(dict(id=d["meta"]["drive_id"], split=DM.split_of(d["meta"]["drive_id"]), parts=parts, meta=d["meta"]))
    return items


def _windows(it):
    Xs, ys = [], []
    for pn, (tr, kg, rho, track) in it["parts"].items():
        X, y = DM.drive_windows(tr, kg, track, rho)
        if len(y):
            Xs.append(X)
            ys.append(y)
    return (np.concatenate(Xs), np.concatenate(ys)) if Xs else (np.zeros((0, len(DM.FEATURES))), np.zeros(0))


def regression(on_items, off_items, coverage, train_kinds):
    """-> dict of the fitted regression and its drive-level table on the tube-on cal / test drives.  train_kinds: "on" or "all"."""
    W_on = {it["id"]: _windows(it) for it in on_items}
    W_off = {it["id"]: _windows(it) for it in off_items} if train_kinds == "all" else {}
    drives = {k: v for k, v in {**W_off, **W_on}.items() if len(v[1])}
    m = DM.fit(drives, coverage, meta=dict(train=train_kinds), train_only=set(W_off))
    beta = np.array(m["beta"])
    rows = []
    for it in on_items:
        X, y = W_on[it["id"]]
        if not len(y):
            continue
        rows.append(dict(id=it["id"], split=it["split"], meas_max=float(y.max()), hat_max=float((X @ beta).max()), worst_resid=float((y - X @ beta).max())))
    cal = [r for r in rows if r["split"] == "cal"]
    q_max, att = _cq([r["meas_max"] - r["hat_max"] for r in cal], coverage)
    return m, rows, dict(q_max_m=q_max, q_max_attained=att)


def _koop_one(args):
    """one drive: predicted / measured max deviation per base part (the closed loop of runs/koopman_eval on the logged reference)."""
    it, model_path = args
    from world_model.v2.backends.base_koopman import KoopmanModel
    from world_model.v2.runs import koopman_eval as KE
    model = KoopmanModel.load(model_path)
    out = {}
    for pn, (tr, kg, rho, track) in it["parts"].items():
        ser = K.series_from_trace(tr, kg)
        if ser["n"] < 12:
            continue
        dk, _ = KE.closed_loop(ser, it["meta"]["box"], model, rho, "koopman")
        dm = KE.measured_dev(ser, rho)
        out[pn] = dict(pred_max=float(np.max(dk)), meas_max=float(np.max(dm)), pred_series_resid_max=float(np.max(dm - dk)))
    return it["id"], out


def koopman(on_items, coverage, procs):
    import multiprocessing as mp
    todo = [(it, KOOP_MODEL) for it in on_items if it["split"] in ("cal", "test")]
    if procs <= 1:
        res = dict(map(_koop_one, todo))
    else:
        with mp.get_context("fork").Pool(procs, maxtasksperchild=3) as pool:
            res = dict(pool.imap_unordered(_koop_one, todo))
    rows = []
    for it in on_items:
        r = res.get(it["id"])
        if not r:
            continue
        rows.append(dict(id=it["id"], split=it["split"], pred_max=max(v["pred_max"] for v in r.values()), meas_max=max(v["meas_max"] for v in r.values()), parts=r))
    cal = [r for r in rows if r["split"] == "cal"]
    q, att = _cq([r["meas_max"] - r["pred_max"] for r in cal], coverage)
    return rows, dict(q_m=q, attained=att)


def drive_table(rows, bound_of, name):
    """coverage and tightness of a drive-max bound on the cal and test drives: bound_of(row) -> bound [m]."""
    out = {}
    for sp in ("cal", "test"):
        R = [r for r in rows if r["split"] == sp]
        if not R:
            continue
        B = np.array([bound_of(r) for r in R])
        M = np.array([r["meas_max"] for r in R])
        out[sp] = dict(n=len(R), coverage=float(np.mean(M <= B)), bound_over_meas_p50=float(np.median(B / np.maximum(M, 1e-9))), bound_over_meas_p95=float(np.percentile(B / np.maximum(M, 1e-9), 95)),
                       bound_p50_mm=float(1e3 * np.median(B)), bound_p95_mm=float(1e3 * np.percentile(B, 95)), bound_max_mm=float(1e3 * B.max()), meas_p50_mm=float(1e3 * np.median(M)),
                       meas_p95_mm=float(1e3 * np.percentile(M, 95)), meas_max_mm=float(1e3 * M.max()), worst_miss_mm=float(1e3 * np.max(M - B)))
    return {name: out}


def p2_levels(on_items, model_reg, koop_rows, qk, world_label="n0", kg=2.5):
    """the bound at v = 0.025 .. 0.1 for the P2 plan of one world (the same plan, forced levels): measured P2 max deviation, the regression's e(v) of its envelope, the Koopman predicted max + q."""
    out = []
    for it in sorted(on_items, key=lambda i: i["meta"]["cmd"]):
        m = it["meta"]
        if f"-{world_label}-" not in it["id"] or float(m["contents_kg"]) != kg or "P2" not in it["parts"]:
            continue
        tr, load, rho, track = it["parts"]["P2"]
        X, y = DM.drive_windows(tr, load, track, rho)
        kr = next((r for r in koop_rows if r["id"] == it["id"]), None)
        out.append(dict(drive=it["id"], cmd=m["cmd"], meas_P2_max_mm=float(1e3 * y.max()) if len(y) else None, reg_window_bound_max_mm=float(1e3 * np.max(X @ np.array(model_reg["beta"]) + model_reg["q_m"])) if len(y) else None,
                        koopman_P2_pred_max_mm=None if kr is None or "P2" not in kr["parts"] else float(1e3 * kr["parts"]["P2"]["pred_max"]),
                        koopman_P2_bound_mm=None if kr is None or "P2" not in kr["parts"] else float(1e3 * (kr["parts"]["P2"]["pred_max"] + qk)), split=it["split"]))
    return out


def drive_metrics(it):
    """per drive: max over rows of each metric, for P2 and for all base parts, + path_off at the P2 end [m]:  time = |dxy| + rho |dyaw| at the clock's time (base_drift_model.deviation), nn / lat = the spatial metrics."""
    out = {}
    for scope, names in (("P2", ("P2",)), ("all", tuple(it["parts"]))):
        m = dict(time=0.0, nn=0.0, lat=0.0)
        for pn in names:
            if pn not in it["parts"]:
                continue
            tr, kg, rho, track = it["parts"][pn]
            c = DM.columns(tr)
            sp = DM.spatial_deviation(c, rho)
            for k, a in (("time", DM.deviation(c, rho)), ("nn", sp["nn"]), ("lat", sp["lat"])):
                if np.isfinite(a).any():
                    m[k] = max(m[k], float(np.nanmax(a)))
            if pn == "P2":
                out["end_off_P2"] = sp["end_off"]
        out[scope] = m
    return out


def metric_tables(on_items, coverage):
    """both metrics (time-synced and spatial) per speed level and pooled: n, p50 / p95 / max over the per-drive maxima [mm], the split-conformal bound on the cal drives (the (n+1)(coverage)-th smallest per-drive max, a marginal bound
    without a predictor) and its coverage on the test drives; against the card's CARD_E_MM."""
    rows = []
    for it in on_items:
        dm = drive_metrics(it)
        rows.append(dict(id=it["id"], split=it["split"], cmd=float(it["meta"]["cmd"]), kg=float(it["meta"]["contents_kg"]), **{f"{sc}_{k}": 1e3 * v for sc in ("P2", "all") for k, v in dm[sc].items()}, end_off_P2_mm=1e3 * dm.get("end_off_P2", float("nan"))))
    out = {}
    for scope in ("P2", "all"):
        for metric in ("time", "nn", "lat"):
            key = f"{scope}_{metric}"
            for lvl in [None] + sorted({r["cmd"] for r in rows}):
                R = [r for r in rows if lvl is None or abs(r["cmd"] - lvl) < 1e-9]
                v = np.array([r[key] for r in R])
                cal = np.array([r[key] for r in R if r["split"] == "cal"])
                te = np.array([r[key] for r in R if r["split"] == "test"])
                if not len(v):
                    continue
                q, att = DM.conformal_quantile(cal, coverage) if len(cal) else (float("nan"), False)
                out[f"{key}@{'all' if lvl is None else lvl:g}" if lvl is not None else f"{key}@pooled"] = dict(
                    n=len(v), p50_mm=float(np.percentile(v, 50)), p95_mm=float(np.percentile(v, 95)), max_mm=float(v.max()), n_cal=len(cal), conformal_bound_mm=float(q), bound_attained=bool(att), n_test=len(te),
                    test_coverage=float(np.mean(te <= q)) if len(te) and np.isfinite(q) else None, bound_over_card=float(q / CARD_E_MM) if np.isfinite(q) else None)
    end = np.array([r["end_off_P2_mm"] for r in rows if np.isfinite(r["end_off_P2_mm"])])
    out["path_off_end_P2"] = dict(n=int(len(end)), p50_mm=float(np.percentile(end, 50)) if len(end) else None, p95_mm=float(np.percentile(end, 95)) if len(end) else None, max_mm=float(end.max()) if len(end) else None)
    return out, rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tubeon", default=RES.BASE_DRIFT_TUBEON_DIR)
    ap.add_argument("--tubeoff", default=RES.BASE_DRIFT_DIR)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--coverage", type=float, default=COVERAGE)
    ap.add_argument("--write", action="store_true", help="write the chosen regression as <BASE_DRIFT_DIR>/MODEL.json (the old file is kept as MODEL_tubeoff_<date>.json)")
    ap.add_argument("--no-koopman", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.time()
    on = _items(a.tubeon, a.limit)
    off = _items(a.tubeoff, None) if os.path.isdir(os.path.join(a.tubeoff, "drives")) else []
    cnt = {sp: sum(1 for i in on if i["split"] == sp) for sp in ("train", "cal", "test")}
    print(f"tube-on drives {len(on)} {cnt}; tube-off drives {len(off)} ({time.time() - t0:.0f} s)", flush=True)
    res = dict(date="2026-12-15", coverage=a.coverage, n_tubeon_drives=len(on), split_counts=cnt, n_tubeoff_train_drives=len(off), card_e_mm_at_0p1=CARD_E_MM, regression={}, tags=dict(
        coverage="ASSUMED", split="sha256(drive id) mod 10", guarantee="sampled (split conformal, exchangeability of designed drives ASSUMED)", data="MEASURED in sim, truth pose"))
    mt, mrows = metric_tables(on, a.coverage)
    res["metrics"], res["metric_rows"] = mt, mrows
    print("metric tables (mm; card 46.7 at 0.1):", flush=True)
    for k, v in mt.items():
        if k.endswith("@pooled") or k.endswith("@0.1") or k.startswith("path_off"):
            print(f"  {k}: " + ", ".join(f"{a_}={b_:.1f}" if isinstance(b_, float) else f"{a_}={b_}" for a_, b_ in v.items() if b_ is not None), flush=True)
    models = {}
    for kind in ("on", "all"):
        m, rows, qmax = regression(on, off, a.coverage, kind)
        models[kind] = m
        tab = {}
        tab.update(drive_table(rows, lambda r, m=m: r["hat_max"] + m["q_m"], "window_q_as_drive_max_bound"))
        tab.update(drive_table(rows, lambda r, qm=qmax["q_max_m"]: r["hat_max"] + qm, "drive_max_q"))
        res["regression"][kind] = dict(q_window_m=m["q_m"], q_window_attained=m["coverage_attained"], n_train=m["n_train"], n_cal=m["n_cal"], n_test=m["n_test"], report=m["report"], beta=dict(zip(DM.FEATURES, m["beta"])),
                                       **qmax, drive_level=tab)
        print(f"regression[{kind}]: n_train {m['n_train']} cal {m['n_cal']} test {m['n_test']}, q_window {1e3 * m['q_m']:.1f} mm, test coverage (window rule) {m['report'].get('test_coverage')}, "
              f"q_max {1e3 * qmax['q_max_m']:.1f} mm", flush=True)
    if not a.no_koopman:
        krows, kq = koopman(on, a.coverage, a.procs)
        res["koopman"] = dict(q_m=kq["q_m"], attained=kq["attained"], n_cal=sum(r["split"] == "cal" for r in krows), n_test=sum(r["split"] == "test" for r in krows),
                              drive_level=drive_table(krows, lambda r, q=kq["q_m"]: r["pred_max"] + q, "closed_loop_plus_q"), model=KOOP_MODEL, rows=krows)
        print(f"koopman: n_cal {res['koopman']['n_cal']} test {res['koopman']['n_test']} q {1e3 * kq['q_m']:.1f} mm ({time.time() - t0:.0f} s)", flush=True)
        res["p2_levels_n0_2p5kg"] = p2_levels(on, models["all"], krows, kq["q_m"])
    Path(a.tubeon).mkdir(parents=True, exist_ok=True)
    (Path(a.tubeon) / "COMPARE.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k not in ("koopman",)} | ({"koopman": {k: v for k, v in res["koopman"].items() if k != "rows"}} if "koopman" in res else {}), indent=1, default=float)[:6000])
    if a.write:
        pick = min(("on", "all"), key=lambda k: res["regression"][k]["q_window_m"])
        src = Path(RES.base_drift_model_file())
        if src.exists():
            src.rename(src.with_name("MODEL_tubeoff_2026-12-15.json"))
        DM.save(models[pick], str(src))
        print("wrote", src, "from the", pick, "training", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
