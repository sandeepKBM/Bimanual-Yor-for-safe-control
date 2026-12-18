"""runs/koopman_eval.py -- fit and evaluate the Koopman (EDMD with control) predictor of the YOR base on the logged drive data (backends/base_koopman.py; USER 2026-12-15 "Both, regression first ... koopman ??").

Stages (all offline, CPU only, saved data):
  1. load the drive traces of base_drift_data_2026-12-15 (split by sha256(drive id) mod 10, the split of backends/base_drift_model: train 0-5, cal 6-7, test 8-9);
  2. choose the lift, the input alignment (lead) and the ridge lambda on the CALIBRATION drives by the multi-step pose error (score = mean over the horizons of the p95 tube error), never on train or test;
  3. TEST split: open-loop pose error at horizons 0.25 / 0.5 / 1.0 s (|dxy|, |dyaw|, tube |dxy| + RHO |dyaw|) of the Koopman predictor vs the base MPC's own prediction (the pose integrates the COMMANDED
     velocity, controllers/base_mpc double integrator with the command as velocity state), same windows, same logged commands; by family;
  4. closed-loop drift prediction: the EXISTING BaseMPC (controllers/base_mpc.BaseMPC.plan, untouched) tracks the LOGGED reference of each drive against (a) the Koopman plant, (b) the double-integrator plant;
     the predicted max deviation per drive is compared with the measured one (correlation, ratio p50 / p95 / max).
Run: python -m world_model.v2.runs.koopman_eval [--out DIR] [--procs N] [--smoke]
Approximations of the closed-loop replay (stated, not hidden): the MPC re-plans every trace period (0.025 s, not 0.005 s); the alignment gate is the model's own predicted gate; the logged reference is replayed in rows
(the real follower's clock stops during a pre-steer REST phase: the replayed look-ahead there runs ahead of the real one); the MPC is not run differently in rest gaps (its reference is the held goal there).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
import time

import numpy as np

from world_model.v2.backends import base_koopman as K
from world_model.v2.core import base_box as BX
from world_model.v2.core import results as RES

DATA = RES.BASE_DRIFT_DIR
OUT_ROOT = "/common/users/ss5772/bimanual_data/results"
HORIZONS_S = (0.25, 0.5, 1.0)            # the base MPC horizon is 0.5 s
STRIDE_STEPS = 5                         # window start stride (0.125 s)
LAMBDAS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)     # ASSUMED ridge grid (penalty lam * n on standardised regressors); picked on CAL
SPECS = (K.LiftSpec(), K.LiftSpec(prod=True), K.LiftSpec(prod=True, quad=True, mv=True), K.LiftSpec(prod=True, rbf=True), K.LiftSpec(prod=True, quad=True, mv=True, rbf=True),
         K.LiftSpec(prod=True, quad=True, mv=True, rbf=True, wheel=True), K.LiftSpec(prod=True, quad=True, mv=True, rbf=True, wheel=True, delay=True))
LEADS = (0, 1)


def steps(h_s):
    return int(round(h_s / K.DT_S))


def pct(x):
    x = np.asarray(x, float)
    return dict(n=int(len(x)), p50=float(np.percentile(x, 50)), p95=float(np.percentile(x, 95)), max=float(np.max(x))) if len(x) else dict(n=0, p50=float("nan"), p95=float("nan"), max=float("nan"))


# ---- data ---------------------------------------------------------------------------------------------------------------------------------
def load_drives(data=DATA, limit=None):
    """-> list of dict(meta, part, rho, ser, split, fam) for every drive part with a trace (a file that does not parse yet is counted and skipped)."""
    out, bad = [], 0
    fs = sorted(glob.glob(os.path.join(data, "drives", "*.json")))
    if limit:
        fs = fs[:limit]
    for f in fs:
        try:
            d = json.load(open(f))
        except (json.JSONDecodeError, OSError):
            bad += 1
            continue
        m = d["meta"]
        for pk, p in d["parts"].items():
            if not p.get("trace") or p["trace"].get("n", 0) < 10:
                continue
            ser = K.series_from_trace(p["trace"])
            box = m.get("box_used") or m.get("box") or {}
            fam = (re.sub(r"[+\-0-9]", "", m.get("route_name") or "") or "x") if m["src"] == "route" else "track"
            out.append(dict(id=m["drive_id"], part=pk, src=m["src"], design=m["design"], fam=fam, loaded=(m.get("load") not in (None, "unloaded")), v=float(box.get("v", float("nan"))), box=box,
                            rho=float(p["rho_m"]), ser=ser, split=K.split_of(m["drive_id"])))
    return out, bad


# ---- selection on CAL ------------------------------------------------------------------------------------------------------------------------
def window_errors(model, items, h_s, di_lead=None, stride=STRIDE_STEPS, di=False):
    """tube errors (and parts) of the moving windows of `items` at horizon h_s: dict(dxy, dyaw, tube, idx (item index per window)).  di=True: the double-integrator prediction instead (lead di_lead)."""
    H = steps(h_s)
    A, B, C, I = [], [], [], []
    for j, it in enumerate(items):
        s = it["ser"]
        k0 = K.windows(s, H, stride, 1)              # ONE window set for every model and lead (lead 1 needs the most rows ahead)
        if len(k0) == 0:
            continue
        k0 = k0[K.moving(s, k0, H, 1)]
        if len(k0) == 0:
            continue
        ph = K.predict_pose_di(s, k0, H, di_lead) if di else K.predict_pose(model, s, k0, H)
        a, b, c = K.pose_error(ph, s["pose"][k0 + H])
        A.append(a); B.append(b); C.append(c); I.append(np.full(len(k0), j))
    if not A:
        return dict(dxy=np.zeros(0), dyaw=np.zeros(0), tube=np.zeros(0), idx=np.zeros(0, int))
    return dict(dxy=np.concatenate(A), dyaw=np.concatenate(B), tube=np.concatenate(C), idx=np.concatenate(I))


def select(train, cal, log=print):
    """grid over (lift, lead, lambda) with the lifted (linear) predictor; score = mean over HORIZONS_S of the p95 tube error on the CAL windows (non-finite = inf)."""
    rows = []
    best = None
    ser_tr = [it["ser"] for it in train]
    for spec in SPECS:
        for lead in LEADS:
            ms = K.fit_path(ser_tr, spec, lead, LAMBDAS)
            for lam, m in ms.items():
                with np.errstate(all="ignore"):
                    p95 = []
                    for h in HORIZONS_S:
                        e = window_errors(m, cal, h)["tube"]
                        p95.append(float(np.percentile(e, 95)) if len(e) and np.isfinite(e).all() else float("inf"))
                score = float(np.mean(p95))
                rows.append(dict(spec=spec.name, lead=lead, lam=lam, dim=spec.dim, p95_tube_cal=p95, score=score))
                if best is None or score < best[0]:
                    best = (score, m)
            log(f"  {spec.name:32s} lead {lead}: best lam score " + str(min(r["score"] for r in rows if r["spec"] == spec.name and r["lead"] == lead)))
    return best[1], rows


# ---- test tables --------------------------------------------------------------------------------------------------------------------------
GROUPS = (("all", lambda it: True), ("route", lambda it: it["src"] == "route"), ("track", lambda it: it["src"] == "track"), ("bundle", lambda it: it["design"] == "bundle"),
          ("decoupled", lambda it: it["design"] == "decoupled"), ("loaded", lambda it: it["loaded"]), ("unloaded", lambda it: not it["loaded"]))


def family_groups(items):
    g = list(GROUPS)
    for f in sorted({it["fam"] for it in items}):
        g.append((f"family {f}", lambda it, f=f: it["fam"] == f))
    for v in sorted({it["v"] for it in items if np.isfinite(it["v"])}):
        g.append((f"v={v:g}", lambda it, v=v: it["v"] == v))
    return g


def open_loop_tables(model, di_lead, items):
    """-> {horizon: {group: {n_windows, n_drives, koopman: {dxy, dyaw, tube}, di: {...}}}} on the moving windows of `items` (the test split)."""
    out = {}
    for h in HORIZONS_S:
        ek = window_errors(model, items, h)
        ed = window_errors(model, items, h, di_lead=di_lead, di=True)
        assert len(ek["tube"]) == len(ed["tube"])
        out[h] = {}
        for name, sel in family_groups(items):
            ok_items = np.array([sel(it) for it in items])
            mk, md = ok_items[ek["idx"]], ok_items[ed["idx"]]
            if mk.sum() == 0:
                continue
            out[h][name] = dict(n_windows=int(mk.sum()), n_drives=int(len({items[j]["id"] for j in np.unique(ek["idx"][mk])})),
                                koopman={k: pct(ek[k][mk]) for k in ("dxy", "dyaw", "tube")}, di={k: pct(ed[k][md]) for k in ("dxy", "dyaw", "tube")})
    return out


# ---- closed loop ------------------------------------------------------------------------------------------------------------------------------
def closed_loop(ser, box, model, rho, plant="koopman"):
    """the existing BaseMPC tracks the logged reference of one drive against the plant.  -> (dev (n-2,) predicted deviation |dxy| + rho |dyaw| from the logged reference at rows 2.., the predicted poses)."""
    from world_model.v2.controllers import base_mpc as BM
    dt = K.DT_S
    n = ser["n"]
    mpc = BM.BaseMPC(BX.from_dict(box))
    off = np.array([int(round(tk / dt)) for tk in mpc.tk])
    p = ser["pose"][1].astype(float).copy()
    vcmd = np.zeros(3)
    use_k = plant == "koopman"
    if use_k:
        X1 = K.state_matrix(ser, model.spec, model.lead)[1:2]
        Z = model.lift(X1)
    u_prev = np.zeros(3)
    dev, poses = [], []
    for k in range(1, n - 1):
        idx = np.minimum(k + off, n - 1)
        rp, rv = ser["ref_p"][idx].copy(), ser["ref_v"][idx].copy()
        rp[:, 2] = p[2] + K.wrap(rp[:, 2] - p[2])
        a0, _ = mpc.plan(p, vcmd, rp, rv)
        vw, _tw = BM.BaseMPC.twist_command(p, vcmd, a0, dt)
        g = float(np.clip(Z[0, K.GATE], 0.0, 1.0)) if use_k else 1.0
        vw = BM.rate_limit(vw * g, vcmd, mpc.box, dt)
        vcmd = vw
        c, s_ = math.cos(p[2]), math.sin(p[2])
        tw = np.array([c * vw[0] + s_ * vw[1], -s_ * vw[0] + c * vw[1], vw[2]])
        if use_k:
            u = tw if model.lead == 1 else u_prev
            Z = model.step_state(Z, u[None, :])
            vb = Z[0, :3]
            u_prev = tw
        else:
            vb = tw
        p = K.integrate_pose(p[None, :], vb[None, None, :], dt)[0, 0]
        ref = ser["ref_p"][k + 1]
        dev.append(float(np.hypot(p[0] - ref[0], p[1] - ref[1]) + rho * abs(K.wrap(p[2] - ref[2]))))
        poses.append(p.copy())
    return np.array(dev), np.array(poses)


def measured_dev(ser, rho):
    ref = ser["ref_p"][2:]
    p = ser["pose"][2:]
    return np.hypot(p[:, 0] - ref[:, 0], p[:, 1] - ref[:, 1]) + rho * np.abs(K.wrap(p[:, 2] - ref[:, 2]))


_G = {}


def _cl_worker(j):
    it = _G["items"][j]
    t0 = time.time()
    dk, _ = closed_loop(it["ser"], it["box"], _G["model"], it["rho"], "koopman")
    dd, _ = closed_loop(it["ser"], it["box"], _G["model"], it["rho"], "di")
    dm = measured_dev(it["ser"], it["rho"])
    return j, dict(meas_max=float(dm.max()), meas_p95=float(np.percentile(dm, 95)), koop_max=float(dk.max()), koop_p95=float(np.percentile(dk, 95)), di_max=float(dd.max()),
                   di_p95=float(np.percentile(dd, 95)), wall_s=time.time() - t0)


def closed_loop_stats(model, items, procs, log=print):
    import multiprocessing as mp
    _G["items"], _G["model"] = items, model
    ctx = mp.get_context("fork")
    with ctx.Pool(procs, maxtasksperchild=3) as pool:
        res = dict(pool.imap_unordered(_cl_worker, range(len(items))))
    rows = [dict(id=items[j]["id"], part=items[j]["part"], src=items[j]["src"], design=items[j]["design"], loaded=items[j]["loaded"], v=items[j]["v"], fam=items[j]["fam"], **res[j]) for j in sorted(res)]
    return rows


def scatter_stats(rows, key_pred, key_meas="meas_max"):
    pr = np.array([r[key_pred] for r in rows])
    me = np.array([r[key_meas] for r in rows])
    from scipy.stats import spearmanr
    ratio = pr / np.maximum(me, 1e-9)
    return dict(n=len(rows), pearson=float(np.corrcoef(pr, me)[0, 1]), spearman=float(spearmanr(pr, me)[0]), ratio_p50=float(np.median(ratio)), ratio_p95=float(np.percentile(ratio, 95)), ratio_max=float(ratio.max()),
                ratio_min=float(ratio.min()), pred_p50_m=float(np.median(pr)), meas_p50_m=float(np.median(me)), pred_max_m=float(pr.max()), meas_max_m=float(me.max()),
                frac_pred_ge_meas=float(np.mean(pr >= me)))


# ---- markdown ---------------------------------------------------------------------------------------------------------------------------------
def md_tables(res):
    L = [f"# Base Koopman (EDMD + control) vs the base MPC double integrator", "", f"data {res['data']}, drives {res['n_drives']}, rows {res['n_rows']}; chosen: lift `{res['chosen']['spec']}`, lead {res['chosen']['lead']}, lambda {res['chosen']['lam']:g}, mode lifted",
         f"split n drives (parts) / windows: {res['split_counts']}", ""]
    for h, groups in res["open_loop_test"].items():
        L += [f"## horizon {h} s (test split, moving windows), tube |dxy| + {K.RHO_M} |dyaw| in mm: p50 / p95 / max", "", "| group | n win | n drv | Koopman tube | DI tube | Koopman dxy | DI dxy | Koopman dyaw mrad | DI dyaw mrad |", "|---|---|---|---|---|---|---|---|---|"]
        f3 = lambda d, s: f"{d['p50'] * s:.2f} / {d['p95'] * s:.2f} / {d['max'] * s:.2f}"
        for name, g in groups.items():
            L.append(f"| {name} | {g['n_windows']} | {g['n_drives']} | {f3(g['koopman']['tube'], 1e3)} | {f3(g['di']['tube'], 1e3)} | {f3(g['koopman']['dxy'], 1e3)} | {f3(g['di']['dxy'], 1e3)} | "
                     f"{f3(g['koopman']['dyaw'], 1e3)} | {f3(g['di']['dyaw'], 1e3)} |")
        L.append("")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--smoke", action="store_true", help="40 drives, one lift, 2 lambdas")
    a = ap.parse_args(argv)
    out = a.out or os.path.join(OUT_ROOT, "base_koopman_2026-12-15")
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    log = lambda *x, **k: print(*x, **k, flush=True)
    items, bad = load_drives(limit=40 if a.smoke else None)
    sp = {s: [it for it in items if it["split"] == s] for s in ("train", "cal", "test")}
    counts = {s: dict(parts=len(v), drives=len({it["id"] for it in v}), rows=int(sum(it["ser"]["n"] for it in v))) for s, v in sp.items()}
    log(f"loaded {len(items)} parts, unparsable files {bad}, {counts} ({time.time() - t0:.0f} s)")
    global SPECS, LAMBDAS
    if a.smoke:
        SPECS, LAMBDAS = SPECS[:2], LAMBDAS[2:4]
    model, grid = select(sp["train"], sp["cal"], log)
    log(f"chosen: {model.spec.name} lead {model.lead} lam {model.lam:g}")
    # DI baseline lead: the better one on CAL (the baseline gets its own best alignment)
    di_sc = {}
    for ld in LEADS:
        di_sc[ld] = float(np.mean([np.percentile(window_errors(model, sp["cal"], h, di_lead=ld, di=True)["tube"], 95) for h in HORIZONS_S]))
    di_lead = min(di_sc, key=di_sc.get)
    log(f"DI lead scores on CAL {di_sc} -> lead {di_lead}")
    ol = open_loop_tables(model, di_lead, sp["test"])
    ablation = {}
    from copy import copy
    mr = copy(model); mr.mode = "relift"
    with np.errstate(all="ignore"):
        for h in HORIZONS_S:
            e = window_errors(mr, sp["test"], h)["tube"]
            ablation[f"relift_tube_{h}"] = pct(e[np.isfinite(e)]) | dict(n_nonfinite=int((~np.isfinite(e)).sum()))
    cal_ol = open_loop_tables(model, di_lead, sp["cal"])
    log(f"open loop done ({time.time() - t0:.0f} s)")
    cl_test = closed_loop_stats(model, sp["test"], a.procs, log)
    log(f"closed loop test done ({time.time() - t0:.0f} s)")
    cl = dict(test=cl_test, stats=dict())
    for nm, sel in GROUPS[:1] + GROUPS[1:]:
        rows = [r for r in cl_test if sel(r)]
        if len(rows) > 3:
            cl["stats"][nm] = dict(koopman_max=scatter_stats(rows, "koop_max"), koopman_p95=scatter_stats(rows, "koop_p95", "meas_p95"), di_max=scatter_stats(rows, "di_max"))
    res = dict(version=K.VERSION, date=time.strftime("%Y-%m-%d %H:%M"), data=DATA, n_drives=len({it["id"] for it in items}), n_rows=int(sum(it["ser"]["n"] for it in items)), unparsable_files=bad,
               split_counts=counts, chosen=dict(spec=model.spec.name, lead=model.lead, lam=model.lam, dim=model.spec.dim, mode=model.mode), di_lead=di_lead, di_lead_cal_scores=di_sc,
               selection_grid=grid, open_loop_test=ol, open_loop_cal=cal_ol, relift_ablation=ablation, closed_loop=cl,
               assumptions=dict(lambda_grid=list(LAMBDAS), lambda_tag="ASSUMED ridge grid, chosen on CAL", rbf=dict(eps=K.RBF_EPS, centers=list(K.RBF_CENTERS), width=K.RBF_WIDTH, tag="ASSUMED"),
                                horizons_s=list(HORIZONS_S), window_stride_steps=STRIDE_STEPS, rho_m=K.RHO_M, move_eps=K.MOVE_EPS, score="mean over horizons of p95 tube error on CAL moving windows (ASSUMED)",
                                guarantee="none: sampled error statistics of a regression, MEASURED in sim (truth pose); not a bound"))
    json.dump(res, open(os.path.join(out, "RESULT.json"), "w"), indent=1, default=float)
    open(os.path.join(out, "RESULT.md"), "w").write(md_tables(res))
    model.save(os.path.join(out, "model.npz"))
    log(f"wrote {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
