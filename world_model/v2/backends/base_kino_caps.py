"""backends/base_kino_caps.py -- kinodynamic caps of the base command box by the carried mass, measured from logged base drives (USER 2026-12-15 "Fix the model first"). Pure numpy.

Question: up to which commanded yaw rate w, yaw acceleration alpha and planar acceleration a does the swerve base follow the reference, at each carried mass?
Measure (per logged ROUTE drive, whose command box is known; trace columns of robots/yor_base/drive.TRACE_COLS):
  steady   windows of 1 s whose reference is flat (every sample within +-10 % of the window mean, mean >= 50 % of the drive's level): ratio = mean achieved / mean reference,
           for the planar speed v and the yaw rate w.   Statistic: the STEADY_Q quantile over the windows (the shortfalls matter, not the median).
  ramp     runs of the reference whose |rate of change| stays above 60 % of the drive's level (v: of the level of a): ratio = (achieved change) / (reference change) over the run, for a and alpha.
           Statistic: the median over the runs (a run is cut by the end of the reference ramp, so its tail quantile is noise).
A level PASSES when its statistic >= R_FOLLOW.  cap(level of mass) = the top of the contiguous run of passing levels that starts at the lowest passing level (a failing lowest level, where the ramp is
below the trace noise, is skipped); caps are made non-increasing with the mass.  No passing level: `unmet` = True and the cap is NOT applied (a rate cap that restores nothing only slows the carry); the
shortfall stays in the drift bound (backends/base_drift_model).
The planner reads the cap at m = the UPPER end of the weighed mass interval (never the true mass): the smallest measured mass level >= m; above the heaviest measured level the heaviest level is used and the
answer says `extrapolated`.  Masses are the carried masses of the trace (crate + contents, kg at the crate COM).
Bounds: R_FOLLOW, STEADY_Q, the window length / thresholds are ASSUMED (user to confirm); the per-level ratios, n per mass level are MEASURED in sim (truth pose, no sensing model).
"""
from __future__ import annotations

import json

import numpy as np

VERSION = "base_kino_caps/1"
R_FOLLOW = 0.75        # ASSUMED: achieved/commanded a level must reach (statistic below)
STEADY_Q = 10.0        # ASSUMED: percentile of the steady-window ratios that must reach R_FOLLOW
WIN = 40               # MODEL: samples of a steady window = 1 s at the 40 Hz trace (drive.TRACE_EVERY)
FLAT = 0.10            # ASSUMED: a steady window's reference stays within +-10 % of its mean
MIN_FRAC = 0.5         # ASSUMED: a steady window counts when its reference mean is >= 50 % of the drive's level
RAMP_FRAC = 0.6        # ASSUMED: a ramp run: |d ref / dt| >= 60 % of the drive's level (v-ramps: of 0.7 x the level, the line ramp reaches the inscribed a only)
RAMP_MIN_N = 8         # ASSUMED: a ramp run is at least 8 samples (0.2 s)
RAMP_MIN_DR = 0.02     # ASSUMED: ... and changes the reference by at least this much (rad/s or m/s)
KINDS = ("v", "w", "a", "alpha")
STEADY, RAMP = ("v", "w"), ("a", "alpha")


def _sm(x, i, k=3):
    return float(np.nanmean(x[max(0, i - k):i + k + 1]))


def drive_rows(cols, box, load_kg):
    """-> [(kind, level, ratio)] of one logged route drive; cols = base_drift_model.columns(trace), box = {"v", "a", "w", "alpha"} of the drive."""
    t = np.asarray(cols["t_s"], float)
    n = len(t)
    rv, av = np.hypot(cols["ref_vx"], cols["ref_vy"]), np.hypot(cols["vx"], cols["vy"])
    rw, aw = np.asarray(cols["ref_wz"], float), np.asarray(cols["wz"], float)
    out = []
    for kind, ref, act in (("v", rv, av), ("w", rw, aw)):
        lvl = float(box[kind])
        for i in range(0, n - WIN, WIN // 2):
            r = np.abs(ref[i:i + WIN])
            if not np.isfinite(r).all() or r.mean() < MIN_FRAC * lvl or r.min() < (1 - FLAT) * r.mean() or r.max() > (1 + FLAT) * r.mean():
                continue
            a = act[i:i + WIN] * (np.sign(ref[i:i + WIN].mean()) if kind == "w" else 1.0)
            if np.isfinite(a).all():
                out.append((kind, lvl, float(a.mean() / r.mean())))
    for kind, ref, act, frac in (("alpha", rw, aw, RAMP_FRAC), ("a", rv, av, RAMP_FRAC * 0.7)):
        lvl = float(box[kind])
        d = np.gradient(ref, t) if n > 2 else np.zeros(n)
        hot = np.isfinite(d) & (np.abs(d) > frac * lvl)
        i = 0
        while i < n - 1:
            if not hot[i]:
                i += 1
                continue
            j = i
            while j < n - 1 and hot[j]:
                j += 1
            dr = ref[j] - ref[i]
            if j - i >= RAMP_MIN_N and abs(dr) > RAMP_MIN_DR:
                out.append((kind, lvl, (_sm(act, j) - _sm(act, i)) / dr))
            i = j + 1
    return out


def _stat(kind, x):
    x = np.asarray(x, float)
    return float(np.percentile(x, STEADY_Q)) if kind in STEADY else float(np.median(x))


def derive(rows, r_follow=R_FOLLOW):
    """rows = {(load_kg, kind, level): [ratio...]} -> the model dict: per mass level and kind the table of levels (n, statistic, pass) and the cap (or unmet)."""
    masses = sorted({k[0] for k in rows})
    table = {}
    for m in masses:
        table[f"{m:g}"] = {}
        for kind in KINDS:
            lv = sorted({k[2] for k in rows if k[0] == m and k[1] == kind})
            tab = [dict(level=L, n=len(rows[(m, kind, L)]), stat=_stat(kind, rows[(m, kind, L)]), p10=float(np.percentile(rows[(m, kind, L)], 10)), median=float(np.median(rows[(m, kind, L)])))
                   for L in lv]
            for r in tab:
                r["pass"] = bool(r["stat"] >= r_follow)
            cap, unmet = None, False
            ps = [i for i, r in enumerate(tab) if r["pass"]]
            if not tab:
                unmet = True
            elif not ps:
                unmet = True
            else:
                k = ps[0]
                while k + 1 < len(tab) and tab[k + 1]["pass"]:
                    k += 1
                cap = tab[k]["level"]
            binds = bool(cap is not None and any(not r["pass"] and r["level"] > cap for r in tab))      # a measured level above the cap fails; else the cap is only the top of the data
            table[f"{m:g}"][kind] = dict(levels=tab, cap=cap, unmet=unmet, binds=binds)
    # non-increasing with the mass (heavier never gets a larger cap); a mass with no cap keeps none
    loaded = [m for m in masses if m > 0.0]
    for kind in KINDS:
        prev = None
        for m in loaded:
            e = table[f"{m:g}"][kind]
            if e["cap"] is not None and prev is not None:
                e["cap"] = min(e["cap"], prev)
            if e["cap"] is not None:
                prev = e["cap"] if prev is None else min(prev, e["cap"])
    return dict(version=VERSION, r_follow=r_follow, steady_quantile=STEADY_Q, masses_kg=masses, table=table,
                tags=dict(r_follow="ASSUMED", steady_quantile="ASSUMED", windows="ASSUMED (see module header)", ratios="MEASURED in sim, truth pose"))


def save(m, path):
    with open(path, "w") as f:
        json.dump(m, f, indent=1)


def load(path):
    with open(path) as f:
        m = json.load(f)
    if m.get("version") != VERSION:
        raise ValueError(f"{path}: version {m.get('version')!r}, expected {VERSION!r}")
    return m


def caps_for_mass(model, mass_kg):
    """-> dict(a, w, alpha, mass_level, extrapolated, unmet) for the carried mass mass_kg: the UPPER end of the weighed interval (crate + contents), never the true mass.  A cap that is None is not applied."""
    loaded = [m for m in model["masses_kg"] if m > 0.0]
    if not loaded:
        raise ValueError("no loaded mass level in the caps model")
    ms = float(mass_kg)
    up = [m for m in loaded if m >= ms - 1e-9]
    lv = up[0] if up else loaded[-1]
    t = model["table"][f"{lv:g}"]
    return dict(a=t["a"]["cap"], w=t["w"]["cap"], alpha=t["alpha"]["cap"], mass_level=lv, extrapolated=not up, unmet=[k for k in ("a", "w", "alpha") if t[k]["unmet"]])


def cap_box(model, box, mass_kg):
    """the plan's command box (core/base_box.CommandBox) limited to the caps at mass_kg: a, w, alpha = min(box, cap) where a cap exists.  -> (CommandBox, caps_for_mass(...))."""
    from world_model.v2.core import base_box as BX
    c = caps_for_mass(model, mass_kg)
    kw = dict(v=float(box.v), a=float(box.a), w=float(box.w), alpha=float(box.alpha))
    for k in ("a", "w", "alpha"):
        if c[k] is not None:
            kw[k] = min(kw[k], float(c[k]))
    return BX.CommandBox(src=f"{box.src} | kino caps at {mass_kg:g} kg (level {c['mass_level']:g})", **kw), c


def planning_mass(task, mass_hi_kg=None):
    """the carried mass the planner caps for [kg]: the upper end of the weighed mass interval when the caller has one (mass_hi_kg: contents upper end + the empty crate), else the task's PRIOR upper end + the empty crate
    (core/tasks.prior_box, empty_props).  Never the world's true mass (hidden contents)."""
    if mass_hi_kg is not None:
        return float(mass_hi_kg)
    from world_model.v2.core import tasks as TK
    return float(TK.prior_box(task)[1]) + float(TK.empty_props(TK.task(task))[0])


def plan_box(task, cmd, mass_hi_kg=None, path=None):
    """-> (CommandBox, info) the base box a plan of `task` at command `cmd` is made in: core/base_box.box_of(cmd) limited by the caps of the fitted file (core/results.base_kino_caps_file) at planning_mass.
    No file: the uncapped box and info None."""
    import os
    from world_model.v2.core import base_box as BX
    from world_model.v2.core import results as RES
    box = BX.box_of(cmd)
    path = path or RES.base_kino_caps_file()
    if not os.path.exists(path):
        return box, None
    m = planning_mass(task, mass_hi_kg)
    cb, c = cap_box(load(path), box, m)
    return cb, dict(c, mass_kg=m, file=str(path), box_in=BX.as_dict(box), box_out=BX.as_dict(cb))
