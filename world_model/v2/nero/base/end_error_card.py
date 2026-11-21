"""nero/base/end_error_card.py -- MEASURED base end-pose error box of the PRE-GRASP base move + MEASURED unloaded base card (P0-6).  SIMULATION ONLY, CPU, no network, no LLM, no hardware.

Two cards come out of the same runs (design: scratchpad/design/E1_measure.md; owner amendments 11-20 listed below):
  END card       nero/results/base_end_error_2026-11-20/CARD.json   one box per (arms, level): the base end pose after the pre-grasp drive minus the COMMANDED end pose.  Read by adapters/grasp_rows.
  UNLOADED card  nero/results/base_card_unloaded_2026-11-20/CARD.json   per arms, per level: achieved peak a_lin / alpha of the unloaded base (route and stop peaks) and the stop fields
                 (same names as the loaded stop card, so rule1_contents.base_stop_card validates a per-arms sub-card).  Read by adapters/base_tip_model.accels_unloaded / unloaded_stop_card.

Error definition (both cards): err = end pose - BR.route_end(base_sweep.start_pose(run world), route); the end pose is read after drive.run returns (last rest gap + END_SETTLE_S);
dyaw wrapped to [-180, 180) deg; world frame.  The drive is the executor's own (`_pre_base_segment` phases: jpath to q_pre for arms = pregrasp, then base_move at the level), no finish
correction afterwards (none exists: the grasp starts from wherever the base stopped).

Route families (the error box is for the PRE-GRASP move only; the carry route is not consumed by this card):
  C       the 23 compiled (world, cell, arms) combos of the 11-20 approach scan at the SCENE pose, executor phases, stops ON (the stop fields of the unloaded card come from these)
  C_open  the same routes / arm poses with the base start moved to OPEN_DPOSE, stops OFF (= the position check: err(C) must equal err(C_open))
  G       the grasp-alternatives base lattice (dx, dy -0.20..0.20 step 0.05 m, dyaw -15..15 step 5 deg, minus the origin = 566 offsets) as continuation routes, driven from OPEN_DPOSE
  R       N_RANDOM seeded random routes inside the pre-grasp ranges base_route.check_pre accepts (base_route.check_ranges: segments, |line|, |turn|), driven from OPEN_DPOSE
  Every route is swept first (the call BR.check_pre makes); a route below the clearance limit is `sweep_refused`, one outside the ranges `range_refused`: both are counted, not driven, not in n.
  One box per (arms, level) over all families; the per-family maxima are in the card for information only (`by_family`).

Validity per key "arms/level": every driven run has U_kinds within OK_KINDS = {route_unfinished} (an end error is an observation).  Any other U kind (wheel_liftoff, a contact, ...) makes the
key invalid: the box is not offered and grasp_rows fails closed for it.  Coverage: a plan route is covered iff its segment count and every |line| / |turn| are within the key's measured maxima.

Labels (AGENTS.md bounds rule).  MEASURED: every number in the cards (deterministic sim, `noise_model` none; n = distinct (world, route, arms, level) runs; max over n, guarantee "sampled", NOT a bound).
ASSUMED (new, raised to the user): OPEN_DPOSE (A1), the route families / N_RANDOM / RANDOM_SEED / the lattice (A2), the coverage rule (A3), the pregrasp arm pose sample = the planned q_pre of the C
(world, cell) pairs cycled over G / R (A4), the accel box includes the stop peaks a = max(route, stop) (A5).  ASSUMED (existing, not new): drive.GAP_S, END_SETTLE_S, monitors.ROUTE_TOL_*,
carry BASE_STOP_MAX_S, smoke.LEVELS, base_route MAX_* / STEP_*, clearance 5 mm.  MODEL: the position-independence of the base dynamics on the open floor (checked by `position_check`).

CLI (python -m world_model.v2.nero.base.end_error_card ...):
  prep       --out DIR --procs N                    the 16 approach plans -> DIR/poses.json
  run        --out DIR --procs N [--families C,C_open,G,R] [--arms tucked,pregrasp] [--levels L1,L2,L3] [--limit K]     one DIR/runs/<job_id>.json per job (resume: existing files are skipped)
  aggregate  --out DIR [--install]                  DIR/CARD_end_error.json, DIR/CARD_unloaded.json, DIR/runs.jsonl; --install also writes END_CARD / UNLOADED_CARD (owner decides)
  recheck    --out DIR [--k 3]                      re-run k stored records, print max |diff| (must be 0: deterministic sim)
  all        --out DIR --procs N [--limit K ...]    prep + run + aggregate (no install)
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

from world_model.v2.stack.planners import base_route as BR

TASK = "box_bookcase"
BASE_MOVE_WORLDS = (5, 6, 22, 24, 29, 31, 41)        # the base-move worlds whose pre-grasp plan compiled in the 11-20 approach scan (scanB)
COMPILED = (                                         # (world, (dx_m, dy_m, dyaw_deg), arms) that compiled in that scan (status "compiles")
    (5, (0, 0, -15), "tucked"), (5, (0, 0, -10), "tucked"), (5, (0.05, 0, -5), "tucked"), (5, (0.05, 0, 0), "tucked"), (5, (0.05, 0, 0), "pregrasp"), (5, (0.05, 0, 5), "tucked"),
    (6, (0.05, 0, 0), "tucked"), (6, (0.05, 0, 0), "pregrasp"), (22, (0.05, 0, 0), "tucked"), (22, (0.05, 0, 0), "pregrasp"), (24, (0.05, 0, 0), "tucked"), (24, (0.05, 0, 0), "pregrasp"),
    (29, (0.05, 0, -5), "tucked"), (29, (0.05, 0, 0), "tucked"), (29, (0.05, 0, 0), "pregrasp"),
    (31, (0, 0, 5), "tucked"), (31, (0, 0, 15), "tucked"), (31, (0.05, 0, -10), "tucked"), (31, (0.05, 0, -5), "tucked"), (31, (0.05, 0, 5), "tucked"),
    (41, (0, 0, 5), "tucked"), (41, (0.05, 0, -10), "tucked"), (41, (0.05, 0, -5), "tucked"))   # 23 = 18 tucked + 5 pregrasp
GRID_DXY_M = tuple(round(-0.20 + 0.05 * i, 2) for i in range(9))
GRID_DYAW_DEG = (-15, -10, -5, 0, 5, 10, 15)         # = the 2026-11-20 grasp-alternatives base grid
OPEN_DPOSE = (0.0, 3.0, 0.0)                         # ASSUMED A1: base start moved 3 m along world +y (open floor); every route sweep-checked there
N_RANDOM, RANDOM_SEED = 100, 20261120                # ASSUMED A2: sampling choices
DT = 0.005                                           # = carry.DT (checked by the gate test)
STOP_STRIDE_S = 0.25                                 # = drive.BRANCH_PERIOD_S, the executor's branch grid (checked by the gate test)
ACC_SMOOTH = 10                                      # = smoke.G0Monitor.SMOOTH: 10 steps = 0.05 s moving average (checked by the gate test)
WIN = 10                                             # control steps per achieved-acceleration estimate of a stop (measure_base_stop.py WIN; MEASUREMENT window, not a bound)
LEVELS, ARMS = ("L1", "L2", "L3"), ("tucked", "pregrasp")
FAMILIES = ("C", "C_open", "G", "R")
OK_KINDS = frozenset({"route_unfinished"})
RESULTS = Path(__file__).resolve().parents[1] / "results"
END_CARD = RESULTS / "base_end_error_2026-11-20/CARD.json"           # = adapters/grasp_rows.CARD
UNLOADED_CARD = RESULTS / "base_card_unloaded_2026-11-20/CARD.json"  # = adapters/base_tip_model.UNLOADED_CARD
FILTER_TXT = "0.05 s moving average (10 steps) of the finite-differenced base-centre velocity, then differenced (smoke.G0Monitor.finalize); stop peaks use the same filter with the 22 poses before the branch prepended"
AXES3 = ("dx_m", "dy_m", "dyaw_deg")


# ------------------------------------------------------------------------------------------------------------------------------ pure functions (no physics)
def _wrap_deg(a):
    return (float(a) + 180.0) % 360.0 - 180.0


def _wrap_rad(a):
    return (float(a) + math.pi) % (2 * math.pi) - math.pi


def end_error(start_plan, route, end) -> dict:
    """error of the end pose `end` (x, y, yaw rad) vs the PLANNED end of `route` from `start_plan`: dx_m, dy_m, dyaw_deg (wrapped), along_m / lat_m (the same shift in the frame of the planned end yaw)."""
    pe = BR.route_end(tuple(start_plan), tuple((k, v) for k, v in route))
    dx, dy = float(end[0]) - pe[0], float(end[1]) - pe[1]
    c, s = math.cos(pe[2]), math.sin(pe[2])
    return dict(dx_m=dx, dy_m=dy, dyaw_deg=_wrap_deg(math.degrees(float(end[2]) - pe[2])), along_m=dx * c + dy * s, lat_m=-dx * s + dy * c)


def accel_peaks(poses, dt=DT, k=ACC_SMOOTH, first=0, trim_end=0) -> tuple:
    """(a_lin m/s^2, alpha rad/s^2): the G0Monitor.finalize formula on a (N, 3) base pose series.  v = diff(xy)/dt, w = diff(unwrap(yaw))/dt, both smoothed by a moving average of k samples
    (mode "same"), a = |diff(v_s)|/dt, alpha = |diff(w_s)|/dt; the peaks are taken over acceleration samples with index >= `first` (a stop series carries history before the branch so the filter edge
    is not read; `trim_end` drops that many samples at the end, for a series that ends in motion).  (nan, nan) when N < k + 3 or `first` leaves no sample."""
    P = np.asarray(poses, float)
    if P.ndim != 2 or len(P) < k + 3:
        return float("nan"), float("nan")
    ker = np.ones(k) / k
    sm = lambda x: np.stack([np.convolve(x[:, i], ker, mode="same") for i in range(x.shape[1])], 1)
    v = np.diff(P[:, :2], axis=0) / dt
    w = np.diff(np.unwrap(P[:, 2])) / dt
    vs, ws = sm(v), sm(w[:, None])[:, 0]
    a = np.linalg.norm(np.diff(vs, axis=0) / dt, axis=1)[first:len(vs) - 1 - trim_end]
    al = np.abs(np.diff(ws) / dt)[first:len(ws) - 1 - trim_end]
    if len(a) == 0:
        return float("nan"), float("nan")
    return float(np.max(a)), float(np.max(al))


def stop_record(p0, v_cmd, caps, poses, log, hist=(), U=(), in_R=None) -> dict:
    """one counterfactual stop (the measure_base_stop.py runner math).  p0 / v_cmd = base pose and rate-limited body twist command at the branch; caps = (v, a, w, alpha) of the level;
    poses = base poses of every step of the stop + hold; log = ep.base_stop_log[-1] (T_s, at_rest, pose); hist = poses before the branch (G0 filter context)."""
    v, a, w, al = caps
    p0, vc = np.asarray(p0, float), np.asarray(v_cmd, float)
    p1 = np.asarray(log["pose"], float)
    v_lin, w_ang = float(np.linalg.norm(vc[:2])), abs(float(vc[2]))
    d_lin_model, d_ang_model = v_lin ** 2 / (2 * a), w_ang ** 2 / (2 * al)
    d_lin, d_ang = float(np.linalg.norm(p1[:2] - p0[:2])), abs(_wrap_rad(float(p1[2] - p0[2])))
    lat = yaw_d = 0.0
    P = np.asarray(poses, float).reshape(-1, 3)
    if len(P):
        P0 = np.vstack([p0[None, :], P])
        dxy = P0[:, :2] - p0[None, :2]
        lat = float(np.max(np.abs(-dxy[:, 0] * math.sin(p0[2]) + dxy[:, 1] * math.cos(p0[2]))))
        if w_ang <= 1e-9:                                      # a line stop: any yaw change is drift; a turn stop's yaw is the motion itself (extra_ang)
            yaw_d = float(max(abs(_wrap_rad(float(y - p0[2]))) for y in P0[:, 2]))
    acc = alp = 0.0
    if len(P) > 2 * WIN:
        dt = WIN * DT
        vv = (P[WIN:] - P[:-WIN]) / dt
        vv[:, 2] = np.array([_wrap_rad(x * dt) / dt for x in vv[:, 2]])
        aa = (vv[WIN:] - vv[:-WIN]) / dt
        acc, alp = float(np.max(np.linalg.norm(aa[:, :2], axis=1))), float(np.max(np.abs(aa[:, 2])))
    H = np.asarray(hist, float).reshape(-1, 3)
    a_g0, al_g0 = accel_peaks(np.vstack([H, P]) if len(H) else P, first=len(H))
    T_s = float(log["T_s"])
    return dict(v_cmd=[float(x) for x in vc], caps=dict(v=v, a=a, w=w, alpha=al), d_lin_model=d_lin_model, d_ang_model=d_ang_model, d_lin=d_lin, d_ang=d_ang,
                extra_lin=d_lin - d_lin_model, extra_ang=d_ang - d_ang_model, T_s=T_s, at_rest=bool(log["at_rest"]), settle_s=T_s - max(v_lin / a, w_ang / al),
                lat_drift_m=lat, yaw_drift_rad=yaw_d, acc_peak=acc, alpha_peak=alp, a_g0=a_g0, alpha_g0=al_g0, U=sorted(U), in_R=in_R)


def random_routes(n=N_RANDOM, seed=RANDOM_SEED) -> list:
    """n seeded random routes inside the pre-grasp ranges (BR.check_ranges): 1..MAX_SEGMENTS segments, kind uniform line / turn, line U[-MAX_LINE_M, MAX_LINE_M],
    turn U[-MAX_TURN_DEG, MAX_TURN_DEG], |line| >= BR.MIN_LINE_M and |turn| >= BR.MIN_TURN_DEG (redrawn otherwise).  Every route passes BR.check_ranges."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        route = []
        for _ in range(rng.randint(1, BR.MAX_SEGMENTS)):
            kind = rng.choice(("line", "turn"))
            while True:
                v = rng.uniform(-(BR.MAX_LINE_M if kind == "line" else BR.MAX_TURN_DEG), BR.MAX_LINE_M if kind == "line" else BR.MAX_TURN_DEG)
                if abs(v) >= (BR.MIN_LINE_M if kind == "line" else BR.MIN_TURN_DEG):
                    break
            route.append((kind, round(v, 6)))
        assert not BR.check_ranges(tuple(route)), route
        out.append(tuple(route))
    return out


def covers(covered, route) -> str:
    """"" when `route` is inside the measured family `covered` (n_segments_max, line_m_max, turn_deg_max), else the reason (adapters/grasp_rows.covers is the same rule; a test keeps them equal)."""
    try:
        if len(route) > int(covered["n_segments_max"]):
            return f"{len(route)} segments > measured max {covered['n_segments_max']}"
        for k, v in route:
            if k in ("line", "shift") and abs(float(v)) > float(covered["line_m_max"]) + 1e-12:
                return f"|line| {abs(float(v)):g} m > measured max {covered['line_m_max']} m"
            if k == "turn" and abs(float(v)) > float(covered["turn_deg_max"]) + 1e-12:
                return f"|turn| {abs(float(v)):g} deg > measured max {covered['turn_deg_max']} deg"
    except (KeyError, TypeError, ValueError):
        return "covered malformed"
    return ""


def pose_key(world, cell) -> str:
    return f"w{world:02d}_{cell[0]:g}_{cell[1]:g}_{cell[2]:g}"


def grid_offsets() -> list:
    return [(dx, dy, dyaw) for dx in GRID_DXY_M for dy in GRID_DXY_M for dyaw in GRID_DYAW_DEG if not (dx == 0 and dy == 0 and dyaw == 0)]


def jobs(families=FAMILIES, arms=ARMS, levels=LEVELS) -> list:
    """deterministic job list, slow first (C, R, C_open, G).  dict(job_id, family, world, cell | None, route | None, arms, pose_ix | None (pregrasp pose of G / R: index into the sorted
    pose keys), open, stops, levels).  C / C_open: world, cell and arms from COMPILED; G: world = BASE_MOVE_WORLDS[j % 7], cell = the lattice offset; R: the seeded route."""
    out = []
    for fam in ("C", "R", "C_open", "G"):
        if fam not in families:
            continue
        if fam in ("C", "C_open"):
            for w, cell, a in COMPILED:
                if a in arms:
                    out.append(dict(job_id=f"{fam}-{w:02d}_{cell[0]:g}_{cell[1]:g}_{cell[2]:g}-{a}", family=fam, world=w, cell=list(cell), route=None, arms=a, pose_ix=None,
                                    open=fam == "C_open", stops=fam == "C", levels=list(levels)))
        elif fam == "G":
            for j, cell in enumerate(grid_offsets()):
                for a in arms:
                    out.append(dict(job_id=f"G-{j:04d}-{a}", family="G", world=BASE_MOVE_WORLDS[j % 7], cell=list(cell), route=None, arms=a, pose_ix=j, open=True, stops=False, levels=list(levels)))
        else:
            for j, r in enumerate(random_routes()):
                for a in arms:
                    out.append(dict(job_id=f"R-{j:03d}-{a}", family="R", world=BASE_MOVE_WORLDS[j % 7], cell=None, route=[list(s) for s in r], arms=a, pose_ix=j, open=True, stops=False, levels=list(levels)))
    return out


def _smax(vals):
    v = [x for x in vals if x is not None and math.isfinite(x)]
    return max(v) if v else None


def _box(errs) -> dict:
    return {k: [-m, m] for k in AXES3 for m in [max(abs(e[k]) for e in errs)]}


def _signed(errs) -> dict:
    return {k: [min(e[k] for e in errs), max(e[k] for e in errs)] for k in AXES3}


def _route_stats(routes) -> dict:
    return dict(n_segments_max=max((len(r) for r in routes), default=0),
                line_m_max=max((abs(float(v)) for r in routes for k, v in r if k in ("line", "shift")), default=0.0),
                turn_deg_max=max((abs(float(v)) for r in routes for k, v in r if k == "turn"), default=0.0))


def aggregate(records) -> tuple:
    """(end_card, unloaded_card) from run records (one per job x level; schemas in the module doc / the cards).  Driven runs (status "ok") enter n; sweep_refused / range_refused / error / approach_refused
    are only counted."""
    drv = [r for r in records if r.get("status") == "ok"]
    per, unl = {}, {}
    for arms in ARMS:
        for lv in LEVELS:
            R = [r for r in drv if r["arms"] == arms and r["level"] == lv]
            allr = [r for r in records if r["arms"] == arms and r["level"] == lv]
            cnt = lambda st: {f: n for f in FAMILIES for n in [sum(1 for r in allr if r["family"] == f and r.get("status") == st)] if n}
            if not allr:
                continue
            U = sorted({u for r in R for u in r["U_kinds"]})
            e = dict(n=len(R), valid=bool(R) and set(U) <= OK_KINDS, U_kinds=U, n_sweep_refused=cnt("sweep_refused"), n_range_refused=cnt("range_refused"), n_error=cnt("error"),
                     n_approach_refused=cnt("approach_refused"))
            if R:
                errs = [r["err"] for r in R]
                e.update(box=_box(errs), signed=_signed(errs), covered=_route_stats([r["route"] for r in R]), max_along_lat_m=dict(along=max(abs(x["along_m"]) for x in errs), lat=max(abs(x["lat_m"]) for x in errs)),
                         by_family={f: dict(n=len(Rf), box=_box([r["err"] for r in Rf])) for f in FAMILIES for Rf in [[r for r in R if r["family"] == f]] if Rf})
            per[f"{arms}/{lv}"] = e
            # ---- unloaded card entry: ALL driven runs kept (as G0b); stop fields from the stops of the runs that had them
            if R:
                S = [s for r in R for s in r.get("stops", [])]
                u = dict(n=len(R), n_stops=len(S), a_lin_route=_smax([r.get("a_lin_route") for r in R]), alpha_route=_smax([r.get("alpha_route") for r in R]),
                         a_lin_stop=_smax([s.get("a_g0") for s in S]), alpha_stop=_smax([s.get("alpha_g0") for s in S]), U_kinds_runs=U,
                         tilt_max_deg=_smax([r.get("tilt_max_deg") for r in R]), wheels_off_max=max((int(r.get("wheels_off_max", 0)) for r in R), default=0))
                a_l = [x for x in (u["a_lin_route"], u["a_lin_stop"]) if x is not None]
                al_ = [x for x in (u["alpha_route"], u["alpha_stop"]) if x is not None]
                u["a_lin"], u["alpha"] = (max(a_l) if a_l else None), (max(al_) if al_ else None)
                if S:
                    u.update(extra_overshoot_m=max(0.0, max(s["extra_lin"] for s in S)), extra_overshoot_rad=max(0.0, max(s["extra_ang"] for s in S)), settle_s=max(0.0, max(s["settle_s"] for s in S)),
                             T_s_max=max(s["T_s"] for s in S), n_not_at_rest=sum(1 for s in S if not s["at_rest"]), acc_peak_max=max(s["acc_peak"] for s in S), alpha_peak_max=max(s["alpha_peak"] for s in S),
                             extra_lateral_m=max(0.0, max(s["lat_drift_m"] for s in S)), extra_yaw_rad=max(0.0, max(s["yaw_drift_rad"] for s in S)), U_kinds=sorted({x for s in S for x in s["U"]}))
                unl.setdefault(arms, {})[lv] = u
    valid = {k: v for k, v in per.items() if v["valid"]}
    end = dict(tag="MEASURED", n=sum(v["n"] for v in valid.values()), n_valid_keys=len(valid), n_keys=len(per),
               stat="symmetric max |error| over n driven runs per axis, per key arms/level (sampled; not a bound); top-level box = the max over the VALID keys, n = their sum", frame="world",
               error_def="end pose after drive.run (last rest gap + END_SETTLE_S) minus BR.route_end(base_sweep.start_pose(run world), route); dyaw wrapped to [-180, 180) deg; pre-grasp move only",
               noise_model="none: deterministic sim; n = distinct (world, route, arms, level) runs, no repeated trials",
               leaves_out="hardware; sensing; routes outside `covered`; routes the sweep refuses; starts other than at rest after settle; a finish correction after the drive (none exists); the carry route",
               per=per)
    if valid:
        end["box"] = {k: [-m, m] for k in AXES3 for m in [max(v["box"][k][1] for v in valid.values())]}
    ucard = dict(tag="MEASURED", statistic="max over n (not a bound)", filter=FILTER_TXT, runs_rule="all driven runs kept (as G0b), incl. route_unfinished",
                 noise_model="none: deterministic sim (n = distinct (world, route, arms, level) runs; stops = counterfactual base_stop every 0.25 s branch of the C runs)",
                 leaves_out="hardware; loaded base; routes outside the families run; stops of G / R / C_open runs (no stops there)",
                 arms={a: dict(q_arm="approach.TUCKED_Q" if a == "tucked" else "planned q_pre of the C (world, cell) pairs (POSES), cycled over G / R",
                               levels=sorted(unl.get(a, {})), per_level=unl.get(a, {})) for a in ARMS if a in unl})
    return end, ucard


# ------------------------------------------------------------------------------------------------------------------------------ physics
def _lazy():
    """heavy imports (mujoco, the scene)."""
    global SM, DR, CR, EX, AP, CCP, BSW, TK
    from world_model.v2.nero.base import smoke as SM, drive as DR
    from world_model.v2.nero.contents import carry as CR
    from world_model.v2.stack import executor as EX, tasks as TK
    from world_model.v2.stack.planners import approach as AP, closed_chain as CCP
    from world_model.v2.adapters import base_sweep as BSW


def cell_route(world, cell) -> tuple:
    """BR.continuation_route(p0, p0 + cell), p0 = base_sweep.start_pose(world) (exactly the 11-20 approach scan)."""
    _lazy()
    p0 = BSW.start_pose(world)
    return tuple((str(k), float(v)) for k, v in BR.continuation_route(p0, (p0[0] + cell[0], p0[1] + cell[1], p0[2] + math.radians(cell[2]))))


def _prep_one(a):
    k, world_i, cell = a
    _lazy()
    os.environ["BIMANUAL_NO_NETWORK"] = "1"
    w = SM.behind_world(TASK, world_i)[1]
    route = cell_route(w, cell)
    try:
        wp = dataclasses.replace(CCP.WaypointPlan(("s0_lift",), ((0, 0, 0.03),), ("hold",)), grasp=(("same", None, 0.0),), pre_base=((route, "L1", "pregrasp"),))
        inp = CCP.inputs_for_world(TASK, w, wp)
        ap = AP.approach_for(inp)
        tp = None if ap.to_pre is None else dict(T=float(ap.to_pre.T), q={s: np.asarray(ap.to_pre.q[s], float).tolist() for s in ap.to_pre.q})
        return k, dict(world=world_i, cell=list(cell), route=[list(s) for s in route], q_pre={s: np.asarray(ap.q_pre[s], float).tolist() for s in ap.q_pre}, claw_open=float(ap.claw_open),
                       standoff_m=float(ap.standoff_m), to_pre=tp, status="ok", why="")
    except CCP.PlanRefused as e:
        return k, dict(world=world_i, cell=list(cell), route=[list(s) for s in route], status="refused", why=str(e)[:300])


def prep_poses(out: Path, procs: int) -> dict:
    """the planner's approach (q_pre, claw opening, travel path) of each distinct (world, cell) of COMPILED -> out/poses.json; a PlanRefused is recorded (status "refused", key unusable)."""
    import multiprocessing as mp
    out.mkdir(parents=True, exist_ok=True)
    todo = sorted({(pose_key(w, c), w, tuple(c)) for w, c, _ in COMPILED})
    with mp.Pool(max(1, min(procs, len(todo))), maxtasksperchild=3) as pool:
        res = dict(pool.map(_prep_one, todo))
    _atomic(out / "poses.json", json.dumps(res, indent=1))
    n_ok = sum(1 for v in res.values() if v["status"] == "ok")
    print(f"prep: {n_ok}/{len(res)} approach plans ok", flush=True)
    return res


def _atomic(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def _np_q(q):
    return {s: np.asarray(v, float) for s, v in q.items()}


def _setup(job, poses) -> dict:
    """world, route, arm pose, claw opening, phases prefix and the sweep filter of a job (level independent)."""
    _lazy()
    w_scene = SM.behind_world(TASK, job["world"])[1]
    world = dataclasses.replace(w_scene, base_dpose=OPEN_DPOSE) if job["open"] else w_scene
    cell = job["cell"]
    route = tuple((str(k), float(v)) for k, v in job["route"]) if job["route"] is not None else cell_route(w_scene, cell)
    S = dict(world=world, route=route, jpath=None, claw=1.0, status="ok")
    pk = pose_key(job["world"], cell) if job["family"] in ("C", "C_open") else None
    keys = sorted(k for k, v in poses.items() if v["status"] == "ok")
    if job["arms"] == "pregrasp":
        if pk is None:
            if not keys:
                return dict(S, status="approach_refused", why="no usable pregrasp pose")
            pk = keys[job["pose_ix"] % len(keys)]
    if job["family"] in ("C", "C_open") or job["arms"] == "pregrasp":
        P = poses.get(pk)
        if P is None or P["status"] != "ok":
            return dict(S, status="approach_refused", why=f"approach plan of {pk}: {None if P is None else P['why']}")
        S["claw"] = float(P["claw_open"])
        S["pose_key"] = pk
    if job["arms"] == "tucked":
        S["q_arm"] = AP.tucked_q()
    else:
        S["q_arm"] = _np_q(poses[pk]["q_pre"])
    S["q_start"] = S["q_arm"]
    if job["family"] in ("C", "C_open") and job["arms"] == "pregrasp" and poses[pk]["to_pre"] is not None:
        tp = poses[pk]["to_pre"]
        S["q_start"] = AP.tucked_q()
        S["jpath"] = ({s: np.asarray(v, float) for s, v in tp["q"].items()}, float(tp["T"]))
    errs = BR.check_ranges(route)
    if errs:
        return dict(S, status="range_refused", why="; ".join(errs))
    be = BR.default_backend()
    r = be.sweep(world, BR.route_poses(be.start_pose(world), route), q_hold=S["q_arm"], clearance_min=float(be.CLEARANCE_MIN), load_rides=False, claw_frac=S["claw"])
    S["sweep_min_dist_m"] = float(r["min_dist"])
    if r["min_dist"] < float(be.CLEARANCE_MIN):
        return dict(S, status="sweep_refused", why=f"sweep min {r['min_dist'] * 1e3:.1f} mm < {be.CLEARANCE_MIN * 1e3:.1f} mm", pair=list(r["worst"]["pair"]))
    return S


def _stop_branch(state, level, stride=STOP_STRIDE_S):
    """branch(ep, t_rel) for drive.run: every round(stride / 0.25)-th call, snapshot -> the planner's backup [base_stop, hold 0.5 s] -> stop record -> restore."""
    every = max(1, int(round(stride / STOP_STRIDE_S)))
    caps = SM.LEVELS[level]
    cnt = [0]
    H = 2 * ACC_SMOOTH + 2

    def branch(ep, t_rel):
        cnt[0] += 1
        if cnt[0] % every or not ep.driver.active:
            return
        sn = ep.snapshot()
        p0, vc, hist = np.asarray(ep.sb.pose(), float).copy(), np.asarray(ep.sb._v, float).copy(), list(state["series"][-H:])
        state["in_stop"], state["stop_poses"] = True, []
        try:
            EX.run_phases(ep, [("base_stop", CR.CarryEpisode.BASE_STOP_MAX_S), ("hold", 0.5)])
        finally:
            state["in_stop"] = False
        log = ep.base_stop_log[-1]
        try:
            ok, _why = ep.in_R()
            in_R = bool(ok)
        except Exception:                                                  # informational only
            in_R = None
        rec = stop_record(p0, vc, caps, state["stop_poses"], log, hist, U=sorted(ep.track["viol_all"] or {}), in_R=in_R)
        rec["t_rel"] = round(float(t_rel), 3)
        state["stops"].append(rec)
        ep.restore(sn)
    return branch


def run_one(job, level, poses, setup=None) -> dict:
    """drive one job at one level -> the run record (module doc).  `setup` = _setup(job, poses) (computed once per job)."""
    _lazy()
    S = setup or _setup(job, poses)
    base = dict(job_id=job["job_id"], family=job["family"], world=job["world"], cell=job["cell"], route=[list(s) for s in S["route"]], arms=job["arms"], pose_key=S.get("pose_key"), level=level, open=job["open"])
    if S["status"] != "ok":
        return dict(base, status=S["status"], why=S.get("why", ""))
    t0 = time.time()
    world, route = S["world"], S["route"]
    ep = CR.CarryEpisode(world, base="swerve", goal_support=TK.task(TASK).goal_support, start="free", m_hat=0.0, fric_comp=True, hold_q=S["q_start"], claw_open=S["claw"])
    start_plan = tuple(float(a) for a in BSW.start_pose(world))
    start_sim = [float(a) for a in ep.sb.pose()]
    state = dict(series=[], stop_poses=[], stops=[], in_stop=False, tilt=0.0)
    body = ep.m.body("base").id
    R0 = ep.d.xmat[body].reshape(3, 3).copy()               # the base body frame is not the world frame: tilt = angle of its z axis from its start z axis

    def hook(e):
        if not e.driver.active:
            return
        p = np.asarray(e.sb.pose(), float).copy()
        if state["in_stop"]:
            state["stop_poses"].append(p)
            return
        state["series"].append(p)
        state["tilt"] = max(state["tilt"], CR._tilt_deg(R0.T @ e.d.xmat[body].reshape(3, 3)))
    ep.step_hooks.append(hook)
    phases = ([("jpath", S["jpath"][0], S["jpath"][1])] if S["jpath"] is not None else []) + [("base_move", dict(route=[[k, v] for k, v in route], level=level))]
    branch = _stop_branch(state, level) if job["stops"] else None
    EX.run_phases(ep, phases, branch)
    r = ep.base_log[-1]
    end = [float(a) for a in r["end"]]
    a_lin, alpha = accel_peaks(np.array(state["series"]))
    nan = lambda x: None if not math.isfinite(x) else x
    return dict(base, status="ok", start_plan=list(start_plan), start_sim=start_sim, end=end, end_plan=[float(a) for a in BR.route_end(start_plan, route)], err=end_error(start_plan, route, end),
                err_drv=end_error(start_sim, route, end), T_s=float(r["T_s"]), U_kinds=sorted(ep.track["viol_all"] or {}), a_lin_route=nan(a_lin), alpha_route=nan(alpha),
                tilt_max_deg=state["tilt"], wheels_off_max=int(ep.bmon.max_off), slip_peak_mps=float(r.get("slip_peak_mps", 0.0)), sweep_min_dist_m=S.get("sweep_min_dist_m"),
                stops=state["stops"], n_steps=len(state["series"]), wall_s=round(time.time() - t0, 1))


def run_job(job, poses, out) -> list:
    """all levels of a job; writes out/runs/<job_id>.json atomically; an existing file is returned unchanged (resume); an exception is a record with status "error"."""
    f = Path(out) / "runs" / f"{job['job_id']}.json"
    if f.exists():
        return json.loads(f.read_text())
    recs = []
    setup, serr = None, None
    try:
        setup = _setup(job, poses)
    except Exception as e:
        serr = repr(e)[:300]
    for lv in job["levels"]:
        try:
            if serr is not None:
                raise RuntimeError(serr)
            rec = run_one(job, lv, poses, setup)
        except Exception as e:
            rec = dict(job_id=job["job_id"], family=job["family"], world=job["world"], cell=job["cell"], route=job["route"] or [], arms=job["arms"], level=lv, open=job["open"], status="error", why=repr(e)[:300])
        recs.append(rec)                                                     # a level-independent refusal gives one (cheap) record per level
    _atomic(f, json.dumps(recs, default=float))
    return recs


def _worker(a):
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    os.environ["BIMANUAL_NO_NETWORK"] = "1"
    job, poses, out = a
    t0 = time.time()
    recs = run_job(job, poses, out)
    st = sorted({r["status"] for r in recs})
    print(f"{job['job_id']}: {','.join(st)} {time.time() - t0:.0f} s", flush=True)
    return job["job_id"]


def measure(out, procs, families=FAMILIES, arms=ARMS, levels=LEVELS, limit=None):
    import multiprocessing as mp
    out = Path(out)
    if not (out / "poses.json").exists():
        prep_poses(out, procs)
    poses = json.loads((out / "poses.json").read_text())
    J = jobs(tuple(families), tuple(arms), tuple(levels))
    if limit:
        J = J[:int(limit)]
    todo = [j for j in J if not (out / "runs" / f"{j['job_id']}.json").exists()]
    print(f"run: {len(J)} jobs, {len(J) - len(todo)} already done, {len(todo)} to run, procs {procs}", flush=True)
    with mp.Pool(max(1, procs), maxtasksperchild=3) as pool:
        for _ in pool.imap_unordered(_worker, [(j, poses, str(out)) for j in todo]):
            pass


def load_records(out) -> list:
    return [r for f in sorted((Path(out) / "runs").glob("*.json")) for r in json.loads(f.read_text())]


def position_check(records) -> dict:
    """max |err(C) - err(C_open)| per axis over the matched (world, cell, arms, level) pairs (the MODEL claim: the base dynamics do not depend on where it stands; the sweep rules out contact)."""
    C = {(r["world"], tuple(r["cell"]), r["arms"], r["level"]): r for r in records if r["family"] == "C" and r.get("status") == "ok"}
    d = {k: 0.0 for k in AXES3}
    n = 0
    for r in records:
        if r["family"] != "C_open" or r.get("status") != "ok":
            continue
        c = C.get((r["world"], tuple(r["cell"]), r["arms"], r["level"]))
        if c is None:
            continue
        n += 1
        for k in AXES3:
            d[k] = max(d[k], abs(r["err"][k] - c["err"][k]))
    return dict(n_pairs=n, max_abs_diff=d, gate="1e-6 m / 1e-4 deg")


def write_cards(out, end_path=None, unloaded_path=None):
    """aggregate every out/runs/*.json -> out/CARD_end_error.json, out/CARD_unloaded.json, out/runs.jsonl; with paths also the installed cards."""
    out = Path(out)
    recs = load_records(out)
    end, unl = aggregate(recs)
    src = f"nero/base/end_error_card.py (sha256 {hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]}), out dir {out}"
    end.update(src=src, position_check=position_check(recs), n_records=len(recs),
               assumptions=dict(OPEN_DPOSE=f"ASSUMED A1: {OPEN_DPOSE} m (position independence = MODEL, checked by position_check)",
                                families="ASSUMED A2: C, C_open, G (lattice), R (N_RANDOM=%d, seed %d) over the pre-grasp ranges of base_route.check_ranges; sampled, not proven between routes" % (N_RANDOM, RANDOM_SEED),
                                coverage="ASSUMED A3: a route is covered iff segments, |line|, |turn| <= the key's measured maxima",
                                pregrasp_poses="ASSUMED A4: the planned q_pre of the C (world, cell) pairs, cycled over G / R; tucked runs off-scene use claw opening 1.0",
                                existing="drive.GAP_S, END_SETTLE_S, monitors.ROUTE_TOL_*, smoke.LEVELS, base_route MAX_* / STEP_*, clearance 5 mm (ASSUMED, not new)"))
    unl.update(src=src, assumptions=dict(accel_box="ASSUMED A5: a_lin = max(route peak, stop peak) (G0b had route peaks only); a_lin_route / a_lin_stop recorded separately"))
    _atomic(out / "CARD_end_error.json", json.dumps(end, indent=1))
    _atomic(out / "CARD_unloaded.json", json.dumps(unl, indent=1))
    _atomic(out / "runs.jsonl", "".join(json.dumps(r, default=float) + "\n" for r in recs))
    if end_path is not None:
        _atomic(Path(end_path), json.dumps(end, indent=1))
        _atomic(Path(end_path).with_name("runs.jsonl"), "".join(json.dumps(r, default=float) + "\n" for r in recs))
    if unloaded_path is not None:
        _atomic(Path(unloaded_path), json.dumps(unl, indent=1))
    return end, unl


def print_table(end, unl):
    print("key        valid   n  n_ref  dx_mm   dy_mm   dyaw_deg  U_kinds")
    for k, e in end["per"].items():
        b = e.get("box")
        nref = sum(sum(v.values()) for v in (e["n_sweep_refused"], e["n_range_refused"]))
        print(f"{k:10s} {str(e['valid']):5s} {e['n']:4d} {nref:4d}  " + (f"{1e3 * b['dx_m'][1]:6.2f}  {1e3 * b['dy_m'][1]:6.2f}  {b['dyaw_deg'][1]:7.3f}" if b else "   -       -        -") + f"  {e['U_kinds']}  err={sum(e['n_error'].values())}")
    pc = end["position_check"]
    print(f"position_check n_pairs={pc['n_pairs']} max_abs_diff={pc['max_abs_diff']}")
    for a, v in unl["arms"].items():
        for lv, u in v["per_level"].items():
            print(f"unloaded {a}/{lv}: n={u['n']} stops={u['n_stops']} a_lin={u['a_lin']} alpha={u['alpha']} (route {u['a_lin_route']}, stop {u['a_lin_stop']})")


def recheck(out, k=3, seed=0) -> list:
    """re-run k random stored driven records (the first level of their job) and compare err / route accel with the stored ones; deterministic sim: every diff must be 0."""
    out = Path(out)
    poses = json.loads((out / "poses.json").read_text())
    J = {j["job_id"]: j for j in jobs()}
    recs = [r for r in load_records(out) if r.get("status") == "ok" and r["job_id"] in J]
    rng = random.Random(seed)
    res = []
    for r in rng.sample(recs, min(k, len(recs))):
        job = dict(J[r["job_id"]], levels=[r["level"]])
        r2 = run_one(job, r["level"], poses)
        d = max([abs(r["err"][a] - r2["err"][a]) for a in AXES3] + [abs((r["a_lin_route"] or 0) - (r2["a_lin_route"] or 0)), abs((r["alpha_route"] or 0) - (r2["alpha_route"] or 0))])
        res.append(dict(job_id=r["job_id"], level=r["level"], max_abs_diff=d))
        print(f"recheck {r['job_id']} {r['level']}: max |diff| {d:.3g}", flush=True)
    return res


def main(argv=None):
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    os.environ.setdefault("BIMANUAL_NO_NETWORK", "1")
    ap = argparse.ArgumentParser(prog="end_error_card")
    ap.add_argument("cmd", choices=("prep", "run", "aggregate", "recheck", "all"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--levels", default=",".join(LEVELS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--install", action="store_true")
    ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args(argv)
    out = Path(a.out)
    fam, arms, lv = a.families.split(","), a.arms.split(","), a.levels.split(",")
    if a.cmd == "prep":
        prep_poses(out, a.procs)
    elif a.cmd in ("run", "all"):
        measure(out, a.procs, fam, arms, lv, a.limit)
    if a.cmd in ("aggregate", "all"):
        end, unl = write_cards(out, END_CARD if a.install else None, UNLOADED_CARD if a.install else None)
        print_table(end, unl)
    if a.cmd == "recheck":
        recheck(out, a.k)


if __name__ == "__main__":
    sys.exit(main())
