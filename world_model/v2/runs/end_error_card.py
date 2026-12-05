"""runs/end_error_card.py -- MEASURED base end-pose error box of the PRE-GRASP base move + MEASURED unloaded base card (P0-6).  SIMULATION ONLY, CPU, no network, no LLM, no hardware.

Two cards come out of the same runs (design: scratchpad/design/E1_measure.md; owner amendments 11-20 listed below):
  END card       core/results.BASE_END_ERROR_CARD   one box per (arms, cmd): the base end pose after the pre-grasp drive minus the COMMANDED end pose.  Read by adapters/grasp_rows.
  UNLOADED card  core/results.BASE_UNLOADED_CARD   per arms, per cmd: achieved peak a_lin / alpha of the unloaded base (route and stop peaks) and the stop fields
                 (same names as the loaded stop card, so rule1_contents.base_stop_card validates a per-arms sub-card).  Read by adapters/base_tip_model.accels_unloaded / unloaded_stop_card.

Error definition (both cards): err = end pose - BR.route_end(base_sweep.start_pose(run world), route); the end pose is read after drive.run returns (last rest gap + END_SETTLE_S);
dyaw wrapped to [-180, 180) deg; world frame.  The drive is the executor's own (`_pre_base_segment` phases: jpath to q_pre for arms = pregrasp, then base_move at the command box), no finish
correction afterwards (none exists: the grasp starts from wherever the base stopped).

Route families (the error box is for the PRE-GRASP move only; the carry route is not consumed by this card):
  C       the 23 compiled (world, cell, arms) combos of the 11-20 approach scan at the SCENE pose, executor phases, stops ON (the stop fields of the unloaded card come from these)
  C_open  the same routes / arm poses with the base start moved to OPEN_DPOSE, stops OFF (= the position check: err(C) must equal err(C_open))
  G       the grasp-alternatives base lattice (dx, dy -0.20..0.20 step 0.05 m, dyaw -15..15 step 5 deg, minus the origin = 566 offsets) as continuation routes, driven from OPEN_DPOSE
  R       N_RANDOM seeded random routes inside the pre-grasp ranges base_route.check_pre accepts (base_route.check_ranges: segments, |line|, |turn|), driven from OPEN_DPOSE
  Every route is swept first (the call BR.check_pre makes); a route below the clearance limit is `sweep_refused`, one outside the ranges `range_refused`: both are counted, not driven, not in n.
  One box per (arms, cmd) over all families; the per-family maxima are in the card for information only (`by_family`).

Validity per key "arms/<cmd:g>": every driven run has U_kinds within OK_KINDS = {route_unfinished, wheel_liftoff} (an end error is an observation; USER 11-22: a back-wheel hover, one support edge off the floor with the base level, is not a failure;
the card counts the hover runs per key as n_hover).  Any other U kind (claw_payload, a contact, ...) makes the
key invalid: the box is not offered and grasp_rows fails closed for it.  Coverage: a plan route is covered iff its segment count and every |line| / |turn| are within the key's measured maxima.

Labels (AGENTS.md bounds rule).  MEASURED: every number in the cards (deterministic sim, `noise_model` none; n = distinct (world, route, arms, cmd) runs; max over n, guarantee "sampled", NOT a bound).
ASSUMED (new, raised to the user): OPEN_DPOSE (A1), the route families / N_RANDOM / RANDOM_SEED / the lattice (A2), the coverage rule (A3), the pregrasp arm pose sample = the planned q_pre of the C
(world, cell) pairs cycled over G / R (A4), the accel box includes the stop peaks a = max(route, stop) (A5).  ASSUMED (existing, not new): drive.GAP_S, END_SETTLE_S, monitors.ROUTE_TOL_*,
carry BASE_STOP_MAX_S, core/base_box, base_route MAX_* / STEP_*, clearance 5 mm.  MODEL: the position-independence of the base dynamics on the open floor (checked by `position_check`).

CLI (python -m world_model.v2.runs.end_error_card ...):
  prep       --out DIR --procs N                    the 16 approach plans -> DIR/poses.json
  run        --out DIR --procs N [--families C,C_open,G,R] [--arms tucked,pregrasp] [--cmds 0.25,0.5,...] [--limit K]     one DIR/runs/<job_id>.json per job (resume: existing files are skipped)
  aggregate  --out DIR [--install | --install-path-dev]                  DIR/CARD_end_error.json, DIR/CARD_unloaded.json, DIR/runs.jsonl; --install also writes END_CARD / UNLOADED_CARD (owner decides; a PARTIAL out dir would replace the whole card: use --install-path-dev then: merges only per-key path_dev)
  PATH deviation (11-21): every driven run also records path_lat_max_m / path_yaw_max_deg / path_dev_max_m (= max over route steps of lat + |dyaw| R, R MODEL) / path_R_m vs the dense planned pose sequence
  (BR.route_poses, the poses the sweep checks); per key the card gets `path_dev` (max over n, p50, p95).  base_route.check_pre reads path_dev.dev_max_m as the tracking margin.
  LOADED (11-21): `run --arms loaded --families T,R,G` drives the CARRY (CarryEpisode start="held", crate welded, lifted by the plan's zc, then the route at the command box) on the open floor (robot + load
  translated by OPEN_DPOSE); one job = (E1 world, route, contents variant of LOADED_VARIANTS); keys "loaded:box_bookcase/<cmd:g>" with box, valid, covered, path_dev (R includes the load geoms).
  The payload feed-forward = the true contents mass (probe not modelled).  `aggregate --install-keys` ADDS keys absent from the installed card (never alters one).
  aggregate --refilter (USER 11-22): re-apply the CURRENT admission filter (static claw row + claw_dynamic at the key's command) to the stored loaded records, no driving: a refused (variant, cmd) becomes not_admitted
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

import mujoco
import numpy as np

import world_model.v2.core.base_box as BX
from world_model.v2.core import results as RES
from world_model.v2.backends import base_route as BR

DEFAULT_TASK = "box_bookcase"
TASK = DEFAULT_TASK         # the task of the LOADED family (a loaded key is "loaded:<TASK>/<cmd:g>"); set_task() changes it


def set_task(name):
    """select the loaded-family task (a TaskDef name: its world, route and goal support); box_bookcase = the default.  A job / record carries `task` only when it is not the default."""
    global TASK
    TASK = str(name)
BASE_MOVE_WORLDS_BY_TASK = {                         # task -> the base-move worlds whose pre-grasp plan compiled in the 11-20 approach scan (scanB)
    "box_bookcase": (5, 6, 22, 24, 29, 31, 41),
}


def base_move_worlds(task):
    """the base-move worlds of `task`; a task without an entry raises (the scan was run for the listed tasks only)."""
    if task not in BASE_MOVE_WORLDS_BY_TASK:
        raise KeyError(f"no base-move worlds for task {task!r}; have {sorted(BASE_MOVE_WORLDS_BY_TASK)}")
    return BASE_MOVE_WORLDS_BY_TASK[task]


BASE_MOVE_WORLDS = BASE_MOVE_WORLDS_BY_TASK[DEFAULT_TASK]      # the default task's table
COMPILED = (                                         # (world, (dx_m, dy_m, dyaw_deg), arms) that compiled in that scan (status "compiles")
    (5, (0, 0, -15), "tucked"), (5, (0, 0, -10), "tucked"), (5, (0.05, 0, -5), "tucked"), (5, (0.05, 0, 0), "tucked"), (5, (0.05, 0, 0), "pregrasp"), (5, (0.05, 0, 5), "tucked"),
    (6, (0.05, 0, 0), "tucked"), (6, (0.05, 0, 0), "pregrasp"), (22, (0.05, 0, 0), "tucked"), (22, (0.05, 0, 0), "pregrasp"), (24, (0.05, 0, 0), "tucked"), (24, (0.05, 0, 0), "pregrasp"),
    (29, (0.05, 0, -5), "tucked"), (29, (0.05, 0, 0), "tucked"), (29, (0.05, 0, 0), "pregrasp"),
    (31, (0, 0, 5), "tucked"), (31, (0, 0, 15), "tucked"), (31, (0.05, 0, -10), "tucked"), (31, (0.05, 0, -5), "tucked"), (31, (0.05, 0, 5), "tucked"),
    (41, (0, 0, 5), "tucked"), (41, (0.05, 0, -10), "tucked"), (41, (0.05, 0, -5), "tucked"))   # 23 = 18 tucked + 5 pregrasp
GRID_DXY_M = tuple(round(-0.20 + 0.05 * i, 2) for i in range(9))
GRID_DYAW_DEG = (-15, -10, -5, 0, 5, 10, 15)         # = the 2026-11-20 grasp-alternatives base grid
APPROACH_CMD = 0.25                                  # ASSUMED: the command of the stand-in plan that only computes the approach pose (approach_for does not read it)
OPEN_DPOSE = (0.0, 3.0, 0.0)                         # ASSUMED A1: base start moved 3 m along world +y (open floor); every route sweep-checked there
N_RANDOM, RANDOM_SEED = 100, 20261120                # ASSUMED A2: sampling choices
DT = 0.005                                           # = carry.DT (checked by the gate test)
STOP_STRIDE_S = 0.25                                 # = drive.BRANCH_PERIOD_S, the executor's branch grid (checked by the gate test)
ACC_SMOOTH = 10                                      # = smoke.G0Monitor.SMOOTH: 10 steps = 0.05 s moving average (checked by the gate test)
WIN = 10                                             # control steps per achieved-acceleration estimate of a stop (measure_base_stop.py WIN; MEASUREMENT window, not a bound)
CMDS, ARMS = BX.CARD_GRID, ("tucked", "pregrasp")      # CMDS: the card commands (core/base_box.CARD_GRID); the MPC drives every route at box_of(cmd)
FAMILIES = ("C", "C_open", "G", "R")
ALL_ARMS, ALL_FAMILIES = ARMS + ("loaded",), FAMILIES + ("T",)    # "loaded" (11-21): the carry drive, the crate welded to the claws and riding; family T = the task's nominal carry route (loaded only)
G_SAMPLE_LOADED, R_SAMPLE_LOADED, G_SAMPLE_SEED = 200, 200, 20261121   # ASSUMED (owner 11-21): the loaded G and R families are seeded subsamples of this many of their jobs ("sampled subset")
LOADED_GRID_KG = (0.5, 2.5, 4.5)                        # ASSUMED grid inside the prior mass range 0.5..5.0 kg (TaskDef.prior); the heaviest end 5.0 is not driven (claw payload cap ~5.1 kg total)
# kg at the COM centre; 4.5 kg also at the two diagonal horizontal corners (+hx, +hy), (-hx, -hy) of the prior COM box (ASSUMED sampled variants)
LOADED_VARIANTS = ("m0.5", "m2.5", "m4.5", "m4.5++", "m4.5--")
OK_KINDS = frozenset({"route_unfinished", "wheel_liftoff"})   # USER 11-22: a back-wheel hover with a level base is not a failure
RESULTS = Path(__file__).resolve().parents[1] / "nero" / "results"
END_CARD = RES.BASE_END_ERROR_CARD                                   # None until measured with the MPC; = backends/base_route card path
UNLOADED_CARD = RES.BASE_UNLOADED_CARD                             # None until measured with the MPC; = backends/base_tip_model card path
FILTER_TXT = "0.05 s moving average (10 steps) of the finite-differenced base-centre velocity, then differenced (smoke.G0Monitor.finalize); stop peaks use the same filter with the 22 poses before the branch prepended"
AXES3 = ("dx_m", "dy_m", "dyaw_deg")


# ------------------------------------------------------------------------------------------------------------------------------ pure functions (no physics)
def rel_dir(p) -> str:
    """repo-relative form of a card directory: the part of the path from "world_model/v2/" on (an absolute worktree path never goes into a card); a path without it is returned as given."""
    s = str(Path(p))
    i = s.find("world_model/v2/")
    return s[i:] if i >= 0 else s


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


def path_deviation(plan, route, series, R) -> dict:
    """PATH deviation of the simulated base-centre series `series` (N, 3) from the planned dense pose sequence `plan` = BR.route_poses(start_plan, route) ([(seg, x, y, yaw)], the poses the sweep checks).
    Per step: the nearest planned pose (metric sqrt(d_xy^2 + (R dyaw)^2), the swept-geometry distance), then lat = distance perpendicular to the route direction at that pose (line: the heading; shift: heading + 90 deg;
    turn = in place, no direction: the full xy distance) and |dyaw| (wrapped).  R (MODEL) = max horizontal distance from the base rotation centre of the robot geoms the sweep checks, at the run's arm pose.
    -> dict(path_lat_max_m, path_yaw_max_deg, path_dev_max_m = max over steps of lat + |dyaw| R (the largest displacement of any robot point vs the planned pose; chord <= r dyaw), path_off_max_m = max of
    |d_xy| + |dyaw| R (information: also counts the along-route offset, e.g. an overshoot past the route end), path_R_m, n_path_steps)."""
    P = np.asarray([[x, y, yaw] for _, x, y, yaw in plan], float)
    kinds = [route[min(int(seg), len(route) - 1)][0] for seg, *_ in plan]
    hd = P[:, 2] + np.array([math.pi / 2 if k == "shift" else 0.0 for k in kinds])
    line = np.array([k != "turn" for k in kinds])
    S = np.asarray(series, float).reshape(-1, 3)
    lat_m = yaw_m = dev_m = off_m = 0.0
    for a in range(0, len(S), 256):
        s = S[a:a + 256]
        dxy = s[:, None, :2] - P[None, :, :2]
        dyw = (s[:, None, 2] - P[None, :, 2] + math.pi) % (2 * math.pi) - math.pi
        d = np.hypot(np.hypot(dxy[..., 0], dxy[..., 1]), R * dyw)
        j = np.argmin(d, axis=1)
        i = np.arange(len(s))
        dx, dy, dw = dxy[i, j, 0], dxy[i, j, 1], np.abs(dyw[i, j])
        lat = np.where(line[j], np.abs(-dx * np.sin(hd[j]) + dy * np.cos(hd[j])), np.hypot(dx, dy))
        lat_m, yaw_m = max(lat_m, float(lat.max())), max(yaw_m, float(dw.max()))
        dev_m, off_m = max(dev_m, float((lat + dw * R).max())), max(off_m, float((np.hypot(dx, dy) + dw * R).max()))
    return dict(path_lat_max_m=lat_m, path_yaw_max_deg=math.degrees(yaw_m), path_dev_max_m=dev_m, path_off_max_m=off_m, path_R_m=float(R), n_path_steps=int(len(S)))


def path_dev_entry(runs, tag) -> dict | None:
    """per-key `path_dev` of a card from the driven runs that carry the path_* fields (None when none does: an old card stays readable)."""
    Q = [r for r in runs if r.get("path_dev_max_m") is not None]
    if not Q:
        return None
    dv = np.array([r["path_dev_max_m"] for r in Q], float)
    Fin = [r for r in Q if "route_unfinished" not in r.get("U_kinds", [])]
    return dict(lat_max_m=max(r["path_lat_max_m"] for r in Q), yaw_max_deg=max(r["path_yaw_max_deg"] for r in Q), R_m=max(r["path_R_m"] for r in Q), dev_max_m=float(dv.max()), dev_max_finished_m=(max(r["path_dev_max_m"] for r in Fin) if Fin else None), n_finished=len(Fin), n=len(Q),
                p50_dev_m=float(np.percentile(dv, 50)), p95_dev_m=float(np.percentile(dv, 95)), off_max_m=max(r["path_off_max_m"] for r in Q), statistic="max over n", tag=tag,
                def_="dev = max over steps of lat + |dyaw| * R: lat = distance from the nearest planned pose of the dense sweep sequence, perpendicular to the route direction (turn: full xy); R (MODEL) = max horizontal "
                     "distance of the swept robot geoms from the base rotation centre at the run's arm pose; route phase only; sim base pose; no sensing / hardware")


def stop_record(p0, v_cmd, caps, poses, log, hist=(), U=(), in_R=None) -> dict:
    """one counterfactual stop (the measure_base_stop.py runner math).  p0 / v_cmd = base pose and rate-limited body twist command at the branch; caps = (v, a, w, alpha) of the command box;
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
    """n seeded random routes inside the pre-grasp ranges (BR.check_ranges): 1..CARD_ROUTE_SEGMENTS segments, kind uniform line / turn, line U[-MAX_LINE_M, MAX_LINE_M],
    turn U[-MAX_TURN_DEG, MAX_TURN_DEG], |line| >= BR.MIN_LINE_M and |turn| >= BR.MIN_TURN_DEG (redrawn otherwise).  Every route passes BR.check_ranges."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        route = []
        for _ in range(rng.randint(1, BR.CARD_ROUTE_SEGMENTS)):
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
        for k, v in route:                                  # `not (x <= max)`: a NaN value or max is refused, never passed
            if k in ("line", "shift") and not abs(float(v)) <= float(covered["line_m_max"]) + 1e-12:
                return f"|line| {abs(float(v)):g} m > measured max {covered['line_m_max']} m"
            if k == "turn" and not abs(float(v)) <= float(covered["turn_deg_max"]) + 1e-12:
                return f"|turn| {abs(float(v)):g} deg > measured max {covered['turn_deg_max']} deg"
    except (KeyError, TypeError, ValueError):
        return "covered malformed"
    return ""


def key_of(arms, cmd) -> str:
    """card key: "arms/<cmd:g>" (pre-grasp), "loaded:<task>/<cmd:g>" (the loaded carry drive)."""
    return f"loaded:{TASK}/{cmd:g}" if arms == "loaded" else f"{arms}/{cmd:g}"


def loaded_contents(world, label):
    """(contents_kg, contents_xy) of a loaded variant: kg = LOADED_GRID_KG (ASSUMED grid inside the prior), xy = the centre or a horizontal corner (+-hx, +-hy) of the prior COM box the
    carry_cert.sample_world draws from (hx = box_outer_x / 2 - wall_t - 0.04, hy = box_outer_y / 2 - wall_t - 0.06 for the world's own crate; 0.04 / 0.06 = the sim block half sizes: MODEL)."""
    hx = world.box_outer[0] / 2 - world.wall_t - 0.04
    hy = world.box_outer[1] / 2 - world.wall_t - 0.06
    kg = float(label[1:].rstrip("+-"))
    return kg, ((hx, hy) if label.endswith("++") else (-hx, -hy) if label.endswith("--") else (0.0, 0.0))


def loaded_worlds() -> list:
    """the E1 worlds of the loaded jobs: the distinct (world, compiled base offset (dx m, dy m, dyaw deg)) of COMPILED, sorted.  The nominal base pose has NO hold pose for these worlds (the pre-grasp base move
    exists for that: 11-20 approach scan, 0/15 IK solutions); the carry starts from the base pose the pre-grasp move reached = base_dpose of the compiled cell."""
    return sorted({(w, tuple(c)) for w, c, _ in COMPILED})


def loaded_jobs(families, cmds, g_sample=None, r_sample=None) -> list:
    """loaded-carry jobs (arms "loaded"), slow first (T, R, G); one job = (world, route, contents variant), all `cmds`.  R: the seeded random routes of random_routes() (= the carry route ranges:
    base_route.check_ranges is the one range set of pre-grasp and carry base_move); G: the grid offsets as continuation routes (small carry corrections, ASSUMED A2); T: the task's nominal carry route (stops ON,
    as C).  World = loaded_worlds()[j % n] (the E1 worlds with their compiled base offset), contents variant drawn from LOADED_VARIANTS, driven on the open floor (rigid translation OPEN_DPOSE of robot + load)."""
    from world_model.v2.core import tasks as TK
    out = []
    LW = loaded_worlds()
    mk = lambda fam, tag, wc, route, cell, ix, v, stops: dict(job_id=f"L{fam}-{tag}-{v}", family=fam, world=wc[0], wcell=list(wc[1]), cell=cell, route=route, arms="loaded", pose_ix=ix, open=True, stops=stops, variant=v,
                                                              cmds=list(cmds), **({} if TASK == DEFAULT_TASK else dict(task=TASK)))
    if "T" in families:
        rt = [list(x) for x in TK.task(TASK).routes[0][1]]
        for wc in LW:
            for v in LOADED_VARIANTS:
                out.append(mk("T", f"w{wc[0]:02d}_{wc[1][0]:g}_{wc[1][1]:g}_{wc[1][2]:g}", wc, rt, None, None, v, True))
    if "R" in families:
        R_ = [mk("R", f"{j:03d}", LW[j % len(LW)], [list(x) for x in r], None, j, v, False) for j, r in enumerate(random_routes()) for v in LOADED_VARIANTS]
        out += _subsample(R_, R_SAMPLE_LOADED if r_sample is None else int(r_sample), 1)
    if "G" in families:
        G = [mk("G", f"{j:04d}", LW[j % len(LW)], None, list(cell), j, v, False) for j, cell in enumerate(grid_offsets()) for v in LOADED_VARIANTS]
        out += _subsample(G, G_SAMPLE_LOADED if g_sample is None else int(g_sample), 2)
    return out


def _subsample(J, n, salt) -> list:
    """ASSUMED sampled subset: n of the jobs J (seed G_SAMPLE_SEED), kept in job order; n <= 0 or >= len(J): all."""
    if not 0 < n < len(J):
        return J
    keep = set(random.Random(G_SAMPLE_SEED).sample(range(len(J)), n))
    return [x for i, x in enumerate(J) if i in keep]


def base_tilt_deg(R0, R) -> float:
    """tilt [deg] of the base since its start: the angle between the WORLD-frame rotation R R0^T and the identity about the vertical, i.e. arccos((R R0^T)[2,2]) (as monitors.BaseMonitors.step and
    smoke.py).  The base body frame has a HORIZONTAL z axis (R0[2,2] ~ 0), so the body-frame form R0^T R gave tilt = the yaw turned (11-21 bug: tilt_max_deg = the first turn angle)."""
    return CR._tilt_deg(np.asarray(R, float) @ np.asarray(R0, float).T)


def pose_key(world, cell) -> str:
    return f"w{world:02d}_{cell[0]:g}_{cell[1]:g}_{cell[2]:g}"


def grid_offsets() -> list:
    return [(dx, dy, dyaw) for dx in GRID_DXY_M for dy in GRID_DXY_M for dyaw in GRID_DYAW_DEG if not (dx == 0 and dy == 0 and dyaw == 0)]


def jobs(families=FAMILIES, arms=ARMS, cmds=CMDS, g_sample=None, r_sample=None) -> list:
    """deterministic job list, slow first (C, R, C_open, G).  dict(job_id, family, world, cell | None, route | None, arms, pose_ix | None (pregrasp pose of G / R: index into the sorted
    pose keys), open, stops, cmds).  C / C_open: world, cell and arms from COMPILED; G: world = base_move_worlds(TASK)[j % n], cell = the lattice offset; R: the seeded route."""
    out = []
    for fam in ("C", "R", "C_open", "G"):
        if fam not in families:
            continue
        if fam in ("C", "C_open"):
            for w, cell, a in COMPILED:
                if a in arms:
                    out.append(dict(job_id=f"{fam}-{w:02d}_{cell[0]:g}_{cell[1]:g}_{cell[2]:g}-{a}", family=fam, world=w, cell=list(cell), route=None, arms=a, pose_ix=None,
                                    open=fam == "C_open", stops=fam == "C", cmds=list(cmds)))
        elif fam == "G":
            for j, cell in enumerate(grid_offsets()):
                for a in (x for x in arms if x in ARMS):
                    out.append(dict(job_id=f"G-{j:04d}-{a}", family="G", world=base_move_worlds(TASK)[j % len(base_move_worlds(TASK))], cell=list(cell), route=None, arms=a, pose_ix=j, open=True, stops=False, cmds=list(cmds)))
        else:
            for j, r in enumerate(random_routes()):
                for a in (x for x in arms if x in ARMS):
                    out.append(dict(job_id=f"R-{j:03d}-{a}", family="R", world=base_move_worlds(TASK)[j % len(base_move_worlds(TASK))], cell=None, route=[list(s) for s in r], arms=a, pose_ix=j, open=True, stops=False, cmds=list(cmds)))
    if "loaded" in arms:
        out = loaded_jobs(families, cmds, g_sample, r_sample) + out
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


REFUSED_STATUSES = ("sweep_refused", "range_refused", "approach_refused")


def aggregate(records, card_dir=None) -> tuple:
    """(end_card, unloaded_card) from run records (one per job x command; schemas in the module doc / the cards).  Driven runs (status "ok") enter n and the margins; sweep_refused / range_refused /
    error / approach_refused drives are counted (counts: n_total, n_error, n_refused) and any of them marks the key valid=False (its margins stay reported, readers treat it as a missing card)."""
    drv = [r for r in records if r.get("status") == "ok"]
    per, unl = {}, {}
    for arms in ALL_ARMS:
        for cmd in CMDS:
            R = [r for r in drv if r["arms"] == arms and r["base_cmd"] == cmd]
            allr = [r for r in records if r["arms"] == arms and r["base_cmd"] == cmd]
            cnt = lambda st: {f: n for f in ALL_FAMILIES for n in [sum(1 for r in allr if r["family"] == f and r.get("status") == st)] if n}
            if not allr:
                continue
            U = sorted({u for r in R for u in r["U_kinds"]})
            n_err_ = sum(1 for r in allr if r.get("status") == "error")
            n_ref_ = sum(1 for r in allr if r.get("status") in REFUSED_STATUSES)
            drops = dict(n_total=len(allr), n_error=n_err_, n_refused=n_ref_)          # a dropped drive is never silent: any error / refusal makes the key invalid
            e = dict(n=len(R), valid=bool(R) and set(U) <= OK_KINDS and not (n_err_ or n_ref_), counts=drops, U_kinds=U, n_hover=sum(1 for r in R if "wheel_liftoff" in r["U_kinds"]), n_sweep_refused=cnt("sweep_refused"), n_range_refused=cnt("range_refused"), n_error=cnt("error"),
                     n_approach_refused=cnt("approach_refused"))
            if arms == "loaded":                                                  # population = the drives the checker admits (owner 11-21): not_admitted jobs were not driven
                NA = [r for r in allr if r.get("status") == "not_admitted"]
                vcount = lambda rr: {v: n for v in LOADED_VARIANTS for n in [sum(1 for r in rr if r.get("variant") == v)] if n}
                e.update(n_not_admitted=vcount(NA), n_admitted=vcount(R), n_not_admitted_by_row={x: sum(1 for r in NA if r.get("row") == x) for x in sorted({r.get("row") for r in NA})})
                T_ = [r["tip"] for r in R if r.get("tip")]
                e["tip_recorded"] = dict(n_driven=len(T_), n_tip_refusing=sum(1 for t in T_ if not t["ok"]), min_margin=min((t["margin"] for t in T_ if t.get("margin") is not None), default=None),
                                         refusing_rows=sorted({n for t in T_ for n in t["refusing"]}), note="base rows at the key's command, RECORDED for the driven runs; NOT a filter (owner 11-21)")
            if R:
                errs = [r["err"] for r in R]
                e.update(box=_box(errs), signed=_signed(errs), covered=_route_stats([r["route"] for r in R]), max_along_lat_m=dict(along=max(abs(x["along_m"]) for x in errs), lat=max(abs(x["lat_m"]) for x in errs)),
                         by_family={f: dict(n=len(Rf), box=_box([r["err"] for r in Rf])) for f in ALL_FAMILIES for Rf in [[r for r in R if r["family"] == f]] if Rf})
            pdv = path_dev_entry(R, f"MEASURED {card_dir if card_dir is not None else '(out dir not given)'}") if R else None
            if pdv is not None:
                e["path_dev"] = pdv
            lx = sorted({r["lift_extra_m"] for r in R if r.get("lift_extra_m") is not None})
            if arms == "loaded" and lx:
                e["inputs"] = dict(task=TASK, lift_extra_m=lx[0] if len(lx) == 1 else lx, tag="ASSUMED (USER 11-23 approved layout T7CY3): the carry is driven at zc + lift_extra_m")
            per[key_of(arms, cmd)] = e
            # ---- unloaded card entry: ALL driven runs kept (as G0b); stop fields from the stops of the runs that had them
            if R and arms != "loaded":                                            # the loaded drive has its own keys; the UNLOADED card stays unloaded
                S = [s for r in R for s in r.get("stops", [])]
                u = dict(n=len(R), valid=e["valid"], counts=drops, n_stops=len(S), a_lin_route=_smax([r.get("a_lin_route") for r in R]), alpha_route=_smax([r.get("alpha_route") for r in R]),
                         a_lin_stop=_smax([s.get("a_g0") for s in S]), alpha_stop=_smax([s.get("alpha_g0") for s in S]), U_kinds_runs=U,
                         tilt_max_deg=_smax([r.get("tilt_max_deg") for r in R]), wheels_off_max=max((int(r.get("wheels_off_max", 0)) for r in R), default=0))
                a_l = [x for x in (u["a_lin_route"], u["a_lin_stop"]) if x is not None]
                al_ = [x for x in (u["alpha_route"], u["alpha_stop"]) if x is not None]
                u["a_lin"], u["alpha"] = (max(a_l) if a_l else None), (max(al_) if al_ else None)
                if S:
                    u.update(extra_overshoot_m=max(0.0, max(s["extra_lin"] for s in S)), extra_overshoot_rad=max(0.0, max(s["extra_ang"] for s in S)), settle_s=max(0.0, max(s["settle_s"] for s in S)),
                             T_s_max=max(s["T_s"] for s in S), n_not_at_rest=sum(1 for s in S if not s["at_rest"]), acc_peak_max=max(s["acc_peak"] for s in S), alpha_peak_max=max(s["alpha_peak"] for s in S),
                             extra_lateral_m=max(0.0, max(s["lat_drift_m"] for s in S)), extra_yaw_rad=max(0.0, max(s["yaw_drift_rad"] for s in S)), U_kinds=sorted({x for s in S for x in s["U"]}))
                unl.setdefault(arms, {})[f"{cmd:g}"] = u
    valid = {k: v for k, v in per.items() if v["valid"] and not k.startswith("loaded:")}      # the top-level box is the PRE-GRASP box
    end = dict(tag="MEASURED", n=sum(v["n"] for v in valid.values()), n_valid_keys=len(valid), n_keys=len(per),
               stat="symmetric max |error| over n driven runs per axis, per key arms/<cmd> (sampled; not a bound); top-level box = the max over the VALID keys, n = their sum", frame="world",
               error_def="end pose after drive.run (last rest gap + END_SETTLE_S) minus BR.route_end(base_sweep.start_pose(run world), route); dyaw wrapped to [-180, 180) deg; pre-grasp move only",
               noise_model="none: deterministic sim; n = distinct (world, route, arms, cmd) runs, no repeated trials",
               leaves_out="hardware; sensing; routes outside `covered`; routes the sweep refuses; starts other than at rest after settle; a finish correction after the drive (none exists); the carry route",
               per=per)
    if valid:
        end["box"] = {k: [-m, m] for k in AXES3 for m in [max(v["box"][k][1] for v in valid.values())]}
    ucard = dict(tag="MEASURED", statistic="max over n (not a bound)", filter=FILTER_TXT, runs_rule="all driven runs kept (as G0b), incl. route_unfinished",
                 noise_model="none: deterministic sim (n = distinct (world, route, arms, cmd) runs; stops = counterfactual base_stop every 0.25 s branch of the C runs)",
                 leaves_out="hardware; loaded base; routes outside the families run; stops of G / R / C_open runs (no stops there)",
                 arms={a: dict(q_arm="approach.TUCKED_Q" if a == "tucked" else "planned q_pre of the C (world, cell) pairs (POSES), cycled over G / R",
                               commands=sorted(unl.get(a, {}), key=float), per_cmd=unl.get(a, {})) for a in ARMS if a in unl})
    return end, ucard


# ------------------------------------------------------------------------------------------------------------------------------ physics
def _lazy():
    """heavy imports (mujoco, the scene)."""
    global SM, SMW, DR, CR, EX, AP, CCP, BSW, TK, CL, CC, MJ
    import mujoco as MJ
    from world_model.v2.robots.nero_arm import clearance as CL
    from world_model.v2.backends.carry import carry_cert as CC
    from world_model.v2.envs.table_behind import base_episode as SM
    from world_model.v2.envs.table_behind import worlds as SMW
    from world_model.v2.robots.yor_base import drive as DR
    from world_model.v2.backends.carry import carry as CR
    from world_model.v2.core import tasks as TK
    from world_model.v2.executor import executor as EX
    from world_model.v2.planners import approach as AP, closed_chain as CCP
    from world_model.v2.backends import base_sweep as BSW


def robot_radius(m, d, centre_xy, with_load=False) -> float:
    """R (MODEL): max horizontal distance [m] from `centre_xy` (the base rotation centre) of the collision-hull points of the robot geoms base_sweep.sweep checks (every collidable geom of the base tree: base, torso,
    arms, grippers, wheels), at the current arm / claw pose of `d`.  with_load: also the collidable geoms of every other free body (the carried crate + contents, group "load" of the loaded sweep,
    load_rides=True).  A geom type without a hull -> its origin distance + geom_rbound (an upper bound)."""
    base_b = m.body("base").id
    root = m.body_rootid[base_b]
    roots = {int(root)}
    if with_load:
        roots |= {int(m.jnt_bodyid[j]) for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and int(m.jnt_bodyid[j]) != int(base_b)}
    c = np.asarray(centre_xy, float)[:2]
    R = 0.0
    for g in range(m.ngeom):
        if int(m.body_rootid[m.geom_bodyid[g]]) not in roots or not (m.geom_contype[g] | m.geom_conaffinity[g]):
            continue
        xp, xm = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3)
        try:
            pts = xp[None, :] + CL._hull_pts(m, g)[0] @ xm.T
            R = max(R, float(np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]).max()))
        except NotImplementedError:
            R = max(R, float(math.hypot(xp[0] - c[0], xp[1] - c[1]) + m.geom_rbound[g]))
    return R


def cell_route(world, cell) -> tuple:
    """BR.continuation_route(p0, p0 + cell), p0 = base_sweep.start_pose(world) (exactly the 11-20 approach scan)."""
    _lazy()
    p0 = BSW.start_pose(world)
    return tuple((str(k), float(v)) for k, v in BR.continuation_route(p0, (p0[0] + cell[0], p0[1] + cell[1], p0[2] + math.radians(cell[2]))))


def _prep_one(a):
    k, world_i, cell = a
    _lazy()
    os.environ["BIMANUAL_NO_NETWORK"] = "1"
    w = SMW.behind_world(TASK, world_i)[1]
    route = cell_route(w, cell)
    try:
        wp = dataclasses.replace(CCP.WaypointPlan(("s0_lift",), ((0, 0, 0.03),), ("hold",)), grasp=(("same", None, 0.0),), pre_base=((route, APPROACH_CMD, "pregrasp"),))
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
    """world, route, arm pose, claw opening, phases prefix and the sweep filter of a job (command independent)."""
    _lazy()
    w_scene = SMW.behind_world(TASK, job["world"])[1]
    if job["arms"] == "loaded":
        return _setup_loaded(job, w_scene)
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


def _lift_zc(world) -> float:
    """lift height of the carry plan, MODEL = closed_chain.default_waypoint_form's zc for a point world: max(goal support top, start top) + CLEAR_M[box] - start top (truth backend).  Computed here,
    not by calling the planner (that plans the whole route, which fails from the compiled start pose; the lift does not depend on it)."""
    sup = BSW.supports(world)
    gs = float(sup[TK.task(TASK).goal_support]["top"])
    t0 = float(sup["counter"]["top"])
    return max(gs, t0) + float(CCP.CLEAR_M["box"]) - t0


def _setup_loaded(job, w_scene) -> dict:
    """loaded job: world = the E1 world with the contents variant (kg, COM xy); route = job route or the grid continuation route; lift zc; the ranges and the loaded sweep (load_rides=True, the crate at
    the lift height, arms at the world's hold pose: MODEL) on the OPEN floor (poses translated by OPEN_DPOSE) decide range_refused / sweep_refused."""
    kg, xy = loaded_contents(w_scene, job["variant"])
    world = dataclasses.replace(w_scene, contents_kg=kg, contents_xy=xy, base_dpose=tuple(float(v) for v in job["wcell"]))
    route = tuple((str(k), float(v)) for k, v in job["route"]) if job["route"] is not None else cell_route(w_scene, job["cell"])
    S = dict(world=world, route=route, jpath=None, claw=1.0, status="ok", loaded=True, contents_kg=kg, contents_xy=list(xy))
    errs = BR.check_ranges(route)
    if errs:
        return dict(S, status="range_refused", why="; ".join(errs))
    S["lift_extra_m"] = TK.task(TASK).lift_extra_m if TASK != DEFAULT_TASK else None      # the task's own plan lift above zc (v2); the default task drives zc as before
    S["zc"] = _lift_zc(world) + (0.0 if S["lift_extra_m"] is None else float(S["lift_extra_m"]))
    be = BR.default_backend()
    p0 = be.start_pose(world)
    p0 = (p0[0] + OPEN_DPOSE[0], p0[1] + OPEN_DPOSE[1], p0[2])
    r = be.sweep(world, BR.route_poses(p0, route), q_hold=be.hold_q(world), obj_off=(0.0, 0.0, S["zc"]), clearance_min=float(be.CLEARANCE_MIN), load_rides=True)
    S["sweep_min_dist_m"] = float(r["min_dist"])
    if r["min_dist"] < float(be.CLEARANCE_MIN):
        return dict(S, status="sweep_refused", why=f"loaded sweep min {r['min_dist'] * 1e3:.1f} mm < {be.CLEARANCE_MIN * 1e3:.1f} mm", pair=list(r["worst"]["pair"]))
    return S


_ADM = {}


def _contents_spec(world):
    """ObjectSpec of the variant as a POINT (c, c) with the sim block's COM (contents_xy, wall + half height) = the one the checker's rows evaluate."""
    from world_model.v2.backends.carry import probe as PR_
    com = (float(world.contents_xy[0]), float(world.contents_xy[1]), float(world.wall_t) + float(world.contents_half[2]))
    return PR_.interval_spec("box", float(world.contents_kg), float(world.contents_kg), com=com, world=world)


def admission(world, zc=None, cmd=None) -> dict | None:
    """the admission FILTER of a loaded variant (owner 11-21: the claw payload row; USER 11-22: plus the same row on the base motion of command `cmd`).  1) claw_payload: MODEL static two-claw lever split of the held crate
    (claws at +-world.grasp_y on the y axis): per-claw Fz = M g (gy +- yc) / (2 gy), M = box_mass + contents_kg, yc = contents_kg * contents_y / M; refused iff max Fz > F_cap = (E.PAYLOAD_KG - gripper subtree mass) g
    (the cap carry.py's strict_claw U uses).  2) cmd not None: claw_dynamic (adapters/base_envelope.claw_row = checks/base_motion.claw_dynamic_row, the row pick_command checks in production) on the variant as a
    point (c, c), the SAME MEASURED base-card acceleration boxes as base_tip at `cmd`; refused iff max per-claw |Fz| over the box > F_cap.
    This is NOT the planner's static_cell torque_payload row: that row needs a planned carry path, and the planner refuses every compiled start pose for the carry (arm vs counter at the start pose,
    the nominal route from the offset start sweeps the bookcase), so it cannot be evaluated here; the arm-torque part of it is not checked.  The base tip rows are NOT part of this filter (tip_info records them).  zc is unused
    (kept for the call signature).  -> None when admitted, else dict(row="claw_payload" | "claw_dynamic", margin [N], why)."""
    kg, xy = float(world.contents_kg), tuple(float(v) for v in world.contents_xy)
    kp = ("static", kg, xy, tuple(world.base_dpose), tuple(world.box_outer))
    if kp not in _ADM:
        g = float(CR.OB.G)
        M = float(world.box_mass) + kg
        yc, gy = kg * xy[1] / M, float(world.grasp_y)
        Fmax = M * g * (gy + abs(yc)) / (2 * gy)
        Fcap = float(BSW._episode(world).F_cap)
        _ADM[kp] = None if Fmax <= Fcap else dict(row="claw_payload", margin=float(Fcap - Fmax), why=f"per-claw static load {Fmax:.1f} N > cap {Fcap:.1f} N (M {M:.2f} kg, COM y {yc * 1e3:.1f} mm, MODEL lever split)")
    if _ADM[kp] is not None or cmd is None:
        return _ADM[kp]
    kd = ("dynamic", cmd, kg, xy, tuple(world.base_dpose), tuple(world.box_outer))
    if kd not in _ADM:
        from world_model.v2.backends import base_envelope as BE
        r = BE.claw_row(TASK, _contents_spec(world).contents, cmd, "measured", world)
        _ADM[kd] = None if r.ok else dict(row="claw_dynamic", margin=float(r.margin), why=f"{r.why} at cmd {cmd:g} (MODEL, MEASURED base card accel box)")
    return _ADM[kd]


def tip_info(world, cmd) -> dict:
    """the base rows at command `cmd` (backends/base_envelope.pick_command: base_tip, base_torque on the MEASURED base card; the carry rows' own function) on the variant as a point (c, c) with its COM.  RECORDED
    per run, NOT a filter (owner 11-21: a wider population can only enlarge the measured deviation).  -> dict(ok, margin = min Row margin, rows = {name: margin}, refusing = [names])."""
    from world_model.v2.backends import base_envelope as BE
    kg, xy = float(world.contents_kg), tuple(float(v) for v in world.contents_xy)
    kb = ("base", cmd, kg, xy, tuple(world.base_dpose), tuple(world.box_outer))
    if kb not in _ADM:
        _, rows = BE.pick_command(TASK, _contents_spec(world), (cmd,), "measured", world=world)
        r = rows[cmd]
        ms = {n: (None if x.margin is None else float(x.margin)) for n, x in r.items()}
        _ADM[kb] = dict(ok=all(x.ok for x in r.values()), margin=min((m for m in ms.values() if m is not None), default=None), rows=ms, refusing=[n for n, x in r.items() if not x.ok])
    return _ADM[kb]


def _shift_world(ep, dxy):
    """rigid translation of every free body (base tree, crate, contents) by dxy [m]: the loaded run on the open floor (the welds keep their relative poses)."""
    m, d = ep.m, ep.d
    for j in range(m.njnt):
        if m.jnt_type[j] == MJ.mjtJoint.mjJNT_FREE:
            a = m.jnt_qposadr[j]
            d.qpos[a:a + 2] += np.asarray(dxy, float)[:2]
    MJ.mj_forward(m, d)


def _stop_branch(state, cmd, stride=STOP_STRIDE_S):
    """branch(ep, t_rel) for drive.run: every round(stride / 0.25)-th call, snapshot -> the planner's backup [base_stop, hold 0.5 s] -> stop record -> restore."""
    every = max(1, int(round(stride / STOP_STRIDE_S)))
    bx = BX.box_of(cmd)
    caps = (bx.v, bx.a, bx.w, bx.alpha)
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


def run_one(job, cmd, poses, setup=None) -> dict:
    """drive one job at one command -> the run record (module doc).  `setup` = _setup(job, poses) (computed once per job)."""
    _lazy()
    S = setup or _setup(job, poses)
    base = dict(job_id=job["job_id"], family=job["family"], world=job["world"], cell=job["cell"], route=[list(s) for s in S["route"]], arms=job["arms"], pose_key=S.get("pose_key"), base_cmd=cmd, box=BX.as_dict(BX.box_of(cmd)), open=job["open"])
    if S["status"] != "ok":
        return dict(base, status=S["status"], why=S.get("why", ""))
    t0 = time.time()
    world, route = S["world"], S["route"]
    loaded = job["arms"] == "loaded"
    if loaded:
        tip = tip_info(world, cmd)                          # recorded, not a filter
        base = dict(base, tip=tip)
        adm = admission(world, cmd=cmd)
        if adm is not None:                                   # the claw payload / claw_dynamic row refuses: not driven, not in the key's box / path_dev / validity
            return dict(base, status="not_admitted", variant=job["variant"], contents_kg=S["contents_kg"], contents_xy=S["contents_xy"], **adm)
    if loaded:        # claws on the tabs, both welds on, payload feed-forward = the TRUE contents mass (the probe's reading is not modelled), strict per-claw payload row as same_worlds
        ep = CR.CarryEpisode(world, base="swerve", goal_support=TK.task(TASK).goal_support, start="held", m_hat=float(world.contents_kg), fric_comp=True, weld_solref=CC.WELD_STIFF, strict_claw=True)
        _shift_world(ep, OPEN_DPOSE)
        start_plan = tuple(float(a) for a in BSW.start_pose(world))
        start_plan = (start_plan[0] + OPEN_DPOSE[0], start_plan[1] + OPEN_DPOSE[1], start_plan[2])
    else:
        ep = CR.CarryEpisode(world, base="swerve", goal_support=TK.task(TASK).goal_support, start="free", m_hat=0.0, fric_comp=True, hold_q=S["q_start"], claw_open=S["claw"])
        start_plan = tuple(float(a) for a in BSW.start_pose(world))
    start_sim = [float(a) for a in ep.sb.pose()]
    state = dict(series=[], stop_poses=[], stops=[], in_stop=False, tilt=0.0, R=None)
    body = ep.m.body("base").id
    R0 = ep.d.xmat[body].reshape(3, 3).copy()               # the base body frame is not the world frame (its z axis is horizontal): see base_tilt_deg

    def hook(e):
        if not e.driver.active:
            return
        p = np.asarray(e.sb.pose(), float).copy()
        if state["in_stop"]:
            state["stop_poses"].append(p)
            return
        if state["R"] is None:                                              # first step of the route (jpath is over): R at the run's arm pose, once
            state["R"] = robot_radius(e.m, e.d, p[:2], with_load=loaded)
        state["series"].append(p)
        state["tilt"] = max(state["tilt"], base_tilt_deg(R0, e.d.xmat[body].reshape(3, 3)))
    ep.step_hooks.append(hook)
    pre = [("move", [0.0, 0.0, S["zc"]], CR.move_time(S["zc"], CR.E.A_NOM)), ("hold", 0.5)] if loaded else ([("jpath", S["jpath"][0], S["jpath"][1])] if S["jpath"] is not None else [])
    phases = pre + [("base_move", dict(route=[[k, v] for k, v in route], box=BX.as_dict(BX.box_of(cmd))))]
    branch = _stop_branch(state, cmd) if job["stops"] else None
    EX.run_phases(ep, phases, branch)
    r = ep.base_log[-1]
    end = [float(a) for a in r["end"]]
    a_lin, alpha = accel_peaks(np.array(state["series"]))
    nan = lambda x: None if not math.isfinite(x) else x
    pdev = path_deviation(BR.route_poses(start_plan, tuple((k, v) for k, v in route)), tuple((k, v) for k, v in route), state["series"], state["R"]) if state["series"] else {}
    if loaded:
        base = dict(base, variant=job["variant"], contents_kg=S["contents_kg"], contents_xy=S["contents_xy"], zc=S["zc"], **({} if S.get("lift_extra_m") is None else dict(lift_extra_m=S["lift_extra_m"])))
    return dict(base, status="ok", **pdev, start_plan=list(start_plan), start_sim=start_sim, end=end, end_plan=[float(a) for a in BR.route_end(start_plan, route)], err=end_error(start_plan, route, end),
                err_drv=end_error(start_sim, route, end), T_s=float(r["T_s"]), T_nom_s=float(r["T_nom_s"]), n_seg_timeouts=len(r["timeouts"]), U_kinds=sorted(ep.track["viol_all"] or {}), a_lin_route=nan(a_lin), alpha_route=nan(alpha),
                tilt_max_deg=state["tilt"], wheels_off_max=int(ep.bmon.max_off), slip_peak_mps=float(r.get("slip_peak_mps", 0.0)), sweep_min_dist_m=S.get("sweep_min_dist_m"),
                stops=state["stops"], n_steps=len(state["series"]), wall_s=round(time.time() - t0, 1))


def run_job(job, poses, out) -> list:
    """all commands of a job; writes out/runs/<job_id>.json atomically; an existing file is returned unchanged (resume); an exception is a record with status "error"."""
    f = Path(out) / "runs" / f"{job['job_id']}.json"
    if f.exists():
        return json.loads(f.read_text())
    set_task(job.get("task", DEFAULT_TASK))                                  # a worker process: the job names its task
    recs = []
    setup, serr = None, None
    try:
        setup = _setup(job, poses)
    except Exception as e:
        serr = repr(e)[:300]
    for cmd in job["cmds"]:
        try:
            if serr is not None:
                raise RuntimeError(serr)
            rec = run_one(job, cmd, poses, setup)
        except Exception as e:
            rec = dict(job_id=job["job_id"], family=job["family"], world=job["world"], cell=job["cell"], route=job["route"] or [], arms=job["arms"], base_cmd=cmd, open=job["open"], status="error", why=repr(e)[:300])
        recs.append(rec)                                                     # a command-independent refusal gives one (cheap) record per command
    if "task" in job:
        for r in recs:
            r["task"] = job["task"]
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


def measure(out, procs, families=FAMILIES, arms=ARMS, cmds=CMDS, limit=None, g_sample=None, r_sample=None):
    import multiprocessing as mp
    out = Path(out)
    if not (out / "poses.json").exists() and not (TASK != DEFAULT_TASK and tuple(arms) == ("loaded",)):      # the loaded jobs do not read the pre-grasp poses
        prep_poses(out, procs)
    poses = json.loads((out / "poses.json").read_text()) if (out / "poses.json").exists() else {}
    J = jobs(tuple(families), tuple(arms), tuple(cmds), g_sample, r_sample)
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
    """max |err(C) - err(C_open)| per axis over the matched (world, cell, arms, cmd) pairs (the MODEL claim: the base dynamics do not depend on where it stands; the sweep rules out contact)."""
    C = {(r["world"], tuple(r["cell"]), r["arms"], r["base_cmd"]): r for r in records if r["family"] == "C" and r.get("status") == "ok"}
    d = {k: 0.0 for k in AXES3}
    n = 0
    for r in records:
        if r["family"] != "C_open" or r.get("status") != "ok":
            continue
        c = C.get((r["world"], tuple(r["cell"]), r["arms"], r["base_cmd"]))
        if c is None:
            continue
        n += 1
        for k in AXES3:
            d[k] = max(d[k], abs(r["err"][k] - c["err"][k]))
    return dict(n_pairs=n, max_abs_diff=d, gate="1e-6 m / 1e-4 deg")


def refilter_records(records) -> list:
    """USER 11-22 pure post-processing (no driving): apply the CURRENT admission filter (static claw row + claw_dynamic at the record's command) to stored loaded records.  A driven (status "ok") loaded record whose
    (world, base offset, variant, cmd) the filter refuses becomes a "not_admitted" record (row / margin / why of the filter, `refiltered` = True, the drive's numbers dropped); a not_admitted record stays.
    The world of a record = the E1 world with the variant's contents and the compiled base offset of its job (loaded_jobs: the job id keys the offset).  Other records are returned unchanged."""
    _lazy()
    jobs_ = {j["job_id"]: j for j in loaded_jobs(("T", "R", "G"), CMDS, g_sample=0, r_sample=0)}
    wc = {}
    out = []
    for r in records:
        if r.get("arms") != "loaded" or r.get("status") != "ok":
            out.append(r)
            continue
        j = jobs_[r["job_id"]]
        k = (j["world"], tuple(j["wcell"]), j["variant"])
        if k not in wc:
            w0 = SMW.behind_world(TASK, j["world"])[1]
            kg, xy = loaded_contents(w0, j["variant"])
            wc[k] = dataclasses.replace(w0, contents_kg=kg, contents_xy=xy, base_dpose=tuple(float(v) for v in j["wcell"]))
        adm = admission(wc[k], cmd=r["base_cmd"])
        if adm is None:
            out.append(r)
        else:
            keep = {x: r[x] for x in ("job_id", "family", "world", "cell", "route", "arms", "pose_key", "base_cmd", "box", "open", "tip", "variant", "contents_kg", "contents_xy") if x in r}
            out.append(dict(keep, status="not_admitted", refiltered=True, **adm))
    return out


def write_cards(out, end_path=None, unloaded_path=None, refilter=False):
    """aggregate every out/runs/*.json -> out/CARD_end_error.json, out/CARD_unloaded.json, out/runs.jsonl; with paths also the installed cards.  refilter: apply the current admission filter to the stored loaded
    records first (refilter_records; the run files are not changed)."""
    out = Path(out)
    recs = load_records(out)
    set_task(next((r["task"] for r in recs if r.get("task")), DEFAULT_TASK))        # the loaded keys are named after the task of the records
    if refilter:
        recs = refilter_records(recs)
    end, unl = aggregate(recs, card_dir=rel_dir(out))
    src = f"runs/end_error_card.py (sha256 {hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]}), out dir {rel_dir(out)}"
    end.update(src=src, position_check=position_check(recs), n_records=len(recs),
               assumptions=dict(OPEN_DPOSE=f"ASSUMED A1: {OPEN_DPOSE} m (position independence = MODEL, checked by position_check)",
                                families="ASSUMED A2: C, C_open, G (lattice), R (N_RANDOM=%d, seed %d) over the pre-grasp ranges of base_route.check_ranges; sampled, not proven between routes" % (N_RANDOM, RANDOM_SEED),
                                coverage="ASSUMED A3: a route is covered iff segments, |line|, |turn| <= the key's measured maxima",
                                pregrasp_poses="ASSUMED A4: the planned q_pre of the C (world, cell) pairs, cycled over G / R; tucked runs off-scene use claw opening 1.0",
                                existing="drive.GAP_S, END_SETTLE_S, monitors.ROUTE_TOL_*, core/base_box, base_route MAX_* / STEP_*, clearance 5 mm (ASSUMED, not new)"))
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


def install_path_dev(out, end_path=END_CARD) -> list:
    """add per-key `path_dev` of out/CARD_end_error.json to the INSTALLED end card `end_path`, keeping every other field.  A key is only taken when the installed key exists and its error box equals the
    new one (the sim is deterministic: same routes -> same end errors; a mismatch means different runs, nothing is written).  -> the keys written."""
    new = json.loads((Path(out) / "CARD_end_error.json").read_text())
    old = json.loads(Path(end_path).read_text())
    keys = []
    for k, e in new["per"].items():
        if "path_dev" not in e:
            continue
        o = old["per"].get(k)
        if o is None or "box" not in o or any(abs(o["box"][a][1] - e["box"][a][1]) > 1e-9 for a in AXES3):
            raise ValueError(f"install_path_dev: key {k}: installed error box differs from {out} (or key missing): different runs, not merged")
        o["path_dev"] = dict(e["path_dev"], tag=f"MEASURED {rel_dir(out)}")
        keys.append(k)
    if keys:
        old["path_dev_src"] = f"path_dev of keys {keys} merged from {rel_dir(out)} (src {new.get('src')}); every other field is the 11-20 card"
        _atomic(Path(end_path), json.dumps(old, indent=1))
    return keys


def install_keys(out, end_path=END_CARD) -> list:
    """add the per-keys of out/CARD_end_error.json that are ABSENT from the installed card `end_path` (the loaded keys "loaded:<task>/<cmd:g>"); an existing key is never altered (a key present in both is
    skipped and reported, not merged).  Every other field of the installed card stays.  -> the keys added."""
    new = json.loads((Path(out) / "CARD_end_error.json").read_text())
    old = json.loads(Path(end_path).read_text())
    add = [k for k in new["per"] if k not in old["per"]]
    for k in add:
        old["per"][k] = new["per"][k]
        if "path_dev" in old["per"][k]:
            old["per"][k]["path_dev"]["tag"] = f"MEASURED {rel_dir(out)}"
    if add:
        old["keys_added_src"] = f"keys {add} added from {rel_dir(out)} (src {new.get('src')}); every existing key is untouched"
        _atomic(Path(end_path), json.dumps(old, indent=1))
    return add


def print_table(end, unl):
    print("key        valid   n  n_ref  dx_mm   dy_mm   dyaw_deg  U_kinds")
    for k, e in end["per"].items():
        b = e.get("box")
        nref = sum(sum(v.values()) for v in (e["n_sweep_refused"], e["n_range_refused"]))
        print(f"{k:10s} {str(e['valid']):5s} {e['n']:4d} {nref:4d}  " + (f"{1e3 * b['dx_m'][1]:6.2f}  {1e3 * b['dy_m'][1]:6.2f}  {b['dyaw_deg'][1]:7.3f}" if b else "   -       -        -") + f"  {e['U_kinds']}  err={sum(e['n_error'].values())}")
    pc = end["position_check"]
    print(f"position_check n_pairs={pc['n_pairs']} max_abs_diff={pc['max_abs_diff']}")
    for a, v in unl["arms"].items():
        for cx, u in v["per_cmd"].items():
            print(f"unloaded {a}/{cx}: n={u['n']} stops={u['n_stops']} a_lin={u['a_lin']} alpha={u['alpha']} (route {u['a_lin_route']}, stop {u['a_lin_stop']})")


def recheck(out, k=3, seed=0) -> list:
    """re-run k random stored driven records (the first command of their job) and compare err / route accel with the stored ones; deterministic sim: every diff must be 0."""
    out = Path(out)
    poses = json.loads((out / "poses.json").read_text())
    J = {j["job_id"]: j for j in jobs()}
    recs = [r for r in load_records(out) if r.get("status") == "ok" and r["job_id"] in J]
    rng = random.Random(seed)
    res = []
    for r in rng.sample(recs, min(k, len(recs))):
        job = dict(J[r["job_id"]], cmds=[r["base_cmd"]])
        r2 = run_one(job, r["base_cmd"], poses)
        d = max([abs(r["err"][a] - r2["err"][a]) for a in AXES3] + [abs((r["a_lin_route"] or 0) - (r2["a_lin_route"] or 0)), abs((r["alpha_route"] or 0) - (r2["alpha_route"] or 0))])
        res.append(dict(job_id=r["job_id"], base_cmd=r["base_cmd"], max_abs_diff=d))
        print(f"recheck {r['job_id']} {r['base_cmd']:g}: max |diff| {d:.3g}", flush=True)
    return res


def main(argv=None):
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    os.environ.setdefault("BIMANUAL_NO_NETWORK", "1")
    ap = argparse.ArgumentParser(prog="end_error_card")
    ap.add_argument("cmd", choices=("prep", "run", "aggregate", "recheck", "all"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--families", default=",".join(FAMILIES), help="pre-grasp: C,C_open,G,R; loaded: T,R,G")
    ap.add_argument("--arms", default=",".join(ARMS), help="tucked,pregrasp (default) | loaded (the carry drive, key loaded:box_bookcase/<cmd>)")
    ap.add_argument("--cmds", default=",".join(f"{x:g}" for x in CMDS), help="comma-separated base commands (default: core/base_box.CARD_GRID)")
    ap.add_argument("--task", default=DEFAULT_TASK, help="task of the loaded family (its world, route RB, goal support); key loaded:<task>/<cmd:g>")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--r-sample", type=int, default=None, help="loaded R family: seeded subsample of this many of its jobs (default 200; 0 = all)")
    ap.add_argument("--g-sample", type=int, default=None, help="loaded G family: seeded subsample of this many of its jobs (default 600; 0 = all); the E1 pre-grasp lattice is unchanged")
    ap.add_argument("--install", action="store_true")
    ap.add_argument("--install-keys", action="store_true", help="aggregate, then ADD the per-keys absent from the installed END_CARD (the loaded keys); existing keys are never altered")
    ap.add_argument("--install-path-dev", action="store_true", help="aggregate, then merge only the per-key path_dev into the installed END_CARD (other fields untouched; error boxes must match)")
    ap.add_argument("--refilter", action="store_true", help="aggregate: apply the CURRENT admission filter (static claw row + claw_dynamic at the command) to the stored loaded records (no driving; run files unchanged)")
    ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args(argv)
    set_task(a.task)
    out = Path(a.out)
    fam, arms, cmds = a.families.split(","), a.arms.split(","), [float(x) for x in a.cmds.split(",")]
    if a.cmd == "prep":
        prep_poses(out, a.procs)
    elif a.cmd in ("run", "all"):
        measure(out, a.procs, fam, arms, cmds, a.limit, None if a.g_sample is None else (a.g_sample or 10 ** 9), None if a.r_sample is None else (a.r_sample or 10 ** 9))
    if a.cmd in ("aggregate", "all"):
        if (a.install or a.install_keys or a.install_path_dev) and (END_CARD is None or (a.install and UNLOADED_CARD is None)):
            ap.error("core/results has no installed card path (BASE_END_ERROR_CARD / BASE_UNLOADED_CARD is None): set it first; the owner decides the install")
        end, unl = write_cards(out, END_CARD if a.install else None, UNLOADED_CARD if a.install else None, refilter=a.refilter)
        print_table(end, unl)
        if a.install_path_dev:
            print("install_path_dev:", install_path_dev(out))
        if a.install_keys:
            print("install_keys:", install_keys(out))
    if a.cmd == "recheck":
        recheck(out, a.k)


if __name__ == "__main__":
    sys.exit(main())
