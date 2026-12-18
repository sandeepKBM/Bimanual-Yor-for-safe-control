"""data/base_drift_data.py -- logged base drives for the drift regression (USER 2026-12-15 "Both, regression first").  SIMULATION ONLY, truth pose (no sensing model).

    python -m world_model.v2.data.base_drift_data gen   --out <dir> [--procs N] [--smoke] [--limit K]     # drives -> <dir>/drives/<id>.json (atomic, resume-safe), PREREG.md first, MANIFEST.sha256 at the end
    python -m world_model.v2.data.base_drift_data fit   --out <dir> [--coverage 0.95]                      # backends/base_drift_model.fit -> <dir>/MODEL.json + FIT.json
    python -m world_model.v2.data.base_drift_data table                                                    # the design table (n per cell)

Deviation measure = the RUN-TIME one (drive.py tube): dev = |dxy| + RHO_run |dyaw| against the TIME reference, RHO_run = max(plan lever = the MEASURED card lever, geometry lever of the drive).
Two designs: BUNDLE (the user's top commands: box_of(x), v = a = x, w = alpha = min(2x, 1.57)) and DECOUPLED (v, a, w, alpha drawn independently from absolute grids, so the regression can separate yaw rate and
accelerations from the xy speed).  Drives that stop or raise a flag are KEPT and labelled (meta.labels).
Two sources of drives, one trace format (robots/yor_base/drive.TRACE_COLS, 40 Hz, reference columns filled in both modes):
  ROUTE  open floor, the route follower (runs/end_error_card.run_one, called unchanged): unloaded base (tucked arms) and the crate welded to the claws with the card's mass levels, routes of the families
         straight / turn / arc-like (line+turn staircase) / direction change (line-turn-line, line-shift) / seeded random.
  TRACK  task-scene HPP carries (runs/hpp_wb_smoke.main, the plan's whole-body tracker, tube rows OFF: the drift of the plain tracker; the tube has its own rows and stop): the G0 (unloaded) and P1-P3 base
         records of box_stand worlds, at the top commands, with the world's crate mass replaced.  Plans come from the box_stand_pipeline_v2 drawn HPP solutions (not re-planned).
A "drive" = one episode record (one file); the train / calibration / test split is by drive id (backends/base_drift_model.split_of).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

from world_model.v2.core.types import PlanRefused

import contextlib

from world_model.v2.core import base_box as BX
from world_model.v2.core import results as RES

SPEEDS = (0.025, 0.05, 0.075, 0.1)            # ASSUMED (user list 2026-12-15): the top commands (box_of(x): v = a = x); 0.1 = core/base_box.ROUTE_CMD, the cap of a loaded drive
MASS_LEVELS = ("m0.5", "m2.5", "m4.5")        # = runs/end_error_card.LOADED_GRID_KG (the card's levels, kg at the COM centre)
ROUTE_TASKS = ("box_stand", "box_shelf")      # the crate geometry of the loaded route drives
LOAD_WORLDS = {"box_stand": (0, 1), "box_shelf": (0, 2)}      # drawn worlds with a hold pose (end_error_card.WORLDS_BY_TASK): world 1 of box_shelf has none (grasp_unreachable)
TRACK_WORLDS = (0, 1, 2, 3, 4)                # box_stand worlds with an HPP solution under SOLUTIONS
TRACK_KG = (0.5, 2.5, 4.5)                    # contents_kg of the tracked carries
DEC_V, DEC_A, DEC_W, DEC_ALPHA = SPEEDS, (0.025, 0.05, 0.1, 0.2), (0.05, 0.1, 0.2, 0.4), (0.1, 0.2, 0.4, 0.8)    # ASSUMED: the absolute grids of the DECOUPLED design (m/s, m/s^2, rad/s, rad/s^2), drawn independently
DEC_SEED, DEC_PER_CELL, DEC_ROUTE_LOADS, DEC_TRACK_KG, DEC_TRACK_PER_CELL = 20261216, 6, ("unloaded", "m4.5"), (0.5, 4.5), 3     # ASSUMED
STOP_FLAG_PREFIXES = ("base_", "shift_misaligned", "route_unfinished")      # U flags that mean the drive was stopped / aborted: label only, the drive is kept
RANDOM_SEED, N_RANDOM = 20261215, 8           # ASSUMED: the seeded random routes
SOLUTIONS = RES.BASE_DRIFT_PLANS      # <SOLUTIONS>/box_stand_w0<k>_clean/solution.json (complete: P1-P3 and G0-G2)
TRACK_PARTS = ("G0", "P1", "P2", "P3")        # the base-driving parts whose traces are kept
FIXED_ROUTES = {                              # [kind, amount] line / shift: m, turn: deg (end_error_card's route convention)
    "L+": [["line", 0.40]], "L-": [["line", -0.40]],
    "T+": [["turn", 90.0]], "T-": [["turn", -90.0]],
    "A+": [["line", 0.20], ["turn", 20.0], ["line", 0.20], ["turn", 20.0]],       # arc-like: a line-turn staircase (the route follower has no arc segment; true arcs come from the TRACK drives)
    "D90": [["line", 0.30], ["turn", 90.0], ["line", 0.30]],                      # travel direction changes by 90 deg across a stop, yaw turned
    "DS+": [["line", 0.30], ["shift", 0.30]], "DS-": [["line", 0.30], ["shift", -0.30]],       # travel direction changes by 90 deg at constant yaw (holonomic shift)
}


def random_routes(n=N_RANDOM, seed=RANDOM_SEED):
    """n seeded routes of 1..3 segments: line U(0.10, 0.40) m, shift U(0.10, 0.30) m, turn U(20, 90) deg, random sign (every route inside base_route.check_ranges)."""
    rng = random.Random(seed)
    out = {}
    for j in range(n):
        r = []
        for _ in range(rng.randint(1, 3)):
            k = rng.choice(("line", "shift", "turn"))
            a = rng.uniform(20, 90) if k == "turn" else rng.uniform(0.10, 0.40 if k == "line" else 0.30)
            r.append([k, round(rng.choice((-1, 1)) * a, 3)])
        out[f"R{j}"] = r
    return out


def _bundle_box(cmd):
    return BX.as_dict(BX.box_of(cmd))


def _draw_box(rng):
    return dict(v=rng.choice(DEC_V), a=rng.choice(DEC_A), w=rng.choice(DEC_W), alpha=rng.choice(DEC_ALPHA), src="decoupled draw (ASSUMED grids)")


def route_jobs():
    """[job dict] of the ROUTE source.  BUNDLE: every route x {unloaded, 3 masses on a crate of ROUTE_TASKS[i % 2]} x SPEEDS.  DECOUPLED: every route x DEC_ROUTE_LOADS (box_stand crate) x DEC_PER_CELL boxes drawn
    independently from the DEC_* grids.  The loaded world alternates over LOAD_WORLDS[task] (end_error_card.WORLDS_BY_TASK)."""
    routes = {**FIXED_ROUTES, **random_routes()}
    out = []
    for i, (rn, route) in enumerate(routes.items()):
        for load in ("unloaded",) + MASS_LEVELS:
            for ti, task in enumerate(ROUTE_TASKS if load != "unloaded" else ("box_stand",)):
                for cmd in SPEEDS:
                    w = LOAD_WORLDS[task][(i + ti) % 2]
                    out.append(dict(src="route", design="bundle", drive_id=f"R-{rn}-{load}-{task}-w{w}-c{cmd:g}", route_name=rn, route=route, load=load, task=task, world=w, cmd=cmd, box=_bundle_box(cmd)))
    rng = random.Random(DEC_SEED)
    for i, (rn, route) in enumerate(routes.items()):
        for load in DEC_ROUTE_LOADS:
            for k in range(DEC_PER_CELL):
                box = _draw_box(rng)
                out.append(dict(src="route", design="decoupled", drive_id=f"R-{rn}-{load}-box_stand-w{LOAD_WORLDS['box_stand'][i % 2]}-d{k}", route_name=rn, route=route, load=load, task="box_stand", world=LOAD_WORLDS["box_stand"][i % 2], cmd=box["v"], box=box))
    return out


def track_jobs():
    out = [dict(src="track", design="bundle", drive_id=f"T-w{w}-kg{kg:g}-c{c:g}", task="box_stand", world=w, contents_kg=kg, cmd=c, box=_bundle_box(c)) for w in TRACK_WORLDS for kg in TRACK_KG for c in SPEEDS]
    rng = random.Random(DEC_SEED + 1)
    for w in TRACK_WORLDS:
        for kg in DEC_TRACK_KG:
            for k in range(DEC_TRACK_PER_CELL):
                box = _draw_box(rng)
                out.append(dict(src="track", design="decoupled", drive_id=f"T-w{w}-kg{kg:g}-d{k}", task="box_stand", world=w, contents_kg=kg, cmd=box["v"], box=box))
    return out


def all_jobs():
    return route_jobs() + track_jobs()


def smoke_jobs():
    """5 drives: unloaded straight at 0.1, loaded turn at 0.05, loaded direction-change on a shelf crate at 0.075 (route source, bundle), one tracked carry at 0.1, one decoupled-box loaded route."""
    J = all_jobs()

    def route(rn, load, cmd, task="box_stand"):
        return next(j for j in J if j["design"] == "bundle" and j["src"] == "route" and j["route_name"] == rn and j["load"] == load and j["cmd"] == cmd and j["task"] == task)
    track = next(j for j in J if j["design"] == "bundle" and j["src"] == "track" and j["world"] == 1 and j["contents_kg"] == 2.5 and j["cmd"] == 0.1)
    dec = next(j for j in J if j["design"] == "decoupled" and j["src"] == "route" and j["route_name"] == "D90" and j["load"] == "m4.5")
    return [route("L+", "unloaded", 0.1), route("T+", "m2.5", 0.05), route("D90", "m4.5", 0.075, "box_shelf"), track, dec]


# ------------------------------------------------------------------------------------------------------------------------------ drives
def _atomic(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def _trace_load(tr):
    """the carried mass [kg] of a loaded drive: the trace's load_kg column (the weld / load bodies of the episode) at its max.  An UNLOADED phase is set to 0 by the caller: the column lists the crate even while it rests on the counter."""
    return float(np.nanmax(np.asarray(tr["rows"], float)[:, tr["cols"].index("load_kg")]))


def _trace_ok(tr):
    return tr is not None and tr.get("n", 0) > 10 and not tr.get("capped", False)


def _load_geoms(ep):
    """the carried bodies' collidable geoms (as clearance_probe.ClearanceProbe.for_episode: the carried bodies and their descendants, not mugs / contents)."""
    from world_model.v2.robots.yor_base import clearance_probe as CP
    m = ep.m
    carried = set(int(b) for b in ep.carried)

    def is_load(b):
        while b != 0:
            if b in carried:
                return True
            b = int(m.body_parentid[b])
        return False
    return [g for g in range(m.ngeom) if (m.geom_contype[g] | m.geom_conaffinity[g]) and is_load(int(m.geom_bodyid[g])) and not CP._skip_body(m, int(m.geom_bodyid[g]))]


@contextlib.contextmanager
def _box_patch(box):
    """core/base_box.box_of returns the job's box for the length of the drive (the route follower, the HPP timing and the executor all read the command box through box_of(cmd)); restored afterwards."""
    orig = BX.box_of
    cb = BX.CommandBox(v=float(box["v"]), a=float(box["a"]), w=float(box["w"]), alpha=float(box["alpha"]), src=str(box.get("src", "")))
    BX.box_of = lambda x, src=None: cb
    try:
        yield cb
    finally:
        BX.box_of = orig


def labels_of(flags, extra=None) -> dict:
    """a drive that stops or raises a flag is kept and labelled: stopped = any U flag that is a base stop / abort (STOP_FLAG_PREFIXES)."""
    fl = sorted(flags or [])
    return dict(flags=fl, stopped=any(f.startswith(STOP_FLAG_PREFIXES) for f in fl), **(extra or {}))


def run_route(job) -> dict:
    """one open-floor route drive through runs/end_error_card.run_one (unchanged); the trace is read off the episode's base_log (a recording CarryEpisode subclass catches the instance)."""
    from world_model.v2.backends import tube_clearance as TC
    from world_model.v2.runs import end_error_card as EC
    EC.set_task(job["task"])
    EC._lazy()
    held = []
    Base = EC.CR.CarryEpisode

    class Rec(Base):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            held.append(self)
    ej = dict(job_id=job["drive_id"], family="X", world=job["world"], cell=None, route=job["route"], arms="tucked" if job["load"] == "unloaded" else "loaded", pose_ix=None, open=True, stops=False,
              cmds=[job["cmd"]], task=job["task"], variant=None if job["load"] == "unloaded" else job["load"], wcell=[0.0, 0.0, 0.0])
    adm0, tip0 = EC.admission, EC.tip_info
    EC.CR.CarryEpisode = Rec
    # the admission rows read the MEASURED base-card acceleration box of a card command: a drive with its own box has no card -> the static claw row only, the base rows are not recorded
    EC.admission, EC.tip_info = (lambda world, zc=None, cmd=None: adm0(world, zc, None)), (lambda world, cmd: dict(note="not evaluated: no base card for this box"))
    try:
        with _box_patch(job["box"]):
            rec = EC.run_one(ej, job["cmd"])
    finally:
        EC.CR.CarryEpisode, EC.admission, EC.tip_info = Base, adm0, tip0
    meta = dict(job, status=rec.get("status"), why=rec.get("why"), T_s=rec.get("T_s"), T_nom_s=rec.get("T_nom_s"), U_kinds=rec.get("U_kinds"), end_err=rec.get("err"), box_used=rec.get("box"),
                contents_kg=rec.get("contents_kg"), start_plan=rec.get("start_plan"), path_off_max_m=rec.get("path_off_max_m"), path_dev_max_m=rec.get("path_dev_max_m"), tilt_max_deg=rec.get("tilt_max_deg"),
                wall_s=rec.get("wall_s"), labels=labels_of(rec.get("U_kinds"), dict(n_seg_timeouts=rec.get("n_seg_timeouts"))))
    out = dict(meta=meta, parts={})
    if rec.get("status") == "ok" and held and getattr(held[-1], "base_log", None):
        tr = held[-1].base_log[-1].get("trace")
        if _trace_ok(tr):
            try:
                card = TC.lever(job["task"], "G0" if job["load"] == "unloaded" else "P2")
            except Exception:  # noqa: BLE001
                card = 0.0
            geo = float(rec.get("path_R_m") or 0.0)      # MODEL end_error_card.robot_radius: the largest pivot-to-point distance of the robot (+ load) geoms at the run's arm pose
            out["parts"]["route"] = dict(kind="route", track=0, load_kg=0.0 if job["load"] == "unloaded" else _trace_load(tr), rho_card_m=card, rho_geo_m=geo, rho_m=max(card, geo),
                                         rho_tag="RHO_run = max(card lever MEASURED, geometry lever MODEL)", trace=tr)
    return out


def run_track(job) -> dict:
    """one task-scene HPP carry through runs/hpp_wb_smoke.main (tube rows off); the G0 / P1-P3 base records' traces are kept (one record per base-driving part).  The geometry lever of each part is read off
    the driver's start_track (the same call the tube uses: clearance_probe.rho_max_over_part)."""
    from world_model.v2.backends import tube_clearance as TC
    from world_model.v2.robots.yor_base import clearance_probe as CP
    from world_model.v2.robots.yor_base import drive as DR
    from world_model.v2.runs import hpp_wb_smoke as WS
    out_json = Path(os.environ.get("TMPDIR", ".")) / f"wb_{job['drive_id']}.{os.getpid()}.json"
    sol = Path(job["sol_dir"]) if job.get("sol_dir") else Path(SOLUTIONS) / f"box_stand_w{job['world']:02d}_clean"      # tube-on jobs (data/base_drift_tubeon) name their own plan folder
    meta = dict(job, solution=str(sol), solution_sha256=hashlib.sha256((sol / "solution.json").read_bytes()).hexdigest())
    out = dict(meta=meta, parts={})
    geo_log = []
    orig = DR.BaseDriver.start_track

    def start_track(self, refs, box, *a, **k):
        r = orig(self, refs, box, *a, **k)
        g = None
        if self.trk["moves"]:                                   # (unloaded, with the carried bodies' geoms): the part decides which one counts (G0 is unloaded, P1-P3 carry)
            g = (float(CP.rho_max_over_part(self.ep, refs, ())), float(CP.rho_max_over_part(self.ep, refs, _load_geoms(self.ep))))
        geo_log.append(g)
        return r
    DR.BaseDriver.start_track = start_track
    tube = int(job.get("tube", 0))
    orig_dm = TC.drift_model_file
    if tube:
        TC.drift_model_file = lambda: None          # the tube the data is collected UNDER is the card envelope (the regression is what this data fits: no circle, and its e_min refuses these plans)
    try:
        with _box_patch(job["box"]):
            WS.main(["--task", job["task"], "--world", str(job["world"]), "--nominal", str(int(job.get("nominal", 0))), "--solution-dir", str(sol), "--cmd", str(job["cmd"]), "--tube", str(tube), "--recheck", "0",
                     "--contents-kg", str(job["contents_kg"]), "--out", str(out_json)])
        res = json.loads(out_json.read_text())
    except PlanRefused as e:                        # a refusal is a result (the plan is not run), kept and labelled
        meta.update(status="refused", why=str(e)[:600], reason=e.info.get("reason"))
        return out
    except Exception as e:  # noqa: BLE001
        meta.update(status="error", why=repr(e)[:300])
        return out
    finally:
        DR.BaseDriver.start_track = orig
        TC.drift_model_file = orig_dm
        out_json.unlink(missing_ok=True)
    meta.update(status="ok", in_R=res.get("in_R"), viol_all=res.get("viol_all"), labels=labels_of(sorted((res.get("viol_all") or {}))))
    i = 0
    for pn, p in (res.get("parts") or {}).items():
        b = p.get("base")
        if b is None:
            continue
        gg = geo_log[i] if i < len(geo_log) else None            # start_track is called once per part with a base record, in part order
        geo = None if gg is None else gg[0 if pn == "G0" else 1]
        i += 1
        if pn in TRACK_PARTS and _trace_ok(b.get("trace")):
            try:
                card = TC.lever(job["task"], pn if pn in ("P1", "P2", "P3") else "G0")
            except Exception:  # noqa: BLE001
                card = TC.lever(job["task"], "P2")
            out["parts"][pn] = dict(kind="track", track=1, load_kg=0.0 if pn == "G0" else _trace_load(b["trace"]), rho_card_m=float(card), rho_geo_m=geo, rho_m=max(float(card), geo or 0.0),
                                    rho_tag="RHO_run = max(card lever MEASURED, geometry lever MODEL clearance_probe.rho_max_over_part)", pos_err_max_m=(b.get("pos_err_m") or {}).get("max"), trace=b["trace"],
                                    tube_info=None if not tube else dict(tube=b.get("tube"), clock_r_min=b.get("clock_r_min"), gate_min=b.get("gate_min"), stop_req=b.get("stop_req"), clock_T_s=b.get("clock_T_s"),
                                                                         plan_T_s=p.get("T"), plan_tube=(p.get("timing") or {}).get("tube")))
    meta["n_geo_calls"], meta["n_base_parts"] = len(geo_log), i
    return out


def _done(f: Path) -> bool:
    """resume: a drive file counts as done unless it is an `error` record (a transient failure is retried; a refusal is a result)."""
    try:
        return f.exists() and json.loads(f.read_text())["meta"].get("status") != "error"
    except Exception:  # noqa: BLE001
        return False


def run_drive(job, out) -> str:
    f = Path(out) / "drives" / f"{job['drive_id']}.json"
    if _done(f):
        return job["drive_id"]
    t0 = time.time()
    try:
        rec = run_route(job) if job["src"] == "route" else run_track(job)
    except Exception as e:  # noqa: BLE001
        rec = dict(meta=dict(job, status="error", why=repr(e)[:300]), parts={})
    rec["meta"]["wall_s_total"] = round(time.time() - t0, 1)
    _atomic(f, json.dumps(rec, default=float))
    return job["drive_id"]


def _worker(a):
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    os.environ["BIMANUAL_NO_NETWORK"] = "1"
    job, out = a
    t0 = time.time()
    did = run_drive(job, out)
    f = Path(out) / "drives" / f"{did}.json"
    st = json.loads(f.read_text())["meta"].get("status")
    print(f"{did}: {st} {time.time() - t0:.0f} s", flush=True)
    return did


def prereg(out, jobs, smoke=False):
    from collections import Counter
    c = Counter((j["src"], j["design"]) for j in jobs)
    cells = "\n".join(f"  - {k[0]} / {k[1]}: {v} drives" for k, v in sorted(c.items()))
    txt = f"""# PREREG base_drift_data ({'SMOKE ' if smoke else ''}written before the run, {time.strftime('%Y-%m-%d')})
Purpose: logged base drives for a data-driven drift model (backends/base_drift_model): dev = |dxy| + RHO_run |dyaw| of the measured pivot-centre pose against the TIME reference (the run-time measure of
robots/yor_base/drive.py's tube; not the nearest planned pose), predicted from the plan-side twist.  RHO_run = max(plan lever = the MEASURED card lever of backends/tube_clearance.lever, geometry lever = MODEL
clearance_probe.rho_max_over_part / end_error_card.robot_radius at the part's own arm pose and load).  Per part the three levers are stored (rho_card_m, rho_geo_m, rho_m).
SIMULATION ONLY, truth pose (no odometry / sensing model), deterministic sim.  Code: data/base_drift_data.py (git HEAD in CONFIG.json).

## Design (n = {len(jobs)} drives)
{cells}
- BUNDLE design = the user's top commands {list(SPEEDS)} [ASSUMED list], box_of(x): v = a = x, w = alpha = min(2x, 1.57).
- DECOUPLED design: v, a, w, alpha drawn independently (seeded, {DEC_SEED}) from the absolute grids v {list(DEC_V)}, a {list(DEC_A)} m/s^2, w {list(DEC_W)} rad/s, alpha {list(DEC_ALPHA)} rad/s^2 [ASSUMED grids], so the yaw rate and the
  accelerations are not tied to the xy speed.  ROUTE: every route x loads {list(DEC_ROUTE_LOADS)} x {DEC_PER_CELL} boxes; TRACK: worlds {list(TRACK_WORLDS)} x contents_kg {list(DEC_TRACK_KG)} x {DEC_TRACK_PER_CELL} boxes.  The pairwise
  correlation of the drawn box columns is printed by `table`.  The box is set for the whole drive by patching core/base_box.box_of (the follower, the HPP timing and the executor all read it there).
- ROUTE source (open floor, runs/end_error_card.run_one unchanged, the route follower; its time reference is logged by MPCFollower.ref_now): loads = unloaded (tucked arms, box_stand scene) + crate welded to the claws at
  {list(MASS_LEVELS)} kg contents (the card's LOADED_GRID_KG, COM centre) on box_stand AND box_shelf crates (bundle), box_stand crate (decoupled); routes = {sorted(FIXED_ROUTES)} + {N_RANDOM} seeded random (seed {RANDOM_SEED}).
  Families: straight L+/L-, turn T+/T- (90 deg), arc-like A+ (line-turn staircase: the follower has no arc segment), direction change D90 (line, turn 90, line) and DS+/DS- (line, sideways shift), random R0..R{N_RANDOM - 1}.
  The admission rows that read a MEASURED base-card box at a command are replaced by the static claw row only (a drive with its own box has no card).
- TRACK source (task scene, runs/hpp_wb_smoke.main, whole-body tracker of the HPP plan, tube rows OFF: the plain tracker's drift; genuine arcs / direction changes): box_stand worlds {list(TRACK_WORLDS)} (drawn, HPP solutions
  {SOLUTIONS}, not re-planned), bundle contents_kg {list(TRACK_KG)}; each gives a G0 (unloaded) and P1 / P2 / P3 base trace.
- Logged per drive: the trace (robots/yor_base/drive.TRACE_COLS, 40 Hz), metadata, labels (U flags, stopped).  Drives that stop or raise a flag are KEPT and labelled (meta.labels.stopped / flags); only a drive with no trace
  (error / refused) is not fitted.  The fit reports how many labelled drives each split holds.
## Split rule
By DRIVE (one file = one drive), not by step: sha256(drive_id) mod 10: 0-5 train, 6-7 calibration (split conformal), 8-9 test.  Fixed before the run; no tuning on test.
## Model and bound (backends/base_drift_model, version {'see MODEL.json'})
Windows W = 1.0 s, stride 0.5 s [ASSUMED]; features: xy speed, yaw rate, travel-direction change rate, xy acceleration, yaw acceleration, load x speed, tracker flag, speed^2; NNLS (non-negative) fit of the window max
deviation on the train drives; bound = fit + q, q = conformal quantile (coverage 0.95 [ASSUMED]) of the per-drive worst residual over the calibration drives; max residual and test coverage reported next to it.
Query: xy speed v is the candidate; the yaw rate, xy and yaw accelerations are held at the plan's box limits (as the planner keeps them while it lowers only v).
## Assumptions (ASSUMED unless tagged)
speed list; DEC_* grids and seeds; window length / stride; coverage 0.95; routes and random seed; TRACE_EVERY 5; exchangeability of the designed drives across the split (the bound is `sampled`, not a proof).
Load mass is the crate + contents at the COM centre only (corner COM variants m4.5++/-- are not driven).
"""
    (Path(out) / "PREREG.md").write_text(txt)


def manifest(out):
    out = Path(out)
    lines = []
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name not in ("MANIFEST.sha256",) and ".tmp" not in p.name:
            lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out)}")
    (out / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")
    return len(lines)


def _git_head():
    import subprocess
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def generate(out, procs, smoke=False, limit=None, jobs=None, prereg_fn=None):
    import multiprocessing as mp
    out = Path(out)
    (out / "drives").mkdir(parents=True, exist_ok=True)
    jobs = list(jobs) if jobs is not None else (smoke_jobs() if smoke else all_jobs())
    if limit:
        jobs = jobs[:int(limit)]
    if not (out / "PREREG.md").exists():
        (prereg_fn or prereg)(out, jobs, smoke)
    _atomic(out / "CONFIG.json", json.dumps(dict(argv=sys.argv, commit=_git_head(), smoke=smoke, n_jobs=len(jobs), speeds=SPEEDS, jobs=[j["drive_id"] for j in jobs]), indent=1))
    todo = [j for j in jobs if not _done(out / "drives" / f"{j['drive_id']}.json")]
    print(f"gen: {len(jobs)} drives, {len(jobs) - len(todo)} done, {len(todo)} to run, procs {procs}", flush=True)
    if procs <= 1:
        for j in todo:
            _worker((j, str(out)))
    else:
        with mp.Pool(procs, maxtasksperchild=3) as pool:
            for _ in pool.imap_unordered(_worker, [(j, str(out)) for j in todo]):
                pass
    n = manifest(out)
    print(f"gen: done, MANIFEST.sha256 {n} files", flush=True)


# ------------------------------------------------------------------------------------------------------------------------------ fit
def load_drives(out):
    """-> {drive_id: [(X, y, meta_part)]} windows of every kept part of every ok drive."""
    from world_model.v2.backends import base_drift_model as DM
    res, geo = {}, []
    for f in sorted((Path(out) / "drives").glob("*.json")):
        d = json.loads(f.read_text())
        if d["meta"].get("status") != "ok":
            continue
        Xs, ys = [], []
        for pn, p in d["parts"].items():
            X, y = DM.drive_windows(p["trace"], p["load_kg"], p["track"], p["rho_m"])
            if len(y):
                Xs.append(X)
                ys.append(y)
            if p["track"] and pn in ("P1", "P2", "P3"):          # the training geometry of the query: the HPP plans' own carry parts (the route staircases are not path geometry)
                c = DM.columns(p["trace"])
                P = np.stack([c["ref_x"], c["ref_y"], c["ref_yaw"]], 1)
                P = P[np.isfinite(P).all(1)]
                if len(P) > 2 and p["load_kg"] > 0:
                    geo.append(DM.path_geometry(P))
        if Xs:
            res[d["meta"]["drive_id"]] = (np.concatenate(Xs), np.concatenate(ys))
    return res, geo


def fit_out(out, coverage=0.95):
    from world_model.v2.backends import base_drift_model as DM
    drives, geo = load_drives(out)
    big = 1e9
    gmax = dict(ypm=min(max((g["ypm"] for g in geo), default=0.0), big), kdir=max((g["kdir"] for g in geo), default=0.0))
    loads = []
    for f in sorted((Path(out) / "drives").glob("*.json")):
        d = json.loads(f.read_text())
        if d["meta"].get("status") == "ok":
            loads += [p["load_kg"] for p in d["parts"].values() if p["track"]]
    lab = {"stopped": 0, "flagged": 0, "total": 0}
    spl = {}
    for f in sorted((Path(out) / "drives").glob("*.json")):
        d = json.loads(f.read_text())
        if d["meta"].get("status") != "ok" or d["meta"]["drive_id"] not in drives:
            continue
        L = d["meta"].get("labels") or {}
        sp = DM.split_of(d["meta"]["drive_id"])
        spl.setdefault(sp, {"drives": 0, "stopped": 0, "flagged": 0})
        spl[sp]["drives"] += 1
        spl[sp]["stopped"] += bool(L.get("stopped"))
        spl[sp]["flagged"] += bool(L.get("flags"))
    m = DM.fit(drives, coverage, meta=dict(labelled_by_split=spl, tasks=["box_stand"], parts=["P1", "P2", "P3"], data=str(out), n_drives=len(drives), load_max_kg=float(max(loads, default=0.0)), geometry_max=gmax,
                                           v_grid=list(DM.V_GRID), commit=_git_head(), speeds=list(SPEEDS)))
    DM.save(m, str(Path(out) / "MODEL.json"))
    (Path(out) / "FIT.json").write_text(json.dumps(m, indent=1))
    print(json.dumps({k: m[k] for k in ("n_train", "n_cal", "n_test", "q_m", "coverage", "coverage_attained", "cal_resid_max_m", "report")}, indent=1), flush=True)
    return m


def caps_out(out, ratio=None):
    """the kinodynamic caps by mass from the ROUTE drives of `out` -> <out>/KINO_CAPS.json (backends/base_kino_caps).  Masses outside the task prior are kept in the table but flagged."""
    from world_model.v2.backends import base_drift_model as DM
    from world_model.v2.backends import base_kino_caps as KC
    rows = {}
    nd = {}
    for f in sorted((Path(out) / "drives").glob("*.json")):
        d = json.loads(f.read_text())
        if d["meta"].get("status") != "ok" or d["meta"].get("src") != "route":
            continue
        for p in d["parts"].values():
            m = round(float(p["load_kg"]), 2)
            nd[m] = nd.get(m, 0) + 1
            for kind, lvl, r in KC.drive_rows(DM.columns(p["trace"]), d["meta"]["box_used"], m):
                rows.setdefault((m, kind, round(lvl, 4)), []).append(r)
    model = KC.derive(rows, KC.R_FOLLOW if ratio is None else ratio)
    model["n_route_drives_by_mass"] = {f"{k:g}": v for k, v in sorted(nd.items())}
    model["data"] = str(out)
    model["commit"] = _git_head()
    KC.save(model, str(Path(out) / "KINO_CAPS.json"))
    for m, t in model["table"].items():
        print("mass", m, "kg: n drives", nd.get(float(m)), {k: (t[k]["cap"], "UNMET" if t[k]["unmet"] else ("binds" if t[k]["binds"] else "top of data")) for k in KC.KINDS if k in ("a", "w", "alpha")}, flush=True)
    return model


def table():
    J = all_jobs()
    from collections import Counter
    c = Counter((j["src"], j["design"], j.get("load", f"kg{j.get('contents_kg')}")) for j in J)
    for k in sorted(c, key=str):
        print(k, c[k])
    print("total", len(J))
    B = np.array([[j["box"][k] for k in ("v", "a", "w", "alpha")] for j in J if j["design"] == "decoupled"])
    print("decoupled box columns (v, a, w, alpha) correlation:\n", np.round(np.corrcoef(B.T), 2))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("gen", "fit", "table", "caps"))
    ap.add_argument("--out", default=RES.BASE_DRIFT_DIR)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--coverage", type=float, default=0.95)
    a = ap.parse_args(argv)
    if a.cmd == "gen":
        generate(a.out, a.procs, a.smoke, a.limit)
    elif a.cmd == "fit":
        fit_out(a.out, a.coverage)
    elif a.cmd == "caps":
        caps_out(a.out)
    else:
        table()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
