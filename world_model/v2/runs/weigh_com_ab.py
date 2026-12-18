"""runs/weigh_com_ab.py -- the weigh_com A/B (A2 plan, step 6): does the measured contents-COM set admit more, and is anything it admits unsafe in the sim?  SIMULATION ONLY.

  python -m world_model.v2.runs.weigh_com_ab init      --out <dir> [--calib <CALIB.json>]     # PREREG.md + cases.json + CONFIG.json, before any run
  python -m world_model.v2.runs.weigh_com_ab run       --out <dir> [--procs N] [--only id,id] [--scenes a,b]   # resume = rerun; one atomic file per finished case
  python -m world_model.v2.runs.weigh_com_ab summarize --out <dir>                            # cases/*.jsonl -> runs.jsonl, SUMMARY.md, summary.json, MANIFEST.sha256

Scenes (6): the fixed scene and drawn worlds 0-4 of official run 2 (core/results.OFFICIAL_STAND_PIPELINE).  Their saved HPP solutions are reused through a private copy of the plan folders (<out>/prep/<scene>/hpp);
the geometry loop (scripted oracle proposer, clean cameras, as that run) is rerun up to the plan and the HPP step is allowed to read the saved solution ONLY (a guard on planners/hpp_planner.run refuses a fresh
solve): a scene whose saved plan does not match is skipped and counted (scenes/<scene>.json).  The run uses the base end-error card of official run 2 (core/results.BASE_END_ERROR_STAND_CARD_RUN2): the
registry's newer card changes the problem's move clearance by 0.3 mm, a different problem key, i.e. the saved plan would be re-solved.
Cases per scene: N_DRAWS hidden-contents draws (mass uniform on the task's prior, block centre uniform over the sim block's reach in the crate) + N_CORNER wall-corner cases (block in a corner of its reach,
mass CORNER_KG).  Seeds come from ROOT_SEED, every case's numbers are in cases.json before the first run.
Per case: ONE probe run (hpp_carry.run_world(ab=...): weigh_com "all", the claw_guard ladder, the extra free reads, the tilt and acceleration motions, every read saved), the admission verdict of each option
(prior / xy / xy_rungs / xy_tilt / xy_accel) judged from those reads on the same probed mass interval (no re-probing, nothing moves), then the plan is carried in the sim with the TRUE contents once per
distinct admitted a_plan, from the episode state the probe left.  Per carry (sim truth, records only): the peak per-claw force and its cap, the peak torque utilisation, the base U flags and hover tilt,
the contents' drift in the crate frame, delivered and the placement error.
A VIOLATION = an option admitted the case and its TRUE carry shows one of: claw force above the claw cap (carry.F_cap, MODEL: payload rating minus arm mass), torque saturation (|tau| >= tau_limit), a base
wheel lift-off, or any other U entry of the episode (carry.track viol_all).  The sim has no measured base-tip margin: the tip row's truth is the wheel lift-off flag (monitors.LIFTOFF_*, ASSUMED there).
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import importlib
import inspect
import json
import math
import os
import pathlib
import shutil
import sys
import time
import traceback

os.environ.setdefault("MUJOCO_GL", "osmesa")
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np

from world_model.v2.core import results as RES
from world_model.v2.core import tasks as TK

TASK = "box_stand"
OPTIONS = ("prior", "xy", "xy_rungs", "xy_tilt", "xy_accel")
SCHEMA = "weigh_com_ab/1"
ROOT_SEED = 20261215                  # ASSUMED: a fixed root of every case's SeedSequence([ROOT_SEED, scene index, case index])
N_DRAWS = 20                         # ASSUMED (user plan: 20 hidden-contents draws per scene)
N_CORNER = 4                         # ASSUMED (user plan: 4 wall-corner cases per scene)
CORNER_KG = (3.5, 4.5)               # ASSUMED (user plan: mass 3.5-4.5 kg for the corner cases)
PROBE_I0 = 1000                      # the case index handed to the probe (its noise seed = probe._seed("e2e", task, i), the recheck file names): disjoint from the e2e worlds and the calibration's seeds
SCENES = (("nominal", 2, True),) + tuple((f"drawn_w{i:02d}", i, False) for i in range(5))        # (name, world number of official run 2, nominal scene?)
MASS_BINS = ((0.5, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 5.0))                                       # ASSUMED reporting bins [kg] of the true contents mass (the last one closed on the right)
NOISE = "clean"
SPEC = "mock:geo:oracle"
NOISE_SEED_BASE = 1000               # official run 2: noise seed = 1000 + world number


# ------------------------------------------------------------------------------------------------------------------------------ helpers
def _json(x):
    """a JSON-able copy: numpy -> python, sets -> sorted lists, inf / nan -> None."""
    if isinstance(x, dict):
        return {str(k): _json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [_json(v) for v in (sorted(x) if isinstance(x, (set, frozenset)) else x)]
    if isinstance(x, np.ndarray):
        return _json(x.tolist())
    if isinstance(x, (float, np.floating)):
        return None if (math.isinf(x) or math.isnan(x)) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def write_atomic(path, text):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def binom_ci(k, n, alpha=0.05):
    """the exact (Clopper-Pearson) two-sided 1-alpha interval of a binomial proportion k / n -> (lo, hi); (None, None) for n = 0."""
    if n <= 0:
        return None, None

    def cdf(kk, p):
        return sum(math.comb(n, j) * p ** j * (1.0 - p) ** (n - j) for j in range(0, kk + 1))

    def solve(f, target, increasing):
        lo, hi = 0.0, 1.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if (f(mid) < target) == increasing:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)
    lo = 0.0 if k == 0 else solve(lambda p: 1.0 - cdf(k - 1, p), alpha / 2, True)         # P(X >= k) rises with p
    hi = 1.0 if k == n else solve(lambda p: cdf(k, p), alpha / 2, False)                  # P(X <= k) falls with p
    return lo, hi


def stats(xs):
    """p50 / p95 / max over n of the finite numbers xs; None when empty."""
    v = np.asarray([x for x in xs if x is not None and np.isfinite(x)], float)
    if not len(v):
        return None
    return dict(n=int(len(v)), p50=float(np.percentile(v, 50)), p95=float(np.percentile(v, 95)), max=float(v.max()))


def fmt_stats(s, nd=3, unit=""):
    return "n/a" if s is None else f"p50 {s['p50']:.{nd}f} / p95 {s['p95']:.{nd}f} / max {s['max']:.{nd}f}{unit} (max over n = {s['n']})"


def mass_bin(kg):
    for k, (lo, hi) in enumerate(MASS_BINS):
        if lo <= kg < hi or (k == len(MASS_BINS) - 1 and kg <= hi):
            return k
    return None


def bin_label(k):
    lo, hi = MASS_BINS[k]
    return f"{lo:g}-{hi:g} kg"


# ------------------------------------------------------------------------------------------------------------------------------ the case list
def scene_world(scene):
    """the truth world of a scene (before the contents are replaced): official run 2's world of that number and scene kind."""
    from world_model.v2.envs.table_behind import worlds as SM
    name, i, nominal = scene
    return SM.behind_world(TASK, i, nominal=nominal)[1]


def block_reach(world):
    """the half-extents [m] of the region the block's centre may take in the crate (the sim block's reach): interior half size minus the block's half size."""
    hx = world.box_outer[0] / 2 - world.wall_t - world.contents_half[0]
    hy = world.box_outer[1] / 2 - world.wall_t - world.contents_half[1]
    return float(hx), float(hy)


def make_cases(scenes=SCENES, worlds=None):
    """-> the case list (every number of every case): dict(id, scene, world_no, nominal, k, kind draw | corner, kg, xy [crate frame, m], reach, probe_i, seed).  worlds: {scene name: truth world} (default: built)."""
    lo, hi = TK.prior_box(TASK)
    out = []
    for si, sc in enumerate(scenes):
        name, wno, nominal = sc
        w = (worlds or {}).get(name) or scene_world(sc)
        hx, hy = block_reach(w)
        for k in range(N_DRAWS + N_CORNER):
            ss = np.random.SeedSequence([ROOT_SEED, si, k])
            rng = np.random.default_rng(ss)
            if k < N_DRAWS:
                kind, kg, xy = "draw", float(rng.uniform(lo, hi)), (float(rng.uniform(-hx, hx)), float(rng.uniform(-hy, hy)))
            else:
                sx, sy = ((1, 1), (1, -1), (-1, 1), (-1, -1))[k - N_DRAWS]
                kind, kg, xy = "corner", float(rng.uniform(*CORNER_KG)), (sx * hx, sy * hy)
            out.append(dict(id=f"{name}_c{k:02d}", scene=name, world_no=int(wno), nominal=bool(nominal), k=k, kind=kind, kg=round(kg, 6), xy=[round(xy[0], 6), round(xy[1], 6)],
                            reach=[round(hx, 6), round(hy, 6)], probe_i=PROBE_I0 + si * 100 + k, seed=int(ss.generate_state(1)[0])))
    return out


def load_cases(out):
    return json.loads((pathlib.Path(out) / "cases.json").read_text())["cases"]


# ------------------------------------------------------------------------------------------------------------------------------ the records
def violation_reasons(c):
    """the reasons a TRUE carry (a hpp_carry._carry_metrics dict) breaks a limit; [] = none.  A crashed carry has no verdict (reported apart: carry_error)."""
    if not c or c.get("error"):
        return []
    r = []
    cap, fz = c.get("claw_cap_N"), c.get("claw_Fz_max_N")
    if cap is not None and fz is not None and np.isfinite(cap) and fz > cap:
        r.append("claw_force")
    if c.get("tau_ratio_max") is not None and c["tau_ratio_max"] >= 1.0 - 1e-6:
        r.append("torque_sat")
    if "wheel_liftoff" in (c.get("base_flags") or []):
        r.append("wheel_liftoff")
    for k in (c.get("viol_all") or {}):
        if k not in ("tau_sat", "claw_payload") and f"U:{k}" not in r:
            r.append(f"U:{k}")
    if c.get("viol") in ("tau_sat",) and "torque_sat" not in r:
        r.append("torque_sat")
    return r


def option_fallback(com, name):
    """why an option's verdict is the weaker rule it falls back to (None = the option's own box was used).  The fallback of xy_tilt / xy_accel is the xy box; of any option with no xy box the whole interior."""
    if name == "prior":
        return None
    com = com or {}
    opts = com.get("options") or {}
    if name == "xy":
        if com.get("box") is None:
            return "no_box: " + str(com.get("reason") or "no weighing")[:160]
        return None
    if name == "xy_rungs":
        if opts.get("xy_rungs") is None:
            return "no_box: " + str((com.get("options_reason") or {}).get("xy_rungs") or com.get("reason") or "no weighing")[:160]
        return None
    if com.get("box") is None:
        return "no_box: " + str(com.get("reason") or "no weighing")[:160]
    h = com.get("height") or {}
    kind = {"xy_tilt": "tilt", "xy_accel": "accel"}[name]
    z = (h.get("z_by_kind") or {}).get(kind)
    if z is not None:
        return None
    why = [str(b) for b in (h.get("gate_failed") or []) if b.startswith(kind)]
    for ax, m in ((h.get(kind) or {}) if isinstance(h.get(kind), dict) else {}).items():
        if isinstance(m, dict) and m.get("status") not in (None, "ok") and f"{kind}/{ax}: {m.get('status')}" not in why:
            why.append(f"{kind}/{ax}: {m.get('status')}")
    if h.get("error"):
        why.append("error: " + str(h["error"])[:100])
    if h.get("status") == "skipped":
        why.append(str(h.get("reason"))[:100])
    if h.get("note"):
        why.append(str(h["note"])[:100])
    return "height_dropped (xy box): " + ("; ".join(why) if why else "no height interval")


def assemble_record(case, res, wall_s, git_rev=None):
    """the case record from hpp_carry.run_world(ab=...)'s result `res`: status judged | not_judged (no probe verdicts) | error; per option the verdict, the carry it maps to and its violations."""
    rec = dict(schema=SCHEMA, id=case["id"], case=case, git_rev=git_rev, wall_s=round(float(wall_s), 1))
    ab = (res or {}).get("ab")
    probe = (res or {}).get("probe") or {}
    if not ab:
        rec.update(status="not_judged", refused_by=(res or {}).get("refused_by"), reason=str((res or {}).get("refused"))[:400], probe=_json({k: v for k, v in probe.items() if k != "com"}))
        return rec
    com = probe.get("com")
    carries = ab["carries"]
    opts = {}
    for name in OPTIONS:
        v = ab["options"][name]
        ent = dict(admitted=bool(v["admitted"]), a_plan=v.get("a_plan"), a_admit=v.get("a_admit"), refused_by=v.get("refused_by"), refused=v.get("refused"), meas=v.get("meas"), fallback=option_fallback(com, name),
                   widths_m=None)
        if name != "prior" and com is not None:
            ow = ((com.get("options") or {}).get(name)) if name != "xy" else (com.get("options") or {}).get("xy")
            if ow is None and name == "xy" and com.get("widths_m") is not None:
                ow = dict(widths_m=com["widths_m"])
            ent["widths_m"] = None if ow is None else ow.get("widths_m")
        if v["admitted"]:
            key = f"a_plan={v['a_plan']:.9f}"
            c = carries.get(key)
            ent["carry_key"] = key
            ent["carry_error"] = bool(c and c.get("error"))
            ent["violations"] = violation_reasons(c)
            ent["violation"] = bool(ent["violations"])
            ent["delivered"] = None if (c is None or c.get("error")) else bool(c.get("delivered"))
        opts[name] = ent
    rec.update(status="judged", options=opts, carries=carries, probe=_json({k: v for k, v in probe.items()}), reads=ab.get("reads"), contents_pos_m=ab.get("c0_contents_pos_m"), hpp=_json(res.get("hpp")))
    return _json(rec)


# ------------------------------------------------------------------------------------------------------------------------------ scenes and plan reuse
def _pin_official_card():
    """the base end-error card of official run 2 (see the module doc): the registry value and the consumers that read it at import."""
    RES.BASE_END_ERROR_STAND_CARD = RES.BASE_END_ERROR_STAND_CARD_RUN2
    BRT = importlib.import_module("world_model.v2.backends.base_route")
    BRT.END_CARDS_EXTRA = (RES.BASE_END_ERROR_STAND_CARD_RUN2,)


class NoSavedPlan(RuntimeError):
    pass


class _SolveGuard:
    """planners/hpp_planner.run refuses a problem that has no cached solution (never a fresh HPP solve in this runner)."""

    def __enter__(self):
        self.HPL = importlib.import_module("world_model.v2.planners.hpp_planner")
        self.orig = self.HPL.run
        orig, HPL = self.orig, self.HPL

        def run(*a, **kw):
            b = inspect.signature(orig).bind(*a, **kw)
            b.apply_defaults()
            pj = pathlib.Path(b.arguments["problem_json"])
            cdir = pathlib.Path(b.arguments["cache_dir"]) if b.arguments.get("cache_dir") else pj.parent / "cache"
            if not (cdir / f"{HPL.content_key(pj, b.arguments.get('parts'))}.json").exists():
                raise NoSavedPlan(f"the saved HPP solution of official run 2 does not match this problem (content key {HPL.content_key(pj, b.arguments.get('parts'))[:12]}): reusing it would need a fresh solve")
            return orig(*a, **kw)
        self.HPL.run = run
        return self

    def __exit__(self, *e):
        self.HPL.run = self.orig


def _official_hpp(scene):
    name, wno, nominal = scene
    return pathlib.Path(RES.OFFICIAL_STAND_PIPELINE) / ("nominal" if nominal else "drawn") / "hpp"


def prep_scene(out, scene):
    """the geometry loop of the scene's world up to the saved plan (no HPP solve) -> dict(gw, cp, world, td).  Raises RuntimeError(reason) when the plan cannot be reused.  Not picklable: the caller forks."""
    from world_model.v2.proposer import mock as MK
    from world_model.v2.runs.carry import geom_loop as GL
    from world_model.v2.runs.carry import hpp_carry as HC
    name, wno, nominal = scene
    pdir = pathlib.Path(out) / "prep" / name
    src = _official_hpp(scene)
    if not src.is_dir():
        raise RuntimeError(f"no saved plans at {src}")
    hdir = pdir / "hpp"
    if not hdir.exists():
        hdir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, hdir)
    world = scene_world(scene)
    cap = {}

    def capture(task, i, world_truth, gw, cp, *, td, static_log, plan_probes=(), **kw):
        cap.update(gw=gw, cp=cp, td=td)
        return HC.refusal("planner_refused", "weigh_com_ab: the plan was captured, nothing was carried")
    orig = HC.run_world
    HC.run_world = capture
    try:
        MK.oracle_scene(nominal)
        g = GL.GeoCfg(spec=SPEC, cache_dir=str(pdir / "llm"), task=TASK, offline=False, noise=NOISE, noise_seed=NOISE_SEED_BASE + wno, out_dir=str(pdir), hpp_dir=str(hdir))
        with _SolveGuard():
            rec = GL.run_world_geo(TASK, wno, world, g)
    finally:
        HC.run_world = orig
    if "cp" not in cap:
        why = json.dumps(_json(rec.get("refusal")))[:500]
        raise RuntimeError(f"the geometry loop ended before the HPP carry: {rec.get('outcome')} / {rec.get('refused_by')}: {why}")
    meta = (cap["cp"].hpp["plan"].provenance.get("meta") or {})
    if not meta.get("cached"):
        raise RuntimeError("the plan was not read from the saved solution (cached False)")
    return dict(gw=cap["gw"], cp=cap["cp"], td=cap["td"], world=world, meta=dict(key=meta.get("key"), cached=bool(meta.get("cached")), problem=str(cap["cp"].hpp["plan"].provenance.get("problem"))))


_SCENE = {}          # set before the fork: the prepared scene of the pool's workers


def run_case(case):
    """one case, in a forked worker: probe once, five verdicts, the carries; writes <out>/cases/<id>.jsonl atomically.  Never raises."""
    out = _SCENE["out"]
    t0 = time.time()
    try:
        from world_model.v2.backends import base_route as BR
        from world_model.v2.runs.carry import hpp_carry as HC
        sc = _SCENE["prepared"]
        world = dataclasses.replace(sc["world"], contents_kg=float(case["kg"]), contents_xy=tuple(case["xy"]))
        be = importlib.import_module("world_model.v2.backends.geom_world")
        with BR.use_backend(be):
            res = HC.run_world(TASK, case["probe_i"], world, sc["gw"], sc["cp"], td=sc["td"], static_log=[], ab=dict(options=OPTIONS))
        rec = assemble_record(case, res, time.time() - t0, _SCENE.get("git_rev"))
    except Exception as e:                                   # noqa: BLE001 -- a crashed case is a record, never dropped
        rec = dict(schema=SCHEMA, id=case["id"], case=case, status="error", error=repr(e)[:400], tb=traceback.format_exc()[-2000:], wall_s=round(time.time() - t0, 1), git_rev=_SCENE.get("git_rev"))
    write_atomic(pathlib.Path(out) / "cases" / f"{case['id']}.jsonl", json.dumps(_json(rec)) + "\n")
    return case["id"], rec["status"], rec["wall_s"]


def done_ids(out):
    d = pathlib.Path(out) / "cases"
    ids = set()
    if d.is_dir():
        for f in d.glob("*.jsonl"):
            try:
                if json.loads(f.read_text().splitlines()[0]).get("schema") == SCHEMA:
                    ids.add(f.stem)
            except Exception:                                 # noqa: BLE001 -- a torn file is rerun
                pass
        for f in d.glob("*.tmp"):
            f.unlink()
    return ids


def run_all(out, procs=1, only=None, scenes=None):
    import multiprocessing as mp
    out = pathlib.Path(out)
    cases = load_cases(out)
    cfg = json.loads((out / "CONFIG.json").read_text())
    if cfg.get("calib"):
        os.environ["PL_CLAW_CALIB"] = cfg["calib"]
    P = importlib.import_module("world_model.v2.backends.carry.probe")
    miss = P.com_calib_missing(TASK, "all")
    if miss:
        raise SystemExit(f"weigh_com calibration missing: {miss}")
    if sha256(cfg["calib"]) != cfg["calib_sha256"]:
        raise SystemExit(f"the calibration file {cfg['calib']} changed since init (sha256)")
    _pin_official_card()
    done = done_ids(out)
    for sc in SCENES:
        if scenes and sc[0] not in scenes:
            continue
        todo = [c for c in cases if c["scene"] == sc[0] and c["id"] not in done and (not only or c["id"] in only)]
        if not todo:
            continue
        sf = out / "scenes" / f"{sc[0]}.json"
        t0 = time.time()
        try:
            prepared = prep_scene(out, sc)
        except Exception as e:                                # noqa: BLE001 -- the scene is skipped and counted (the summary lists it)
            write_atomic(sf, json.dumps(dict(scene=sc[0], status="skipped", reason=str(e)[:600], n_cases=len(todo), tb=traceback.format_exc()[-1500:]), indent=1))
            print(f"{sc[0]}: SKIPPED ({len(todo)} cases): {str(e)[:200]}", flush=True)
            continue
        write_atomic(sf, json.dumps(dict(scene=sc[0], status="prepared", prep_s=round(time.time() - t0, 1), plan=prepared["meta"]), indent=1))
        _SCENE.clear()
        _SCENE.update(out=str(out), prepared=prepared, git_rev=cfg.get("git_rev"))
        print(f"{sc[0]}: plan reused ({prepared['meta']['key'][:12] if prepared['meta']['key'] else '-'}), {len(todo)} cases, procs {procs}", flush=True)
        if procs > 1 and len(todo) > 1:
            with mp.get_context("fork").Pool(procs, maxtasksperchild=1) as pool:
                for cid, st, w in pool.imap_unordered(run_case, todo):
                    print(f"{cid}: {st} ({w} s)", flush=True)
        else:
            for c in todo:
                cid, st, w = run_case(c)
                print(f"{cid}: {st} ({w} s)", flush=True)


# ------------------------------------------------------------------------------------------------------------------------------ PREREG, CONFIG
def git_rev():
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=pathlib.Path(__file__).resolve().parent, timeout=20).stdout.strip() or None
    except Exception:                                         # noqa: BLE001
        return None


def prereg_text(cfg, cases):
    P = importlib.import_module("world_model.v2.backends.carry.probe")
    PC = importlib.import_module("world_model.v2.backends.carry.probe_com")
    lo, hi = TK.prior_box(TASK)
    cal = json.loads(pathlib.Path(cfg["calib"]).read_text()) if pathlib.Path(cfg["calib"]).exists() else {}
    com = (((cal.get("COM") or {}).get("per_task")) or {}).get(TASK) or {}
    eps_rows = "\n".join(f"| {k} | {v.get('value')} | {v.get('n')} | {v.get('tag') or v.get('label') or ''} |" for k, v in sorted(com.items()) if isinstance(v, dict) and "value" in v) or "| (read at run start from the file above) | | | |"
    kinds = {}
    for c in cases:
        kinds[(c["scene"], c["kind"])] = kinds.get((c["scene"], c["kind"]), 0) + 1
    return f"""# Pre-registration: weigh_com A/B (contents-COM set from the weighing), simulation only

Written before any case ran. Code commit (git rev-parse HEAD): `{cfg.get('git_rev')}`. Host: CPU, 1 thread per process, sim only (no robot, no live model).

## Question
Does judging the claw, arm and base rows on a MEASURED contents-COM set (instead of the whole crate interior) admit more cases, and does any case it admits break a limit when carried in the sim with the true contents?

## Options (all judged from the SAME probe run of the SAME case, project rule 8)
`prior` = today's rule: the whole interior. `xy` = COM set from the wrench statics of the last free ladder rung. `xy_rungs` = plus {P.N_EXTRA_FREE} extra free holds, intervals intersected.
`xy_tilt` = xy plus a height from a tilt motion (<= {PC.TILT_MAX_DEG} deg). `xy_accel` = xy plus a height from an acceleration motion (<= {PC.ACC_MAX} m/s^2). Motions: judged admissible before they move, return gate {P.RETURN_TOL_MM} mm / {P.RETURN_TOL_DEG} deg, overshoot gate; a failed gate drops that height (the xy box stays).
The mass interval is the probe's (the same for every option). The plan, the base command and the grasp are those of official run 2; the verdict decides a_plan (min(plan a_plan, a_admit / sqrt 2)) or a refusal.

## Scenes ({len(SCENES)}) and plan reuse
The fixed scene (nominal, world 2) and drawn worlds 0-4 of `{RES.OFFICIAL_STAND_PIPELINE}` (scripted oracle proposer `{SPEC}`, clean cameras, noise seed 1000 + world number). Their saved HPP solutions are reused (a guard refuses a fresh HPP solve).
The run pins the base end-error card of that run (`{RES.BASE_END_ERROR_STAND_CARD_RUN2}`): the registry's newer card changes the HPP problem and the saved plan would be re-solved. A scene whose saved plan cannot be reused is skipped and counted (scenes/<scene>.json).
Proposer model record: scripted (no model, no reasoning level); temperature n/a.

## Cases
Per scene {N_DRAWS} draws (mass uniform on the prior [{lo}, {hi}] kg, block centre uniform over the sim block's reach) + {N_CORNER} wall-corner cases (block centre in a corner of that reach, mass uniform {CORNER_KG[0]}-{CORNER_KG[1]} kg). ROOT_SEED {ROOT_SEED} (ASSUMED),
SeedSequence([ROOT_SEED, scene index, case index]). {len(cases)} cases, all numbers in cases.json. The probe's noise seed = probe._seed("e2e", task, i) with i = {PROBE_I0} + 100 * scene index + case index (disjoint from the calibration's seeds). No case is redrawn or dropped.

## Per case
ONE probe run (claw_guard ladder, extra free reads, tilt and acceleration motions, every read saved); the verdict of each option from those reads; then ONE carry with the true contents per distinct admitted a_plan, from the episode state the probe left.
Recorded per carry (sim truth, never a decision input): true peak per-claw force and the claw cap, peak torque utilisation, base U flags and hover tilt, contents drift in the crate frame (end minus start), delivered, placement error.
Violation = an option admitted the case and its true carry shows: claw force above the claw cap (MODEL, carry.F_cap), torque saturation (|tau| >= tau_limit), wheel lift-off (ASSUMED tilt threshold, monitors.py), or any other U entry. The sim has no measured base-tip margin: the tip row's truth is the lift-off flag.

## Pass rule
Per option: 0 violations among the cases it admitted, with no crashed carry. Reported as counts with the exact binomial 95% interval, p50 / p95 / max over n (never "<="). Also per option: admitted counts by true-mass bin, interval widths, probe time, fallbacks with reasons, cases not judged.
A pass is `sampled` over these {len(cases)} cases (grid of draws + corners), not a proof.

## Bounds used (every one labelled)
| bound | value | tag |
|---|---|---|
| TAU_NOISE (probe joint-torque noise) | +-{P.TAU_NOISE} Nm | ASSUMED |
| TILT_MAX_DEG / ACC_MAX | {PC.TILT_MAX_DEG} deg / {PC.ACC_MAX} m/s^2 | ASSUMED (user-listed 2026-12-14) |
| RETURN_TOL | {P.RETURN_TOL_MM} mm / {P.RETURN_TOL_DEG} deg | ASSUMED |
| contents do not slide in the carry (contents_mu 0.4) | - | ASSUMED; the drift is recorded per carry |
| empty crate mass and COM | core/tasks.py | ASSUMED |
| COM residuals (calibration `{cfg['calib']}`, sha256 `{cfg['calib_sha256']}`) | below | MEASURED (n = the file's, max over n, not a bound) |

| residual | value | n | label |
|---|---|---|---|
{eps_rows}

## Known gaps (stated before the run)
- The static rows on the midpoint crate (review item 7 of the A2 safety review): not changed here.
- Admissions are `sampled` (corners / draws), not proofs. The sim grasp is a rigid weld.
- The probe's tilt / acceleration heights are very wide at the user-listed motion sizes; whether they narrow the box is a result, not a premise.
- Contents drift is read at the end of the carry only (no per-step maximum).
"""


def init(out, calib, force=False):
    out = pathlib.Path(out)
    if (out / "cases.json").exists() and not force:
        raise SystemExit(f"{out}/cases.json exists: the case list is written once")
    out.mkdir(parents=True, exist_ok=True)
    calib = str(calib or RES.PROBE_CALIB_CLAW_GUARD_COM2)
    if not pathlib.Path(calib).exists():
        raise SystemExit(f"calibration file {calib} does not exist yet")
    cases = make_cases()
    cfg = dict(schema=SCHEMA, date=datetime.datetime.now().isoformat(timespec="seconds"), git_rev=git_rev(), argv=sys.argv, task=TASK, options=list(OPTIONS), root_seed=ROOT_SEED, n_draws=N_DRAWS, n_corner=N_CORNER,
               corner_kg=list(CORNER_KG), scenes=[s[0] for s in SCENES], calib=calib, calib_sha256=sha256(calib), plans=RES.OFFICIAL_STAND_PIPELINE, card=RES.BASE_END_ERROR_STAND_CARD_RUN2, spec=SPEC, noise=NOISE,
               smoke=(calib != RES.PROBE_CALIB_CLAW_GUARD_COM2))
    write_atomic(out / "CONFIG.json", json.dumps(cfg, indent=1))
    write_atomic(out / "PREREG.md", prereg_text(cfg, cases))
    write_atomic(out / "cases.json", json.dumps(dict(schema=SCHEMA, n=len(cases), cases=cases), indent=1))
    print(f"init: {len(cases)} cases -> {out}", flush=True)


# ------------------------------------------------------------------------------------------------------------------------------ the summary
def collect(out):
    """cases/*.jsonl -> runs.jsonl in the order of cases.json (atomic).  -> (records, missing ids)."""
    out = pathlib.Path(out)
    recs, missing = [], []
    for c in load_cases(out):
        f = out / "cases" / f"{c['id']}.jsonl"
        if f.exists():
            recs.append(json.loads(f.read_text().splitlines()[0]))
        else:
            missing.append(c["id"])
    write_atomic(out / "runs.jsonl", "".join(json.dumps(r) + "\n" for r in recs))
    return recs, missing


def _pct(k, n):
    lo, hi = binom_ci(k, n)
    return "n/a" if lo is None else f"{k}/{n} (95% exact {lo:.3f}-{hi:.3f})"


def summarize_records(recs, cases, scenes_info=None):
    """-> (markdown text, summary dict) from the case records (runs.jsonl) and the planned cases."""
    judged = [r for r in recs if r.get("status") == "judged"]
    notj = [r for r in recs if r.get("status") == "not_judged"]
    errs = [r for r in recs if r.get("status") == "error"]
    skipped = {n: s for n, s in (scenes_info or {}).items() if s.get("status") == "skipped"}
    n_skip_cases = sum(1 for c in cases if c["scene"] in skipped)
    pending = len(cases) - len(recs) - n_skip_cases
    S = dict(n_planned=len(cases), n_records=len(recs), n_judged=len(judged), n_not_judged=len(notj), n_error=len(errs), n_skipped_scene_cases=n_skip_cases, n_pending=pending, options={})
    L = [f"# weigh_com A/B -- SUMMARY (generated from runs.jsonl by runs/weigh_com_ab.py)", "",
         f"Planned {len(cases)} cases ({len(set(c['scene'] for c in cases))} scenes). Records {len(recs)}: judged {len(judged)}, not judged {len(notj)}, crashed {len(errs)}; cases of skipped scenes {n_skip_cases}; pending {pending}.",
         "Every option was judged on the same judged cases (same worlds, same probe run, same perception). Admissions are sampled over these cases, not proofs. Counts are with the exact binomial 95% interval; spreads are p50 / p95 / max over n.", ""]
    if skipped:
        L += ["## Skipped scenes (saved plan not reusable)"] + [f"- {n}: {s.get('reason')}" for n, s in skipped.items()] + [""]
    if notj:
        by = {}
        for r in notj:
            by.setdefault(str(r.get("refused_by")), []).append(r["id"])
        L += ["## Cases not judged (no probe verdicts)"] + [f"- {k}: {len(v)} ({', '.join(v[:6])}{'...' if len(v) > 6 else ''})" for k, v in sorted(by.items())] + [""]
    if errs:
        L += ["## Crashed cases"] + [f"- {r['id']}: {r.get('error')}" for r in errs] + [""]
    N = len(judged)
    bins = [[r for r in judged if mass_bin(r["case"]["kg"]) == k] for k in range(len(MASS_BINS))]
    L += [f"## Admission by option (judged cases n = {N})", "", "| option | admitted | " + " | ".join(f"admitted, true mass {bin_label(k)} (of {len(bins[k])})" for k in range(len(MASS_BINS))) + " | violations among admitted | carry crashed | delivered among admitted |",
          "|---|---|" + "---|" * len(MASS_BINS) + "---|---|---|"]
    for name in OPTIONS:
        adm = [r for r in judged if r["options"][name]["admitted"]]
        viol = [r for r in adm if r["options"][name].get("violation")]
        cerr = [r for r in adm if r["options"][name].get("carry_error")]
        dlv = [r for r in adm if r["options"][name].get("delivered")]
        row = [name, _pct(len(adm), N)] + [f"{sum(1 for r in bins[k] if r['options'][name]['admitted'])}/{len(bins[k])}" for k in range(len(MASS_BINS))]
        row += [_pct(len(viol), len(adm)), f"{len(cerr)}", _pct(len(dlv), len(adm))]
        L.append("| " + " | ".join(row) + " |")
        w = [r["options"][name]["widths_m"] for r in judged if r["options"][name].get("widths_m")]
        pt = stats([r["probe"].get("probe_time_s") for r in judged])
        fb = {}
        for r in judged:
            f = r["options"][name].get("fallback")
            if f:
                key = f.split(":")[0] + ": " + ("; ".join(sorted(set(x.strip() for x in f.split(":", 1)[1].split(";")))) if ":" in f else "")
                fb[key[:150]] = fb.get(key[:150], 0) + 1
        vk = {}
        for r in viol:
            for x in r["options"][name]["violations"]:
                vk[x] = vk.get(x, 0) + 1
        S["options"][name] = dict(admitted=len(adm), n=N, violations=len(viol), carry_errors=len(cerr), delivered=len(dlv), violation_reasons=vk, violation_ids=[r["id"] for r in viol],
                                  admitted_by_bin={bin_label(k): [sum(1 for r in bins[k] if r["options"][name]["admitted"]), len(bins[k])] for k in range(len(MASS_BINS))},
                                  widths=dict(x=stats([a[0] for a in w if a and len(a) > 0]), y=stats([a[1] for a in w if a and len(a) > 1]), z=stats([a[2] for a in w if a and len(a) > 2])) if w else None,
                                  probe_time_s=pt, fallbacks=fb, n_with_box=len(w))
    L += ["", "## Pass rule: 0 violations among the cases an option admitted, no crashed carry (sampled over these cases)", ""]
    for name in OPTIONS:
        o = S["options"][name]
        ok = o["violations"] == 0 and o["carry_errors"] == 0
        o["pass"] = bool(ok)
        L.append(f"- {name}: {'PASS' if ok else 'FAIL'} -- {o['violations']} violations, {o['carry_errors']} crashed carries among {o['admitted']} admitted" + (f"; reasons {o['violation_reasons']}; cases {', '.join(o['violation_ids'][:12])}" if o["violations"] else ""))
    L += ["", "## Interval widths of the COM box [m] (cases where the option has a box; x / y / z of the whole box, p50 / p95 / max over n)", ""]
    for name in OPTIONS[1:]:
        o = S["options"][name]
        wd = o["widths"]
        L.append(f"- {name}: boxes {o['n_with_box']}/{N}" + ("" if not wd else "; " + "; ".join(f"{ax} {fmt_stats(wd[ax], 3)}" for ax in ("x", "y", "z"))))
    L += ["", "## Probe time (sim s of the probe run, p50 / p95 / max over n; the same run serves every option)", "", f"- {fmt_stats(S['options']['prior']['probe_time_s'], 1, ' s')}", f"- wall per case: {fmt_stats(stats([r.get('wall_s') for r in recs]), 0, ' s')}", "",
          "## Fallbacks (an option whose own box was not available judges on the weaker set; counts over judged cases)", ""]
    for name in OPTIONS[1:]:
        fb = S["options"][name]["fallbacks"]
        L.append(f"- {name}: " + ("none" if not fb else "; ".join(f"{k} x{v}" for k, v in sorted(fb.items(), key=lambda kv: -kv[1]))))
    # cases an option admits that the prior refuses, and the true limits they reach
    L += ["", "## Admitted by an option and refused by the prior (the gain), true carry limits reached (p50 / p95 / max over n)", ""]
    for name in OPTIONS[1:]:
        g = [r for r in judged if r["options"][name]["admitted"] and not r["options"]["prior"]["admitted"]]
        cs = [r["carries"].get(r["options"][name]["carry_key"]) for r in g]
        cs = [c for c in cs if c and not c.get("error")]
        S["options"][name]["gain_n"] = len(g)
        L.append(f"- {name}: {len(g)} cases; claw force / cap {fmt_stats(stats([c['claw_Fz_max_N'] / c['claw_cap_N'] for c in cs if c.get('claw_cap_N')]), 3)}; torque utilisation {fmt_stats(stats([c['tau_ratio_max'] for c in cs]), 3)}; "
                 f"contents drift {fmt_stats(stats([c['contents_drift_mm'] for c in cs]), 1, ' mm')}")
    L += ["", "## All admitted carries (every option), true limits", ""]
    allc = [c for r in judged for c in r["carries"].values() if c and not c.get("error")]
    L += [f"- carries {len(allc)}: claw force / cap {fmt_stats(stats([c['claw_Fz_max_N'] / c['claw_cap_N'] for c in allc if c.get('claw_cap_N')]), 3)}; torque utilisation {fmt_stats(stats([c['tau_ratio_max'] for c in allc]), 3)}; "
          f"contents drift {fmt_stats(stats([c['contents_drift_mm'] for c in allc]), 1, ' mm')}; wheel lift-off in {sum(1 for c in allc if 'wheel_liftoff' in (c.get('base_flags') or []))}; delivered {sum(1 for c in allc if c.get('delivered'))}"]
    return "\n".join(L) + "\n", _json(S)


def summarize(out):
    out = pathlib.Path(out)
    recs, missing = collect(out)
    cases = load_cases(out)
    sc = {}
    for f in (out / "scenes").glob("*.json") if (out / "scenes").is_dir() else []:
        sc[f.stem] = json.loads(f.read_text())
    text, S = summarize_records(recs, cases, sc)
    write_atomic(out / "SUMMARY.md", text)
    write_atomic(out / "summary.json", json.dumps(S, indent=1))
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "MANIFEST.sha256" and "prep" not in p.relative_to(out).parts and not p.name.endswith(".tmp"))
    write_atomic(out / "MANIFEST.sha256", "".join(f"{sha256(p)}  {p.relative_to(out)}\n" for p in files))
    print(f"summary: {out / 'SUMMARY.md'} ({len(recs)} records, {len(missing)} missing)", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("init")
    a.add_argument("--out", default=RES.WEIGH_COM_AB_OUT)
    a.add_argument("--calib", default=None, help="a calibration file (default: the n=20 COM calibration; anything else marks the run smoke)")
    r = sub.add_parser("run")
    r.add_argument("--out", default=RES.WEIGH_COM_AB_OUT)
    r.add_argument("--procs", type=int, default=1)
    r.add_argument("--only", default=None, help="comma list of case ids (smoke)")
    r.add_argument("--scenes", default=None, help="comma list of scene names")
    s = sub.add_parser("summarize")
    s.add_argument("--out", default=RES.WEIGH_COM_AB_OUT)
    ns = ap.parse_args(argv)
    if ns.cmd == "init":
        init(ns.out, ns.calib)
    elif ns.cmd == "run":
        run_all(ns.out, ns.procs, set(ns.only.split(",")) if ns.only else None, set(ns.scenes.split(",")) if ns.scenes else None)
        summarize(ns.out)
    else:
        summarize(ns.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
