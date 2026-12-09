"""Noise study of the scene probe (backends/geom_probe_run.measure_scene), generic over scene and target list.  SIMULATION ONLY, no network, CPU rendering (osmesa).

The SAME method as the 11-19 geometry noise study (its study_fill.py + aggregate_fill.py, in the nero results folder geom_noise of 2026-11-19) (which made fill_1120b, the tables of runs/carry/geom_loop.py): the four room cameras, one capture
per (world, noise, seed), the noise models `clean` / `zed2i_lab` (perception/carry/geom_probe.lab_clouds), the box fit measure_box (min-area upright rectangle in the top band) inside
measure_scene, the error = measured - truth, the half-width = max |error| over n.  Truth is read here (study only), never by the probe.

  run:        python -m world_model.v2.runs.geom_noise_study --task tray6 --worlds 0:50 --seeds 0,1,2,3 --noise clean,zed2i_lab --out DIR [--targets crate,counter] [--shard K/N]
  aggregate:  python -m world_model.v2.runs.geom_noise_study --aggregate DIR [--train 0:40]

--worlds A:B is half-open (A-B = inclusive); --shard K/N takes the worlds A+K, A+K+N, ... of the range.  One JSON per (task, world, noise, seed) in DIR/runs/, written atomically, skipped
if present (resume); clean is deterministic: seed 0 only.  The world list is the one the e2e runs use: probe._seed("e2e", task, i) -> the task's sampled world, + the TaskDef world_kw, + the
geom_prior draw of the task (an empty draw for the tray / pot / box tasks: they have no GEOM_PRIOR entry; only the hidden-contents prior varies).
Targets: box_bookcase tasks = backends.geom_probe_run.SCENE_ENTITIES (as 11-20); every other task = the entities of its own scene (perception GP.entity_names: crate = the carried
body `obj`, pan_table, counter, and the wall `shelf` / `counter2` / `table2_top` where the scene has them); mug bodies excluded.
The carried body is measured with support_top_z = the MEASURED counter top_z (C8, as in measure_scene).  Mug bodies (cup*) are task data, never measured (USER 12-06).

Truth: a free slab / board = its geom box; the carried body ('crate') = the union of the body's geoms except the grasp tabs, in the body frame.  A body with cylinder geoms (the pot): the
footprint = the bounding SQUARE of its cylinder geoms (USER 12-06 "Bounding square"), the z extent = the union of its geoms.  The record also keeps `truth_union` (the union of ALL the
body's non-tab geoms, handles included) for information; no error is computed against it.

KEYS of halfwidth_<noise>.json (format of err_table_from_study: {key: {field: {"max": half-width, "n": n observed}}}; yaw in radians; top_z included):
  box_bookcase / box_bookcase_v2 : the plain target name (crate, counter, bookcase_*, ...): exactly the keys and values of the 11-20 tables.
  every other task               : "<kind>:<target>" with kind = geom_probe_run.scene_kind(task): tray (tray2 + tray4 + tray6, pooled), pot, box.  E.g. "tray:crate", "pot:crate", "box:shelf",
                                   "box:counter".  The carried body is "crate" in every scene, so a plain key would collide with the box_bookcase crate; the loader (geom_loop) resolves
                                   '<kind>:<target>' first and falls back to the plain key (backends.geom_probe_run.scene_tables).
Bounds: MEASURED (this study's raw runs, n per field in the table, max over n; guarantee `sampled`); synthetic noise on a virtual camera; the segmentation is the privileged sim one (ASSUMED stand-in)."""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import resource
import time
from dataclasses import replace

import numpy as np

os.environ.setdefault("MUJOCO_GL", "osmesa")
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import mujoco  # noqa: E402

from world_model.v2.backends import geom_probe_run as GR  # noqa: E402
from world_model.v2.backends.carry import probe as PR  # noqa: E402
from world_model.v2.backends.scenes import base_scene as BS  # noqa: E402
from world_model.v2.backends.scenes import contents as SC  # noqa: E402
from world_model.v2.core import tasks as TK  # noqa: E402
from world_model.v2.nero.base import geom_prior as GPR  # noqa: E402
from world_model.v2.perception.carry import geom_probe as GP  # noqa: E402
from world_model.v2.perception.carry import plan_images as PI  # noqa: E402

FIELDS = ("cx", "cy", "cz", "sx", "sy", "sz", "yaw", "top_z")
GEOM_OF = {"pan_table": "pan_table_top"}
NOISES = ("clean", "zed2i_lab")


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ truth
def _true_geom_box(m, d, name):
    g = m.geom(name).id
    R = d.geom_xmat[g].reshape(3, 3)
    s = 2 * m.geom_size[g]
    return dict(cx=d.geom_xpos[g][0], cy=d.geom_xpos[g][1], cz=d.geom_xpos[g][2], sx=s[0], sy=s[1], sz=s[2], yaw=float(np.arctan2(R[1, 0], R[0, 0])))


def _body_box(m, d, geoms, b, z_geoms=None):
    """oriented box of `geoms` in the frame of body b (upright); the z extent from z_geoms (default `geoms`).  A cylinder = its bounding square box (r, r, half-height)."""
    R = d.xmat[b].reshape(3, 3)
    zset = set(geoms if z_geoms is None else z_geoms)
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    zlo, zhi = np.inf, -np.inf
    for g in sorted(set(geoms) | zset):
        half = np.array([m.geom_size[g][0], m.geom_size[g][0], m.geom_size[g][1]]) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER else m.geom_size[g]
        c = R.T @ (d.geom_xpos[g] - d.xpos[b])
        e = np.abs(R.T @ d.geom_xmat[g].reshape(3, 3)) @ half
        if g in geoms:
            lo, hi = np.minimum(lo, c - e), np.maximum(hi, c + e)
        if g in zset:
            zlo, zhi = min(zlo, c[2] - e[2]), max(zhi, c[2] + e[2])
    lo[2], hi[2] = zlo, zhi
    cw = d.xpos[b] + R @ ((lo + hi) / 2)
    s = hi - lo
    return dict(cx=cw[0], cy=cw[1], cz=cw[2], sx=s[0], sy=s[1], sz=s[2], yaw=float(np.arctan2(R[1, 0], R[0, 0])))


def _true_carried(m, d):
    """truth of the carried body `obj` ('crate'): see the module docstring.  -> (truth dict, truth_union dict or None (None unless the body has cylinder geoms))."""
    b = m.body("obj").id
    allg = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and not m.geom(g).name.startswith("tab")]
    cyl = [g for g in allg if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER]
    if not cyl:
        return _body_box(m, d, allg, b), None
    return _body_box(m, d, cyl, b, z_geoms=allg), _body_box(m, d, allg, b)


def _fold(t):
    t = dict(t)
    y = (t["yaw"] + np.pi / 4) % (np.pi / 2) - np.pi / 4
    k = int(round((t["yaw"] - y) / (np.pi / 2))) % 2
    if k:
        t["sx"], t["sy"] = t["sy"], t["sx"]
    t["yaw"] = y
    t["top_z"] = t["cz"] + t["sz"] / 2
    return t


def _err(f, v, t):
    """signed error (m; yaw in deg, folded mod 90 deg)."""
    if f == "yaw":
        return float(np.degrees((v - t + np.pi / 4) % (np.pi / 2) - np.pi / 4))
    return float(v - t)


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ scene
def study_world(task, i):
    """the world i of `task`: the e2e world list (see the module docstring)."""
    bt = TK.fixed_task(task)
    w = PR._world(bt, PR._seed("e2e", bt, i))
    if task in TK.TASKS:
        w = replace(w, **dict(TK.task(task).world_kw))
    return GPR.apply(w, GPR.draw(task, i))


def _scene(task, i):
    w = study_world(task, i)
    m = BS.build_spec(w).compile()
    d = mujoco.MjData(m)
    SC.settle(m, d, PI.SETTLE_S)
    mujoco.mj_forward(m, d)
    return w, m, d


def default_targets(task, m):
    """the entities the study measures: the bookcase scenes = SCENE_ENTITIES (as 11-20); every other task = the entities of its own scene (GP.entity_names: the carried body, the
    tables, and the wall shelf / counter 2 / its table where the scene has them), mug bodies excluded (task data)."""
    if GR.scene_kind(task) is None:
        return GR.SCENE_ENTITIES
    from world_model.v2.perception.carry import geom_probe as GP
    return tuple(e for e in GP.entity_names(task) if not GR._task_data(e))


def truths(m, d, targets):
    out, union = {}, None
    for n in targets:
        if n == "crate":
            t, union = _true_carried(m, d)
            out[n] = _fold(t)
        else:
            out[n] = _fold(_true_geom_box(m, d, GEOM_OF.get(n, n)))
    return out, (None if union is None else _fold(union))


def _write(path, obj):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(tmp, path)


def run_world(task, i, noises, seeds, targets, runs):
    """all (noise, seed) records of world i that are not yet in `runs`; -> number written."""
    todo = [(nz, s) for nz in noises for s in ([seeds[0]] if nz == "clean" else seeds) if not os.path.exists(os.path.join(runs, f"{task}_w{i}_{nz}_s{s}.json"))]
    if not todo:
        return 0
    w, m, d = _scene(task, i)
    tg = tuple(targets) if targets else default_targets(task, m)
    tr, tu = truths(m, d, tg)
    fz_true = float(d.geom_xpos[m.geom("floor").id][2])
    kind = GR.scene_kind(task)
    for nz, s in todo:
        t0 = time.time()
        clouds = GP.lab_clouds(m, d, w, noise=nz, rng=np.random.default_rng(s))
        t1 = time.time()
        der, info = GR.measure_scene(clouds, m, tg, scene_entities=GR.SCENE_ENTITIES_ALL)
        ents = {}
        for e, fl in der.items():
            ents[e] = {f: dict(value=rec["value"], how=rec["how"], truth=float(tr[e][f]), error=_err(f, rec["value"], tr[e][f])) for f, rec in fl.items() if f in tr[e]}
        psi_true = tr["bookcase_l1_base"]["yaw"] if "bookcase_l1_base" in tr else None
        rec = dict(task=task, kind=kind, world=i, noise=nz, seed=s, targets=list(tg), entities=ents, notes=info["notes"],
                   psi=None if info["psi"] is None or psi_true is None else dict(value=info["psi"], truth=float(psi_true), error=_err("yaw", info["psi"], psi_true)),
                   floor_z=None if info["floor_z"] is None else dict(value=info["floor_z"], truth=fz_true, error=info["floor_z"] - fz_true),
                   truth_union=None if tu is None else {k: float(v) for k, v in tu.items()},
                   cams=[c["label"] for c in clouds], timing=dict(clouds_s=t1 - t0, derive_s=time.time() - t1),
                   maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
        _write(os.path.join(runs, f"{task}_w{i}_{nz}_s{s}.json"), rec)
        miss = [(e, f) for e in tg for f in GR.G.FIELDS if f not in ents.get(e, {})]
        print(f"{task} w{i} {nz} s{s}: clouds {t1 - t0:.1f}s derive {time.time() - t1:.1f}s missing {len(miss)}", flush=True)
    return len(todo)


def _worlds(spec, shard):
    if ":" in spec:
        lo, hi = (int(x) for x in spec.split(":"))
    else:
        lo, hi = (int(x) for x in spec.split("-"))
        hi += 1
    ws = list(range(lo, hi))
    if shard:
        k, n = (int(x) for x in shard.split("/"))
        ws = ws[k::n]
    return ws


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ aggregate
def _hw_err(f, e):
    return abs(math.radians(e)) if f == "yaw" else abs(e)       # records hold yaw error in degrees; the table is in radians


def aggregate(run, train=None):
    """DIR/runs/*.json -> DIR/halfwidth_<noise>.json and DIR/ERRORS_FILL.md; the half-width of (key, field) = max |error| over the TRAIN worlds (default all) of every task of the key's kind."""
    recs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(run, "runs", "*.json")))]
    noises = sorted({r["noise"] for r in recs})
    L = [f"# Scene-probe error table (sampled): {os.path.basename(run.rstrip('/'))}", "",
         f"runs: {len(recs)}; tasks {sorted({r['task'] for r in recs})}; train worlds {train if train else 'all'}.  yaw errors in degrees in the tables, radians in halfwidth_*.json.  "
         "'max over n' = measured maximum, not a bound.  Keys: plain target (box_bookcase) or '<kind>:<target>'.", ""]
    for nz in noises:
        rs = [r for r in recs if r["noise"] == nz]
        tr = [r for r in rs if train is None or train[0] <= r["world"] < train[1]]
        te = [r for r in rs if train is not None and not (train[0] <= r["world"] < train[1])]
        keyed = lambda r, e: GR.table_key(GR.scene_kind(r["task"]), e)          # noqa: E731
        keys = sorted({keyed(r, e) for r in rs for e in r["entities"]})
        hw, L2 = {}, []
        for k in keys:
            ntr = [r for r in tr if any(keyed(r, e) == k for e in r["entities"])]
            for f in FIELDS:
                errs = [r["entities"][e][f]["error"] for r in tr for e in r["entities"] if keyed(r, e) == k and f in r["entities"][e]]
                n_miss = len(ntr) - len(errs)
                if not errs:
                    if n_miss and f != "top_z":
                        L2.append(f"| {k} | {f} | 0 | {n_miss} | - | - | - | - |")
                    continue
                ab = np.array([abs(x) for x in errs])
                hwv = _hw_err(f, max(errs, key=abs))
                hw.setdefault(k, {})[f] = {"max": hwv, "n": len(errs)}
                tcol = "-"
                if te:
                    tv = [(_hw_err(f, r["entities"][e][f]["error"]) <= hwv + 1e-12) for r in te for e in r["entities"] if keyed(r, e) == k and f in r["entities"][e]]
                    tcol = f"{sum(tv)}/{len(tv)} inside"
                L2.append(f"| {k} | {f} | {len(errs)} | {n_miss} | {np.median(ab):.3g} | {np.percentile(ab, 95):.3g} | max over n = {len(errs)}: {ab.max():.3g} | {tcol} |")
        json.dump(hw, open(os.path.join(run, f"halfwidth_{nz}.json"), "w"), indent=1)
        L += [f"## {nz}: train n = {len(tr)}" + (f", held-out test n = {len(te)}" if te else ""), "",
              "| key | field | n derived | n missing | p50 | p95 | max over n | held-out |", "|---|---|---|---|---|---|---|---|"] + L2 + [""]
        for key in ("psi", "floor_z"):
            v = [r[key]["error"] for r in tr if r.get(key)]
            if v:
                L.append(f"{key}: n = {len(v)} / {len(tr)}, max |error| over n = {max(abs(x) for x in v):.3g} ({'deg' if key == 'psi' else 'm'})")
        L.append("")
    open(os.path.join(run, "ERRORS_FILL.md"), "w").write("\n".join(L) + "\n")
    print(f"{len(recs)} runs -> {run}/ERRORS_FILL.md, halfwidth_*.json")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--aggregate", metavar="DIR", help="aggregate DIR/runs/*.json instead of running")
    ap.add_argument("--train", default=None, help="A:B train worlds of the aggregate (default all)")
    ap.add_argument("--task", default="box_bookcase")
    ap.add_argument("--targets", default=None, help="comma list (default: see the module docstring)")
    ap.add_argument("--worlds", default="0:1")
    ap.add_argument("--shard", default=None, help="K/N")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--noise", default=",".join(NOISES))
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.aggregate:
        aggregate(a.aggregate, None if a.train is None else tuple(int(x) for x in a.train.split(":")))
        return
    if not a.out:
        ap.error("--out is required")
    runs = os.path.join(a.out, "runs")
    os.makedirs(runs, exist_ok=True)
    seeds = [int(s) for s in a.seeds.split(",")]
    tg = a.targets.split(",") if a.targets else None
    for i in _worlds(a.worlds, a.shard):
        run_world(a.task, i, a.noise.split(","), seeds, tg, runs)


if __name__ == "__main__":
    main()
