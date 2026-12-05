"""M7 study (11-20): the SCENE probe adapters/geom_probe_run.measure_scene against the true boxes.  SIMULATION ONLY, no network.
python -m world_model.v2.nero.results.geom_noise_2026-11-19.study_fill --worlds 0:10 --seeds 0,1 --noise clean,zed2i_lab --out DIR [--task box_bookcase]
One JSON per (task, world, noise, seed) in DIR/runs/, atomic, skipped if present; clean = seed 0 only.  Each record: per entity per DERIVED field value / how / truth / error (the fields
measure_scene could build; the others are absent = MISSING), the floor z and the shared yaw with their errors.  Truth is read here (study only), never by measure_scene.
Reuses truth / scene builders of study.py (unchanged, so the 11-19 tables stay reproducible)."""
import argparse
import os
import time

import numpy as np

os.environ.setdefault("MUJOCO_GL", "osmesa")
import mujoco  # noqa: E402

from world_model.v2.adapters import geom_probe_run as GR  # noqa: E402
from world_model.v2.nero.contents import geom_probe as GP  # noqa: E402
from world_model.v2.nero.contents import plan_images as PI  # noqa: E402
import importlib  # noqa: E402

S = importlib.import_module("world_model.v2.nero.results.geom_noise_2026-11-19.study")


def truths(m, d):
    t = {"crate": S._fold(S._true_crate(m, d))}
    for n in ("counter", "pan_table") + GR.BOOK_ALL:
        t[n] = S._fold(S._true_geom_box(m, d, S.GEOM_OF.get(n, n)))
    return t


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", default="0:1")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--noise", default="clean,zed2i_lab")
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", default="box_bookcase")
    a = ap.parse_args(argv)
    lo, hi = (int(x) for x in a.worlds.split(":"))
    seeds = [int(s) for s in a.seeds.split(",")]
    runs = os.path.join(a.out, "runs")
    os.makedirs(runs, exist_ok=True)
    for i in range(lo, hi):
        todo = [(nz, s) for nz in a.noise.split(",") for s in ([seeds[0]] if nz == "clean" else seeds)
                if not os.path.exists(os.path.join(runs, f"{a.task}_w{i}_{nz}_s{s}.json"))]
        if not todo:
            continue
        w, m, d = S._scene(a.task, i)
        tr = truths(m, d)
        fz_true = float(d.geom_xpos[m.geom("floor").id][2])
        for nz, s in todo:
            t0 = time.time()
            clouds = GP.lab_clouds(m, d, w, noise=nz, rng=np.random.default_rng(s))
            t1 = time.time()
            der, info = GR.measure_scene(clouds, m)
            ents = {}
            for e, fl in der.items():
                ents[e] = {}
                for f, rec in fl.items():
                    if f == "top_z":
                        tv = tr[e]["top_z"]
                    elif f in tr[e]:
                        tv = tr[e][f]
                    else:
                        continue
                    ents[e][f] = dict(value=rec["value"], how=rec["how"], truth=float(tv), error=S._err(f, rec["value"], tv))
            psi_true = tr["bookcase_l1_base"]["yaw"]
            rec = dict(task=a.task, world=i, noise=nz, seed=s, entities=ents, notes=info["notes"],
                       psi=None if info["psi"] is None else dict(value=info["psi"], truth=float(psi_true), error=S._err("yaw", info["psi"], psi_true)),
                       floor_z=None if info["floor_z"] is None else dict(value=info["floor_z"], truth=fz_true, error=info["floor_z"] - fz_true),
                       cams=[c["label"] for c in clouds], timing=dict(clouds_s=t1 - t0, derive_s=time.time() - t1))
            S._write(os.path.join(runs, f"{a.task}_w{i}_{nz}_s{s}.json"), rec)
            miss = [(e, f) for e in GR.SCENE_ENTITIES for f in GR.G.FIELDS if f not in ents.get(e, {})]
            print(f"w{i} {nz} s{s}: clouds {t1 - t0:.1f}s derive {time.time() - t1:.1f}s missing {len(miss)}", flush=True)


if __name__ == "__main__":
    main()
