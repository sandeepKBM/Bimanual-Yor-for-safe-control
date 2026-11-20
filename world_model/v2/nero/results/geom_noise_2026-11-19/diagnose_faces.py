"""Why does the 11-19 depth box fit never observe most bookcase-board fields?  (11-20)  SIMULATION ONLY.
python -m world_model.v2.nero.results.geom_noise_2026-11-19.diagnose_faces 0,5,12 [noise]  -> per world, per board, per camera: the number of the board's points ON each of its six faces
(within 4 mm of the face plane, board frame; 'x+' = the front / opening side), then the measure_box face list (kind, normal, offset, n points, cameras) and its `why`.
Truth (geom pose / size) is read here, to name the faces; the fit never sees it."""
import importlib
import os
import sys

os.environ.setdefault("MUJOCO_GL", "osmesa")
import numpy as np  # noqa: E402

S = importlib.import_module("world_model.v2.nero.results.geom_noise_2026-11-19.study")
GP = S.GP


def main(argv):
    nz = argv[1] if len(argv) > 1 else "clean"
    for i in (int(x) for x in argv[0].split(",")):
        w, m, d = S._scene("box_bookcase", i)
        clouds = GP.lab_clouds(m, d, w, noise=nz, rng=np.random.default_rng(0))
        print(f"== world {i} noise {nz}  cameras {[c['label'] for c in clouds]}")
        for n in [b for b in S.BOARDS if b != "pan_table"]:
            ids = GP.entity_geoms(m, n)
            g = m.geom(n).id
            R, hs = d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
            print(f" {n:20s} full size {[round(float(2 * x), 3) for x in hs]}")
            for c in clouds:
                P = c["points"][np.isin(c["geom_ids"], ids)]
                L = (P - d.geom_xpos[g]) @ R
                cnt = {"xyz"[a] + ("+" if sg > 0 else "-"): int((np.abs(L[:, a] - sg * hs[a]) < 0.004).sum()) for a in range(3) for sg in (1, -1)}
                print(f"    {c['label']:11s} n={len(P):7d} {({k: v for k, v in cnt.items() if v})}")
            r = GP.measure_box(clouds, ids)
            print("    fit: observed", [f for f, v in r["fields"].items() if v["observed"]], "| why:", r["why"])
            for f in r["faces"]:
                print(f"      face {f['kind']:5s} normal {np.round(f['normal'], 3).tolist()} offset {f['offset']:.4f} n={f['n_points']} cams={f['cams']}")


if __name__ == "__main__":
    main(sys.argv[1:])
