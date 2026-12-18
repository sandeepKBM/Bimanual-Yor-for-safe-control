"""anchor_check.py -- STANDALONE (runs in the HPP env, planners.hpp.HPP_PYTHON).  SIMULATION ONLY.  Equivalence gate of the ANCHORED arm-only transit scene (pick_server.Ctx(anchor=q_start)): the robot loaded
with its base anchored at the start pose, the lift locked, and the static pairs (idle arm, chassis, carriage vs env / target) checked once and removed, against the full planar scene.

    HPP_PYTHON anchor_check.py <problem.json> <out.json> [--n N] [--seed S]

PRE-REGISTERED (2026-12-10): N = 300 configs (default), the box = base at its start pose, lift at its start value, the ACTIVE arm joints uniform in their limits, the idle arm at its start values (what the
anchored scene plans over).  Both scenes judge every config with Problem.isConfigValid.  Pass = 0 verdict flips whose full-scene coal clearance is larger than BAND_M (a flip inside the solver band is
counted apart), and the anchored scene has fewer pairs than the full one.  Not a proof: sampled equivalence over this box.
-> out.json: n, n_valid_full, n_valid_anchored, flips (list with clearance), flips_outside_band, n_pairs, static.
"""
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pick_server as S                               # noqa: E402

BAND_M = 1e-5                                          # USER 2026-11-28 (the same solver band as equiv_check.py)


def main():
    a = sys.argv
    P = json.load(open(a[1]))
    n = int(a[a.index("--n") + 1]) if "--n" in a else 300
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 0
    ctx_t = S.Ctx(P, "transit")
    q0 = np.array(P["q_start"], float)
    ctx_a = S.Ctx(P, "transit", anchor=q0, planar=ctx_t)
    st = S.Stats(ctx_t)
    rng = np.random.default_rng(seed)
    act = P["active"]
    idx = [P["q_map"][nm] for nm in P["joints"] if nm.startswith(f"{act}_arm_joint")]
    lim = [P["limits"][nm] for nm in P["joints"] if nm.startswith(f"{act}_arm_joint")]
    flips, nvf, nva = [], 0, 0
    for k in range(n):
        q = q0.copy()
        for i, (lo, hi) in zip(idx, lim):
            q[i] = rng.uniform(lo, hi)
        vf, va = ctx_t.valid(q)[0], ctx_a.valid(q)[0]
        nvf += int(vf)
        nva += int(va)
        if vf != va:
            cl = st.clearance([q])
            flips.append(dict(k=k, full=bool(vf), anchored=bool(va), min_clearance_m=float(min(cl["env"][0], cl["target"][0], cl["self"][0]))))
    radii = {}
    for kind in ("transit", "approach", "lift", "escape"):                      # the swept-sphere radius per shape class and leg (review 2026-12-10: the extra margin on env + target only)
        if kind == "escape" and "target_escape" not in P:
            continue
        c_ = ctx_t if kind == "transit" else S.Ctx(P, kind)
        cl = {"robot": set(), "env": set(), "obj": set()}
        for o in c_.gm.geometryObjects:
            cl[o.name.split("/")[0]].add(round(float(o.geometry.getSweptSphereRadius()), 6))
        radii[kind] = dict(margin_m=c_.margin, margin0_m=c_.margin0, **{k: sorted(v) for k, v in cl.items()})
    out = dict(radii=radii, n=n, seed=seed, n_valid_full=nvf, n_valid_anchored=nva, flips=flips, flips_outside_band=[f for f in flips if abs(f["min_clearance_m"]) > BAND_M],
               n_pairs=dict(full=len(ctx_t.gm.collisionPairs), anchored=len(ctx_a.gm.collisionPairs)), static=ctx_a.static)
    json.dump(out, open(a[2], "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "flips"}), flush=True)


if __name__ == "__main__":
    main()
