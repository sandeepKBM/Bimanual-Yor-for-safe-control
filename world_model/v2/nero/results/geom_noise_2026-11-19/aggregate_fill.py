"""Aggregate a study_fill run (11-20).  python -m ...aggregate_fill RUN_DIR [--train A:B]
Writes RUN_DIR/halfwidth_<noise>.json = {entity: {field: {"max": max |error| over n, "n": n}}} (yaw in radians; fields of the derived set + top_z) from the TRAIN worlds (default: all),
RUN_DIR/ERRORS_FILL.md (per entity/field/noise: n derived, n missing, p50, p95, max over n; and, with --train, the held-out check: the test worlds' errors inside the train half-width).
'max over n' is a measured maximum over the n runs, not a bound.  Guarantee: sampled."""
import glob
import json
import math
import os
import sys

import numpy as np

FIELDS = ("cx", "cy", "cz", "sx", "sy", "sz", "yaw", "top_z")


def _load(run):
    return [json.load(open(p)) for p in sorted(glob.glob(os.path.join(run, "runs", "*.json")))]


def _err(f, e):
    return abs(math.radians(e)) if f == "yaw" else abs(e)       # records hold yaw error in degrees (study._err); the table is in radians


def main(argv):
    run = argv[0]
    tr = None
    if "--train" in argv:
        a, b = (int(x) for x in argv[argv.index("--train") + 1].split(":"))
        tr = (a, b)
    recs = _load(run)
    noises = sorted({r["noise"] for r in recs})
    L = [f"# Scene-probe error table (sampled): {os.path.basename(run.rstrip('/'))}", "",
         f"runs: {len(recs)}; train worlds {tr if tr else 'all'}.  yaw errors in degrees in the tables, radians in halfwidth_*.json.  'max over n' = measured maximum, not a bound.", ""]
    for nz in noises:
        rs = [r for r in recs if r["noise"] == nz]
        train = [r for r in rs if tr is None or tr[0] <= r["world"] < tr[1]]
        test = [r for r in rs if tr is not None and not (tr[0] <= r["world"] < tr[1])]
        ents = sorted({e for r in rs for e in r["entities"]})
        hw, L2 = {}, []
        for e in ents:
            for f in FIELDS:
                errs = [r["entities"][e][f]["error"] for r in train if f in r["entities"].get(e, {})]
                n_miss = len(train) - len(errs)
                if not errs:
                    if n_miss and f != "top_z":
                        L2.append(f"| {e} | {f} | 0 | {n_miss} | - | - | - | - |")
                    continue
                ab = np.array([abs(x) for x in errs])
                hwv = _err(f, max(errs, key=abs))
                hw.setdefault(e, {})[f] = {"max": hwv, "n": len(errs)}
                tcol = "-"
                if test:
                    te = [(_err(f, r["entities"][e][f]["error"]) <= hwv + 1e-12) for r in test if f in r["entities"].get(e, {})]
                    tm = len(test) - len(te)
                    tcol = f"{sum(te)}/{len(te)} inside (+{tm} missing)"
                L2.append(f"| {e} | {f} | {len(errs)} | {n_miss} | {np.median(ab):.3g} | {np.percentile(ab, 95):.3g} | max over n = {len(errs)}: {ab.max():.3g} | {tcol} |")
        json.dump(hw, open(os.path.join(run, f"halfwidth_{nz}.json"), "w"), indent=1)
        L += [f"## {nz}: train n = {len(train)}" + (f", held-out test n = {len(test)}" if test else ""), "",
              "| entity | field | n derived | n missing | p50 | p95 | max over n | held-out |", "|---|---|---|---|---|---|---|---|"] + L2 + [""]
        for key in ("psi", "floor_z"):
            v = [r[key]["error"] for r in train if r.get(key)]
            if v:
                L.append(f"{key}: n = {len(v)} / {len(train)}, max |error| over n = {max(abs(x) for x in v):.3g} ({'deg' if key == 'psi' else 'm'})")
        L.append("")
    open(os.path.join(run, "ERRORS_FILL.md"), "w").write("\n".join(L) + "\n")
    print(f"{len(recs)} runs -> {run}/ERRORS_FILL.md, halfwidth_*.json")


if __name__ == "__main__":
    main(sys.argv[1:])
