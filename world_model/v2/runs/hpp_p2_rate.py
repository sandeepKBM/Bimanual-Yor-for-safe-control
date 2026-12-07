"""runs/hpp_p2_rate.py -- the P2 (carry) success rate of the HPP planner: N server processes on the SAME problem and the
SAME junctions J1, J2, different planner seeds, all run to their end (no early kill).  SIMULATION ONLY.

    PYTHONPATH=<worktree root> python -m world_model.v2.runs.hpp_p2_rate --out <dir> --workers 16 --budget 300 [--world 0] [--nominal 1] [--seed 0]

Steps: build the nominal box_bookcase problem (P2 budget = --budget); draw J1, J2 once (server --junctions-only, seed --seed); start --workers
processes (seeds seed .. seed + N - 1, OMP_NUM_THREADS=1) on `--parts P2 --junctions <that file>`; wait for all; print and write
<out>/p2_rate.json: per worker seed, solved, solve_s (the time to the path, or to the budget), nodes, HPP path length (after the random shortcut), the
sampled min real clearance of the grown pairs.  The planner's own RNG is not seedable in pyhpp (server.py), so a seed index labels a process, it does
not reproduce a run.  The rate is over this one world and one J1, J2 pair: n = workers; the interval is the exact binomial (Clopper-Pearson, 95%).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import time

N_WORKERS_DEFAULT = 16        # USER 2026-11-28: the number of parallel P2 processes of a rate measurement (the task's number)
BUDGET_P2_DEFAULT = 300.0     # USER 2026-11-28: P2 time cap per process [s] (as hpp_problem.BUDGET_S)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cmd", type=float, required=True, help="base command x of core/base_box.box_of (no default)")
    ap.add_argument("--workers", type=int, default=N_WORKERS_DEFAULT)
    ap.add_argument("--budget", type=float, default=BUDGET_P2_DEFAULT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--world", type=int, default=0)
    ap.add_argument("--nominal", type=int, default=1)
    ap.add_argument("--all", action="store_true", help="run every worker to its end (the only mode of this script; kept for the command line)")
    a = ap.parse_args(argv)
    from world_model.v2.backends import base_sweep as BSW
    from world_model.v2.backends import hpp_problem as HPR
    from world_model.v2.envs.table_behind.worlds import behind_world
    from world_model.v2.planners import hpp_planner as HPL
    out = pathlib.Path(a.out).resolve()
    _, w = behind_world("box_bookcase", a.world, nominal=bool(a.nominal))
    pj = HPR.build_problem(out, w, BSW, a.cmd, seed=a.seed, budget=dict(P2=a.budget), task="box_bookcase")
    jf = out / "junctions.json"
    t0 = time.time()
    r = subprocess.run([HPL.HPP_PYTHON, str(HPL.SERVER), pj, str(jf), "--parts", "P2", "--junctions-only", "--seed", str(a.seed)],
                       capture_output=True, text=True, env=HPL._env(), timeout=900)
    sol = json.loads(jf.read_text()) if jf.exists() else {}
    if sol.get("refused") or "junction_q" not in sol:
        print(f"junctions failed: {sol.get('refused')} {str(sol.get('detail'))[:300]} {r.stderr[-300:]}")
        return 1
    print(f"junctions J1, J2 drawn in {time.time() - t0:.1f} s (seed {a.seed}); starting {a.workers} workers, P2 budget {a.budget:.0f} s", flush=True)
    t1 = time.time()
    _, outs, sols = HPL.run_workers(pj, a.budget + 600.0, HPL.HPP_PYTHON, ["P2"], a.workers, wait_all=True, junctions=str(jf), seed0=a.seed)
    rows = []
    for o, s in zip(outs, sols):
        p2 = (s or {}).get("parts", {}).get("P2", {})
        st = p2.get("stats", {})
        rows.append(dict(seed=o["seed"], solved=bool(o["solved"]), solve_s=o["solve_s"], wall_s=o["wall_s"], nodes=p2.get("nodes"),
                         length_short=p2.get("length_short"), length_raw=p2.get("length_raw"), validated=p2.get("validated"),
                         min_grown_pair_real_clearance_m=st.get("min_grown_pair_real_clearance_m"), refused=o["refused"], detail=o["detail"]))
    PJ = json.loads(pathlib.Path(pj).read_text())
    k, n = sum(r_["solved"] for r_ in rows), len(rows)
    try:
        from scipy.stats import binomtest
        ci = binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
        ci = [float(ci.low), float(ci.high)]
    except Exception:
        ci = None
    rec = dict(workers=n, budget_s=a.budget, solved=k, rate=k / n, ci95_exact=ci, junction_seed=a.seed, wall_s=time.time() - t1,
               margin_m=PJ["margins"]["move"], fast=PJ.get("fast"), rows=rows,
               note="one world, one J1/J2 pair; the planner RNG is not seedable (seed = process label)")
    (out / "p2_rate.json").write_text(json.dumps(rec, indent=1))
    f = lambda v, fmt: "-" if v is None else format(v, fmt)
    print(f"{'seed':>5} {'solved':>6} {'solve_s':>8} {'nodes':>6} {'length':>7} {'min grown real clr [mm]':>24}")
    for r_ in rows:
        c = r_["min_grown_pair_real_clearance_m"]
        print(f"{r_['seed']:>5} {str(r_['solved']):>6} {f(r_['solve_s'], '.1f'):>8} {f(r_['nodes'], 'd'):>6} {f(r_['length_short'], '.3f'):>7} "
              f"{f(None if c is None else c * 1e3, '.2f'):>24}")
    print(f"solved {k}/{n}, exact 95% interval {ci}; wall {rec['wall_s']:.0f} s; written {out / 'p2_rate.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
