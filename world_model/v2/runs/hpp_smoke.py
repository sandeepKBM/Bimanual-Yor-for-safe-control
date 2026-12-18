"""runs/hpp_smoke.py -- H3 smoke: the nominal box_stand world (--task: another base carry task), truth backend (base_sweep): build the HPP problem, run the HPP server through the
adapter, print per part: solved, wall time, nodes, path length, the sampled min clearance (coal, every validation step of path parameter) against that
part's margin, and the closed-chain grasp residual max (tab grasp with a claw tilt: per claw, the translation of the claw frame off the tab-centre handle and the rotation off the free tilt axis, the rotation NOT turned into a lever-arm displacement; pot / fixed grasp: left- vs right-hand crate pose).  SIMULATION ONLY.

    PYTHONPATH=<worktree root> python -m world_model.v2.runs.hpp_smoke --out <dir> [--parts P1,P2,P3] [--seed 0] [--budget P2=300] [--timeout 580]
    [--workers 1]
Needs the HPP env (planners/hpp HPP_PYTHON).  A refusal is printed with its reason and detail (never a crash)."""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cmd", type=float, required=True, help="base command x of core/base_box.box_of (no default)")
    ap.add_argument("--parts", default=None, help="default: P1,P2,P3 (grasp mode: G0,G1,G2,P1,P2,P3)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", action="append", default=[], help="PART=seconds, repeatable")
    ap.add_argument("--timeout", type=float, default=None)
    ap.add_argument("--workers", type=int, default=1, help="parallel server processes, the first complete solution wins (USER 2026-11-28 default 1)")
    ap.add_argument("--task", default="box_stand", help="a base carry task of the grasp mode (box_stand, box_shelf)")
    ap.add_argument("--world", type=int, default=0)
    ap.add_argument("--nominal", type=int, default=1)
    ap.add_argument("--hold-procs", type=int, default=1, help="grasp mode: processes for the hold-solver grid (size from the idle cores)")
    ap.add_argument("--base-solve", default="free", choices=["free", "locked"],
                    help="free (USER 2026-11-29): grasp / goal base poses solved with the arms from guesses; locked: the 11-28 draws")
    ap.add_argument("--hold-grid", type=int, default=-1, help="grasp mode: 1 = hold-solver grid seeds, 0 = none, -1 = auto (locked: on, free: off)")
    ap.add_argument("--geom-reset", default="", help="drawn world: these geom_prior.GROUPS at nominal (comma list: pos,dx,dy,yaw,counter,size,goal)")
    ap.add_argument("--geom-only", default=None, help="drawn world: only these geom_prior.GROUPS drawn, the rest at nominal (comma list)")
    ap.add_argument("--grasp", type=int, default=0, help="1 = HPP plans the grasp (free arms at travel_pose.TUCKED_Q; parts G0, G1, G2 first)")
    a = ap.parse_args(argv)
    from world_model.v2.backends import base_sweep as BSW
    from world_model.v2.backends import hpp_problem as HPR
    from world_model.v2.core.types import PlanRefused
    from world_model.v2.envs.table_behind.worlds import behind_world
    from world_model.v2.planners import hpp_planner as HPL
    _, w = behind_world(a.task, a.world, nominal=bool(a.nominal))
    if not a.nominal and (a.geom_reset or a.geom_only is not None):
        from world_model.v2.nero.base import geom_prior as GP
        gl = lambda v: [g for g in v.split(",") if g]
        d = GP.with_groups(GP.draw(a.task, a.world), reset=gl(a.geom_reset), only=None if a.geom_only is None else gl(a.geom_only))
        w = GP.apply(behind_world(a.task, a.world, nominal=True)[1], d)
        print(f"geometry: reset {a.geom_reset or '-'}, only {a.geom_only}: {d}", flush=True)
    t0 = time.time()
    budget = {k: float(v) for k, v in (b.split("=") for b in a.budget)}
    kw = {}
    if a.grasp:
        from world_model.v2.backends.carry import nyu_hold as NH
        from world_model.v2.robots.nero_arm import travel_pose as TP
        try:
            seed_arms = BSW.hold_q(w)                              # a projection guess only
        except NH.GraspUnreachable:
            seed_arms = BSW.hold_q(behind_world(a.task, 0, nominal=True)[1])
            print("no hold pose at the start base: the projection guess of JG is the NOMINAL world's hold", flush=True)
        cells = None
        if a.hold_grid == 1 or (a.hold_grid == -1 and a.base_solve == "locked"):
            t1 = time.time()
            cells = HPR.grasp_cells(w, procs=a.hold_procs)
            print(f"hold-solver grid: {len(cells[0])} of {cells[1]} cells have a hold ({time.time() - t1:.1f} s)", flush=True)
        kw = dict(grasp=True, start_arms=TP.TUCKED_Q, seed_arms=seed_arms, hold_cells=cells)
    pj = HPR.build_problem(a.out, w, BSW, a.cmd, seed=a.seed, budget=budget, task=a.task, base_solve=a.base_solve, **kw)
    P = json.loads(pathlib.Path(pj).read_text())
    mg, tg = P["margins"], P["margins"]["tags"]
    print(f"problem built in {time.time() - t0:.1f} s: {pj}\n  margins: still {mg['still'] * 1e3:.1f} mm ({tg['m_still'][:60]}), "
          f"move {mg['move'] * 1e3:.1f} mm (card cmd={tg['base_cmd']:g} {tg['card_margin_m'] * 1e3:.1f} mm)\n"
          f"  budgets {P['budget_s']} s, seed {P['seed']}, fast {P.get('fast')}", flush=True)
    parts = (a.parts or ("G0,G1,G2,P1,P2,P3" if a.grasp else "P1,P2,P3")).split(",")
    try:
        r = HPL.run(pj, timeout_s=a.timeout, parts=parts, workers=a.workers)
    except PlanRefused as e:
        print(f"REFUSED reason={e.info.get('reason')} part={e.info.get('part')} server={e.info.get('server_reason')}: {str(e)[:600]}")
        for o in e.info.get("workers") or []:
            print(f"  worker {o['worker']} seed {o['seed']}: solved={o['solved']} refused={o['refused']} solve_s={o['solve_s']} "
                  f"wall_s={o['wall_s']:.1f}")
        sol = pathlib.Path(pj).with_name("solution.json")
        if sol.exists():
            for n, p in json.loads(sol.read_text()).get("parts", {}).items():
                _print_part(n, {k: v for k, v in p.items() if k != "waypoints"}, p.get("n_waypoints"))
        return 1
    for n in parts:
        p = r[n]
        _print_part(n, p, len(p["q"]), q=p["q"])
    print(f"meta {r['_meta']}")
    for o in r["_meta"].get("workers") or []:
        print(f"  worker {o['worker']} seed {o['seed']}: solved={o['solved']} refused={o['refused']} solve_s={o['solve_s']} wall_s={o['wall_s']:.1f} "
              f"killed={o['killed']}")
    return 0


def _print_part(n, p, nw, q=None):
    s = p["stats"]
    L = np.linalg.norm(np.diff(q, axis=0), axis=1).sum() if q is not None else float("nan")
    base = np.linalg.norm(np.diff(q[:, :2], axis=0), axis=1).sum() if q is not None else float("nan")
    ok = s["min_grown_pair_real_clearance_m"] >= p["margin_m"] - 1e-9
    c, rl = s["min_grown_pair_real_clearance_m"] * 1e3, p["margin_m"] * 1e3
    print(f"{n}: solved=True validated={p['validated']} wall {p['wall_s']:.1f} s (solve {p['solve_s']:.1f}, shortcut {p['shortcut_s']:.1f}) "
          f"nodes {p['nodes']} seed {p['seed']}\n"
          f"    path: HPP length raw {p['length_raw']:.3f} -> short {p['length_short']:.3f}, {nw} waypoints, MuJoCo-q arc {L:.3f}, "
          f"base xy travel {base:.3f} m\n"
          f"    min real clearance (grown pairs, n = {s['n_samples']} samples, capped at {s['prune_cap_m']} m) {c:.2f} mm vs margin "
          f"{rl:.2f} mm: {'OK' if ok else 'BELOW'}; worst {s['worst_grown_pair']}\n"
          f"    crate vs REAL support {s['min_real_support_pair_m'] * 1e3:.2f} mm, floor {s['min_floor_pair_m'] * 1e3:.2f} mm, "
          f"robot-crate (non-claw) {s['min_robot_crate_pair_m'] * 1e3:.1f} mm, self {s['min_self_pair_m'] * 1e3:.1f} mm")
    if s.get("min_crate_grown_pair_real_m") is not None:
        print(f"    grasp pairs: robot vs crate body {s['min_crate_grown_pair_real_m'] * 1e3:.2f} mm, claw vs own tab "
              f"{s['min_tab_own_m'] * 1e3:.2f} mm, other vs tab {s['min_tab_other_m'] * 1e3:.2f} mm; need {s.get('need_m')}")
    if s["closed_chain_residual_max_m"] is not None:
        print(f"    closed-chain grasp residual max (translation | rotation; see Stats.residual for what each is) {s['closed_chain_residual_max_m'] * 1e3:.4f} mm / "
              f"{s['closed_chain_residual_max_rad']:.2e} rad")


if __name__ == "__main__":
    raise SystemExit(main())
