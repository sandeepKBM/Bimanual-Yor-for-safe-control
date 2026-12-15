"""planners/hpp_planner.py -- the adapter of the HPP planner (H3): runs planners/hpp/server.py in the HPP env on a problem.json
(backends/hpp_problem.build_problem) and returns the three parts as MuJoCo-order arrays.  SIMULATION ONLY.  Imports only core + stdlib + numpy
(planners/ may not import backends/ or envs/); the HPP q -> MuJoCo order table comes from the problem.json ("mapping"), not from backends.

run(problem_json, timeout_s=None, cache_dir=None, parts=None, workers=1, tries=SEED_TRIES) -> {"P1": part, "P2": part, "P3": part,
    "_meta": dict(key, cached, total_s, seed, workers=[outcome per process])}
workers (USER 2026-11-28 default 1 = one server process, today's behaviour): N > 1 starts N server processes on the same problem with seeds
problem.seed + 0 .. N - 1 (worker 0 = the problem's own seed), each OMP_NUM_THREADS=1, each in <problem dir>/workers/w<i>/; the first whose solution
is complete and validated wins, the others are killed by PID; the cache stores the winner.  An outcome = dict(worker, seed, solved, refused, part,
solve_s (the P2 solve time, or the time to the refusal), wall_s, killed).
tries (workers = 1): a NO_PATH refusal is tried again with the next seed, one after the other, at most `tries` seeds in all (problem.seed + 0 .. tries - 1); the first
validated solution wins.  Every try passes the server's own final checks; a server error is not tried again.  _meta["workers"] lists every try, _meta["seed"] is the winner's.
A cached refusal made with fewer tries is not final: the search goes on at the next seed.
part = dict(q (n, 18) float array: base x, y, yaw, lift, 14 arm joints (left 1..7, right 1..7), margin_m, margin_tag, grow_m, wall_s, solve_s, nodes,
            seed, length_raw, length_short, n_waypoints, validated, stats (the server's sampled clearances and closed-chain residual), hpp_q (n, nq)).
Raises core.types.PlanRefused(reason="hpp_no_path" | "hpp_error" | "missing_card", part=..., detail=...).
Cache: <cache_dir>/<sha256>.json, the key = sha256 of the problem content (its JSON without file paths + the bytes of every exported file, the
problem's out_dir prefix replaced by "<OUT>": the world, task, margins, clearance, seed, budgets and sampling numbers are all inside), and the
bytes of server.py (USER 2026-11-28).  Only a
solution the server finished (parts or a refusal other than "error") is cached; a timeout or an error is not.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np

from world_model.v2.core import base_box as BX
from world_model.v2.core.types import BimanualPlan, PlanRefused, SkillCall
from world_model.v2.planners.hpp import HPP_PYTHON

SERVER = pathlib.Path(__file__).resolve().parent / "hpp" / "server.py"
NO_PATH = ("no_path", "no_junction", "invalid_path", "stats_violation", "discontinuous_path", "tilt_violation", "release_blocked")   # server refusal reasons -> hpp_no_path
SEED_TRIES = 4      # USER 2026-12-14 ("approved for all 3"): the problem's own seed and up to 3 more before a scene is refused


def content_key(problem_json, parts=None):
    """sha256 of the problem (see the module doc); `parts` (a subset run) is part of the key."""
    P = json.loads(pathlib.Path(problem_json).read_text())
    h = hashlib.sha256()
    out = P["out_dir"].encode()
    h.update(json.dumps({k: v for k, v in P.items() if k not in ("files", "out_dir")}, sort_keys=True).encode())
    h.update(json.dumps(parts).encode())
    for k in sorted(P["files"]):
        h.update(k.encode())
        h.update(pathlib.Path(P["files"][k]).read_bytes().replace(out, b"<OUT>"))
    h.update(SERVER.read_bytes())                     # USER 2026-11-28: a server change never returns an old cached answer
    h.update(json.dumps(env_versions()).encode())     # an HPP env upgrade changes the key too
    return h.hexdigest()


def env_versions():
    """the package versions of the HPP env (its conda-meta file names, e.g. hpp-core-7.0.0-<build>): sorted list; [] when the env is missing."""
    meta = pathlib.Path(HPP_PYTHON).parents[1] / "conda-meta"
    keep = ("hpp-", "pinocchio-", "coal-", "eigenpy-", "python-3")
    return sorted(f.stem for f in meta.glob("*.json") if f.name.startswith(keep)) if meta.is_dir() else []


def _to_mujoco_order(Q, mp):
    """HPP q rows (n, nq) -> (n, 18): x, y, yaw = atan2(sin, cos), lift (lift_1 = lift_2), left arm 1..7, right arm 1..7."""
    Q = np.asarray(Q, float)
    yaw = np.unwrap(np.arctan2(Q[:, mp["sin"]], Q[:, mp["cos"]]))
    return np.column_stack([Q[:, mp["x"]], Q[:, mp["y"]], yaw, Q[:, mp["lift"]], Q[:, mp["left"]], Q[:, mp["right"]]])


def _env():
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env.update(BIMANUAL_NO_NETWORK="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1",
               PYTHONHASHSEED="0")      # pyhpp's constraint graph factory lists a Python set of constraint names: without a fixed hash seed their order, and so the plan, changes at every start
    return env


def _solution(problem_json, P, timeout_s, hpp_python, parts=None, seed=None):
    work = pathlib.Path(problem_json).resolve().parent
    sol_path = work / "solution.json"
    if sol_path.exists():
        sol_path.unlink()
    try:
        cmd = [hpp_python, str(SERVER), str(problem_json), str(sol_path)] + (["--seed", str(int(seed))] if seed is not None else []) + (["--parts", ",".join(parts)] if parts else [])
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, env=_env())
    except subprocess.TimeoutExpired:
        raise PlanRefused(f"hpp: server timeout after {timeout_s} s", reason="hpp_no_path", part="", detail=f"timeout {timeout_s} s")
    if not sol_path.exists():
        raise PlanRefused("hpp: no solution file", reason="hpp_error", part="", detail=(r.stderr or r.stdout)[-1500:])
    sol = json.loads(sol_path.read_text())
    return sol, r


def _outcome(i, seed, sol, wall_s, killed):
    """one process's record from its solution.json (None when it wrote none)."""
    sol = sol or {}
    p2 = sol.get("parts", {}).get("P2", {})
    return dict(worker=i, seed=seed, solved=bool(sol) and not sol.get("refused") and bool(sol.get("parts")) and not killed,
                refused=sol.get("refused"), part=sol.get("part"), solve_s=p2.get("solve_s", sol.get("refused_info", {}).get("solve_s")),
                wall_s=wall_s, killed=killed, detail=str(sol.get("detail", ""))[:200])


def run_workers(problem_json, timeout_s, hpp_python, parts, workers, wait_all=False, junctions=None, seed0=None):
    """`workers` server processes on one problem, seeds seed0 + i (seed0 default: the problem's seed).  First complete solution wins and the rest are
    killed by PID (wait_all=True: none is killed, all run to their end or the timeout).  junctions: a solution.json with "junction_q" shared by all.
    -> (winner solution or None, [outcome], [solution per worker (None when none was written)])."""
    problem_json = pathlib.Path(problem_json).resolve()
    P = json.loads(problem_json.read_text())
    base = int(P["seed"]) if seed0 is None else int(seed0)
    work = problem_json.parent / "workers"
    procs = []
    for i in range(workers):
        wd = work / f"w{i}"
        wd.mkdir(parents=True, exist_ok=True)
        sp = wd / "solution.json"
        if sp.exists():
            sp.unlink()
        cmd = [hpp_python, str(SERVER), str(problem_json), str(sp), "--seed", str(base + i)] + (["--parts", ",".join(parts)] if parts else [])
        if junctions:
            cmd += ["--junctions", str(junctions)]
        log = open(wd / "server.log", "w")
        procs.append(dict(i=i, seed=base + i, sp=sp, log=log, t0=time.time(), done=None, killed=False,
                          p=subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=_env())))
    t0, winner = time.time(), None

    def kill(q):
        if q["p"].poll() is None:
            os.kill(q["p"].pid, signal.SIGKILL)                  # by PID (never pkill -f)
            q["p"].wait()
            q["killed"] = True
            q["done"] = time.time() - q["t0"]

    def read(q):
        if q["killed"] or not q["sp"].exists():
            return None
        try:
            return json.loads(q["sp"].read_text())
        except ValueError:
            return None

    while any(q["p"].poll() is None for q in procs):
        for q in procs:
            if q["p"].poll() is not None and q["done"] is None:
                q["done"] = time.time() - q["t0"]
                sol = read(q)
                if winner is None and sol and not sol.get("refused") and sol.get("parts"):
                    winner = q
                    if not wait_all:
                        for o in procs:
                            kill(o)
        if time.time() - t0 > timeout_s:
            for q in procs:
                kill(q)
            break
        time.sleep(0.5)
    for q in procs:
        if q["done"] is None:
            q["done"] = time.time() - q["t0"]
            sol = read(q)
            if winner is None and sol and not sol.get("refused") and sol.get("parts"):
                winner = q
        q["log"].close()
    sols = [read(q) for q in procs]
    outs = [_outcome(q["i"], q["seed"], s_, q["done"], q["killed"]) for q, s_ in zip(procs, sols)]
    if wait_all:
        for o, q, s_ in zip(outs, procs, sols):
            o["solved"] = bool(s_) and not s_.get("refused") and bool(s_.get("parts"))
    win = read(winner) if winner else None
    if win is not None:
        for o in outs:
            o["solved"] = o["worker"] == winner["i"] if not wait_all else o["solved"]
    return win, outs, sols


def timed_full_q(Y, full_q, mp):
    """the executed reference Y (n, 17) [x, y, yaw, left 7, right 7] -> FULL HPP rows: a copy of full_q (n, nq_full: the spline of the planned FULL q
    at the same path parameter, for the crate freeflyer and the lift) with x, y, cos yaw, sin yaw and both arms overwritten from Y, and the crate
    quaternion renormalised.  Inverse of _to_mujoco_order on the robot entries."""
    Q = np.array(full_q, float)
    Y = np.asarray(Y, float)
    Q[:, mp["x"]], Q[:, mp["y"]] = Y[:, 0], Y[:, 1]
    Q[:, mp["cos"]], Q[:, mp["sin"]] = np.cos(Y[:, 2]), np.sin(Y[:, 2])
    Q[:, mp["left"]], Q[:, mp["right"]] = Y[:, 3:10], Y[:, 10:17]
    qn = np.linalg.norm(Q[:, -4:], axis=1, keepdims=True)
    Q[:, -4:] = Q[:, -4:] / np.where(qn > 0, qn, 1.0)
    return Q


def recheck(problem_json, solution_json, timed, out_json, timeout_s=600.0, hpp_python=HPP_PYTHON):
    """USER 2026-11-29 "yes to 1": the timed path of each part (timed = {part: (n, nq) FULL HPP rows}, every control period) judged by the
    server's coal stats with the same needs as the planned path (server.py --recheck).  -> the recheck dict; PlanRefused("hpp_timed_clearance")
    when a part's sampled clearance is below its need, ("hpp_error") when the check could not run or a part could not be checked."""
    tj = pathlib.Path(out_json).with_suffix(".timed.json")
    tj.write_text(json.dumps({k: np.asarray(v, float).tolist() for k, v in timed.items()}))
    cmd = [hpp_python, str(SERVER), str(problem_json), str(out_json), "--recheck", str(tj), "--solution", str(solution_json)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, env=_env())
    except subprocess.TimeoutExpired:
        raise PlanRefused(f"hpp: recheck timeout after {timeout_s} s", reason="hpp_error", part="", detail="recheck timeout")
    if not pathlib.Path(out_json).exists():
        raise PlanRefused("hpp: recheck wrote no file", reason="hpp_error", part="", detail=(r.stderr or r.stdout)[-1500:])
    res = json.loads(pathlib.Path(out_json).read_text())
    unk = [n for n, v in res["parts"].items() if v["ok"] is None]
    if unk:
        raise PlanRefused(f"hpp: timed path not checked for {unk}", reason="hpp_error", part=unk[0], detail=res["parts"][unk[0]].get("why", ""))
    bad = {n: v["bad"] for n, v in res["parts"].items() if not v["ok"]}
    if bad:
        n0 = next(iter(bad))
        raise PlanRefused(f"hpp: timed path below its clearance need: {bad}", reason="hpp_timed_clearance", part=n0, detail=json.dumps(bad)[:1500])
    return res


def run(problem_json, timeout_s=None, cache_dir=None, hpp_python=HPP_PYTHON, parts=None, workers=1, tries=SEED_TRIES):
    t0 = time.time()
    problem_json = pathlib.Path(problem_json).resolve()
    P = json.loads(problem_json.read_text())
    if P.get("margins", {}).get("move") is None:
        raise PlanRefused("hpp: the card margin is missing", reason="missing_card", part="P2", detail="problem.json has no move margin")
    key = content_key(problem_json, parts)
    cdir = pathlib.Path(cache_dir) if cache_dir else problem_json.parent / "cache"
    cfile = cdir / f"{key}.json"
    sol = json.loads(cfile.read_text()) if cfile.exists() else None
    done = list((sol or {}).get("workers") or [])
    cached = sol is not None and not (workers <= 1 and sol.get("refused") in NO_PATH and len(done) < tries)
    if not cached:
        timeout = timeout_s if timeout_s is not None else sum(P["budget_s"].values()) + 3 * P["shortcut_s"] + 600.0
        if workers <= 1:
            for k in range(len(done), max(1, int(tries))):
                seed = int(P["seed"]) + k
                sol, _ = _solution(problem_json, P, timeout, hpp_python, parts, seed)
                done.append(_outcome(k, seed, sol, sol.get("total_s"), False))
                if sol.get("refused") not in NO_PATH:
                    break
            sol["workers"] = done
        else:
            sol, outs, sols = run_workers(problem_json, timeout, hpp_python, parts, workers)
            if sol is None:
                reasons = [o["refused"] for o in outs]
                if all(s_ is None for s_ in sols):
                    raise PlanRefused(f"hpp: {workers} workers, no solution file", reason="hpp_no_path", part="",
                                      detail=str(outs)[:1500], workers=outs)
                sol = next((s_ for s_ in sols if s_ and s_.get("refused") and s_["refused"] != "error"),
                           next((s_ for s_ in sols if s_), {}))
                if not sol.get("refused"):                       # no worker finished inside the timeout: a timeout refusal
                    sol = dict(sol, refused="no_path", part="P2" if "P2" in (parts or ["P2"]) else "", detail=f"no worker finished in {timeout} s")
                sol["refused"] = sol.get("refused") or "no_path"
            sol["workers"] = outs
        if sol.get("refused") != "error":
            cdir.mkdir(parents=True, exist_ok=True)
            cfile.write_text(json.dumps(sol))
    if sol.get("refused"):
        reason = "hpp_no_path" if sol["refused"] in NO_PATH else "hpp_error"
        raise PlanRefused(f"hpp: {sol['refused']} in {sol.get('part')}: {str(sol.get('detail'))[:300]}", reason=reason, part=sol.get("part"),
                          detail=sol.get("detail"), server_reason=sol["refused"], parts_done=sorted(sol.get("parts", {})), workers=sol.get("workers"))
    out = {}
    for name, part in sol["parts"].items():
        hq = np.asarray(part["waypoints"], float)
        out[name] = {**{k: v for k, v in part.items() if k != "waypoints"}, "q": _to_mujoco_order(hq, P["mapping"]), "hpp_q": hq}
    won = next((w["seed"] for w in reversed(sol.get("workers") or []) if w.get("solved")), P["seed"])
    out["_meta"] = dict(key=key, cached=cached, seed=won, total_s=time.time() - t0, server_total_s=sol.get("total_s"),
                        workers=sol.get("workers"))
    return out


NAME = "hpp"
A_PLAN_DEFAULT = 1.0             # USER 2026-12-04 ("third is good okay"): the acceleration scale a_plan when the task names none (the smoke default of runs/hpp_wb_smoke)


class HPPPlanner:
    """types.Planner: whole-body HPP plan -> timed core.types Segments.  plan(ws, task, sim): sim.episode = a CarryEpisode (its world is the problem's world);
    task = SkillCall(args=dict(cmd, a_plan, seed, out_dir, timeout_s, task)) or anything else (the defaults).  The problem build comes
    from the adapter layer, resolved through core.registry (planners/ may not import backends/); the base command box is core/base_box.  A fresh solve needs the HPP env (planners/hpp.HPP_PYTHON);
    a problem with a cached solution (content key, run()) needs no env.  Raises PlanRefused when HPP finds no plan, RuntimeError("hpp env unavailable: ...")
    when a fresh solve is needed and the env is missing.  Executes through executor.run_segments (not the static_cell / Rule 1 paths: there is no certificate)."""
    name = NAME

    def capabilities(self):                                              # target-state design (core.types.GoalPlanner): planners/hpp_goal_planner.py
        from world_model.v2.planners import hpp_goal_planner as GP
        return GP.capabilities()

    def plan_goals(self, ws, goals, sim, theta, opts):
        from world_model.v2.planners import hpp_goal_planner as GP
        return GP.plan_goals(self, ws, goals, sim, theta, opts)

    def plan_recovery(self, ws, plan, branch, goal, sim, theta, opts):
        from world_model.v2.planners import hpp_goal_planner as GP
        return GP.plan_recovery(self, ws, plan, branch, goal, sim, theta, opts)

    def plan(self, ws, task, sim=None, theta=None):
        import importlib
        from world_model.v2.core import registry as RG
        from world_model.v2.robots.nero_arm import travel_pose as TP
        from world_model.v2.planners import hpp_plan as HP
        ep = getattr(sim, "episode", None) if sim is not None else None
        world = getattr(ep, "world_run", None) or getattr(ep, "world", None) or ws
        if world is None:
            raise ValueError("HPPPlanner: no world (sim.episode.world_run / world, or ws)")
        args = task.args if isinstance(task, SkillCall) else {}
        if args.get("cmd") is None:
            raise ValueError("HPPPlanner: the base command is required (task args cmd=<float of core/base_box.CARD_GRID>; no default)")
        cmd = float(args["cmd"])
        box = BX.box_of(cmd)
        a_plan = float(args.get("a_plan", A_PLAN_DEFAULT))
        BSW = importlib.import_module(RG.HPP_BASE_BACKEND)
        HPR = importlib.import_module(RG.HPP_PROBLEM)
        out_dir = args.get("out_dir") or tempfile.mkdtemp(prefix="hpp_plan_", dir=os.environ.get("TMPDIR"))
        name = args.get("task", "box_stand")
        seed_arms, guess_src = BSW.hold_guess(world, name)
        pj = HPR.build_problem(out_dir, world, BSW, cmd=cmd, seed=int(args.get("seed", 0)), task=name, grasp=True, start_arms=TP.TUCKED_Q, seed_arms=seed_arms)
        cached = (pathlib.Path(pj).parent / "cache" / f"{content_key(pj)}.json").exists()
        if not cached and not pathlib.Path(HPP_PYTHON).exists():
            raise RuntimeError(f"hpp env unavailable: no interpreter at {HPP_PYTHON} (a fresh solve needs it) and no cached solution for this problem")
        sol = run(pj, timeout_s=args.get("timeout_s"))
        segs, summ = HP.segments(sol, (box.v, box.a, box.w, box.alpha), a_plan=a_plan, cmd=cmd)
        return BimanualPlan(segments=segs, planner=NAME,
                            provenance=dict(base_cmd=cmd, box=BX.as_dict(box), a_plan=a_plan, problem=str(pj), meta=sol.get("_meta"), timing=summ, grasp_guess=guess_src),
                            assumptions=dict(base_cmd=dict(value=cmd, tag="ASSUMED"), a_plan=dict(value=a_plan, tag="ASSUMED" if "a_plan" in args else "USER 2026-12-04")))
