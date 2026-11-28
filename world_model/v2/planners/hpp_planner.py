"""planners/hpp_planner.py -- the adapter of the HPP planner (H3): runs planners/hpp/server.py in the HPP env on a problem.json
(backends/hpp_problem.build_problem) and returns the three parts as MuJoCo-order arrays.  SIMULATION ONLY.  Imports only core + stdlib + numpy
(planners/ may not import backends/ or envs/); the HPP q -> MuJoCo order table comes from the problem.json ("mapping"), not from backends.

run(problem_json, timeout_s=None, cache_dir=None, parts=None) -> {"P1": part, "P2": part, "P3": part, "_meta": dict(key, cached, total_s, seed)}
part = dict(q (n, 18) float array: base x, y, yaw, lift, 14 arm joints (left 1..7, right 1..7), margin_m, margin_tag, grow_m, wall_s, solve_s, nodes,
            seed, length_raw, length_short, n_waypoints, validated, stats (the server's sampled clearances and closed-chain residual), hpp_q (n, nq)).
Raises core.types.PlanRefused(reason="hpp_no_path" | "hpp_error" | "missing_card", part=..., detail=...).
Cache: <cache_dir>/<sha256>.json, the key = sha256 of the problem content (its JSON without file paths + the bytes of every exported file, the problem's
out_dir prefix replaced by "<OUT>": the world, task, margins, clearance, seed, budgets and sampling numbers are all inside).  Only a solution the server
finished (parts or a refusal other than "error") is cached; a timeout or an error is not.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np

from world_model.v2.core.types import PlanRefused
from world_model.v2.planners.hpp import HPP_PYTHON

SERVER = pathlib.Path(__file__).resolve().parent / "hpp" / "server.py"
NO_PATH = ("no_path", "no_junction", "invalid_path")        # server refusal reasons -> hpp_no_path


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
    return h.hexdigest()


def _to_mujoco_order(Q, mp):
    """HPP q rows (n, nq) -> (n, 18): x, y, yaw = atan2(sin, cos), lift (lift_1 = lift_2), left arm 1..7, right arm 1..7."""
    Q = np.asarray(Q, float)
    yaw = np.unwrap(np.arctan2(Q[:, mp["sin"]], Q[:, mp["cos"]]))
    return np.column_stack([Q[:, mp["x"]], Q[:, mp["y"]], yaw, Q[:, mp["lift"]], Q[:, mp["left"]], Q[:, mp["right"]]])


def _solution(problem_json, P, timeout_s, hpp_python, parts=None):
    work = pathlib.Path(problem_json).resolve().parent
    sol_path = work / "solution.json"
    if sol_path.exists():
        sol_path.unlink()
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env.update(BIMANUAL_NO_NETWORK="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    try:
        cmd = [hpp_python, str(SERVER), str(problem_json), str(sol_path)] + (["--parts", ",".join(parts)] if parts else [])
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, env=env)
    except subprocess.TimeoutExpired:
        raise PlanRefused(f"hpp: server timeout after {timeout_s} s", reason="hpp_no_path", part="", detail=f"timeout {timeout_s} s")
    if not sol_path.exists():
        raise PlanRefused("hpp: no solution file", reason="hpp_error", part="", detail=(r.stderr or r.stdout)[-1500:])
    sol = json.loads(sol_path.read_text())
    return sol, r


def run(problem_json, timeout_s=None, cache_dir=None, hpp_python=HPP_PYTHON, parts=None):
    t0 = time.time()
    problem_json = pathlib.Path(problem_json).resolve()
    P = json.loads(problem_json.read_text())
    if P.get("margins", {}).get("move") is None:
        raise PlanRefused("hpp: the card margin is missing", reason="missing_card", part="P2", detail="problem.json has no move margin")
    key = content_key(problem_json, parts)
    cdir = pathlib.Path(cache_dir) if cache_dir else problem_json.parent / "cache"
    cfile = cdir / f"{key}.json"
    cached = cfile.exists()
    if cached:
        sol = json.loads(cfile.read_text())
    else:
        timeout = timeout_s if timeout_s is not None else sum(P["budget_s"].values()) + 3 * P["shortcut_s"] + 600.0
        sol, _ = _solution(problem_json, P, timeout, hpp_python, parts)
        if sol.get("refused") != "error":
            cdir.mkdir(parents=True, exist_ok=True)
            cfile.write_text(json.dumps(sol))
    if sol.get("refused"):
        reason = "hpp_no_path" if sol["refused"] in NO_PATH else "hpp_error"
        raise PlanRefused(f"hpp: {sol['refused']} in {sol.get('part')}: {str(sol.get('detail'))[:300]}", reason=reason, part=sol.get("part"),
                          detail=sol.get("detail"), server_reason=sol["refused"], parts_done=sorted(sol.get("parts", {})))
    out = {}
    for name, part in sol["parts"].items():
        hq = np.asarray(part["waypoints"], float)
        out[name] = {**{k: v for k, v in part.items() if k != "waypoints"}, "q": _to_mujoco_order(hq, P["mapping"]), "hpp_q": hq}
    out["_meta"] = dict(key=key, cached=cached, seed=P["seed"], total_s=time.time() - t0, server_total_s=sol.get("total_s"))
    return out
