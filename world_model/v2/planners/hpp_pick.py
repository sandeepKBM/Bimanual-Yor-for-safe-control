"""planners/hpp_pick.py -- the adapter of the whole-body one-arm pick planner (planners/hpp/pick_server.py).  SIMULATION ONLY.  H2.

    run(problem_json, timeout_s=QUERY_TIMEOUT_S, cache_dir=None) -> solution dict (the server's solution.json + "_meta")
    Raises HppPickRefused(code, reason, detail) with code in REFUSALS.

The server runs in the HPP env (planners.hpp.HPP_PYTHON; westeros only).  Refusal codes (what the teleop pick reports):
  grasp_unreachable  the server found no pre-grasp configuration with valid approach and lift legs (server reason "no_goal": the claw pose is out of reach, or its legs collide)
  unseen_extent      no goal whose approach / back-off legs clear the SIZED box (tracking off): enable object tracking
  hpp_start_invalid  the start is invalid even against the scanned box; hpp_start_escape: no straight retreat out of the sized box
  hpp_no_path        no transit path in the budget, or the planned path failed its validation / sampled stats (server reasons no_path, invalid_path, stats_violation)
  hpp_error          the server crashed, wrote no solution, or the HPP env is missing and no cached solution exists
  timeout            the query exceeded QUERY_TIMEOUT_S (the server process group is killed)
Cache: <cache_dir>/<sha256>.json, key = the problem content (its JSON without file paths + the bytes of every exported file, the out_dir prefix replaced by "<OUT>") + the bytes of
pick_server.py + the HPP env's package versions (hpp_planner.env_versions).  Only a finished answer (a solution or a refusal other than "error") is cached; a timeout or an error is not.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import signal
import subprocess
import time

from world_model.v2.planners import hpp_planner as HPL
from world_model.v2.planners.hpp import HPP_PYTHON

SERVER = pathlib.Path(__file__).resolve().parent / "hpp" / "pick_server.py"
QUERY_TIMEOUT_S = 600.0          # ASSUMED (raised to the user): wall-time limit of one whole-body pick query (goal search + BiRRT budget 60 s + shortcut + validation; westeros is shared, load 20-40 on 4 cores measured 2026-12-09)
WESTEROS_WORK = pathlib.Path("/data/local/ss5772/hpp_pick")         # out / cache root on westeros (the HPP env lives there too)
REFUSALS = ("grasp_unreachable", "hpp_no_path", "hpp_error", "timeout", "unseen_extent", "hpp_start_invalid", "hpp_start_escape")
_MAP = {"no_goal": "grasp_unreachable", "no_path": "hpp_no_path", "invalid_path": "hpp_no_path", "stats_violation": "hpp_no_path",
        "unseen_extent": "unseen_extent", "start_invalid": "hpp_start_invalid", "start_escape": "hpp_start_escape"}


class HppPickRefused(Exception):
    def __init__(self, code, reason, detail=""):
        super().__init__(f"{code}: {reason}")
        self.code, self.reason, self.detail = code, reason, detail


def default_work_dir():
    """where problem files and the cache go: westeros local disk when it exists, else the session temp dir."""
    return WESTEROS_WORK if WESTEROS_WORK.parent.is_dir() else pathlib.Path(os.environ.get("TMPDIR", "/tmp")) / "hpp_pick"


def content_key(problem_json):
    P = json.loads(pathlib.Path(problem_json).read_text())
    out = P["out_dir"].encode()
    h = hashlib.sha256()
    h.update(json.dumps({k: v for k, v in P.items() if k not in ("files", "out_dir")}, sort_keys=True).encode().replace(out, b"<OUT>"))
    for k in sorted(P["files"]):
        h.update(k.encode())
        h.update(pathlib.Path(P["files"][k]).read_bytes().replace(out, b"<OUT>"))
    h.update(SERVER.read_bytes())
    h.update(json.dumps(HPL.env_versions()).encode())
    return h.hexdigest()


def _refusal(sol):
    code = _MAP.get(sol.get("refused"), "hpp_error")
    return HppPickRefused(code, f"{sol.get('refused')} at {sol.get('part')}: {str(sol.get('detail', ''))[:300]}", detail=json.dumps(sol.get("refused_info", {}), default=str)[:500])


def run(problem_json, timeout_s=QUERY_TIMEOUT_S, cache_dir=None, hpp_python=HPP_PYTHON):
    pj = pathlib.Path(problem_json).resolve()
    cache = pathlib.Path(cache_dir) if cache_dir else pj.parent.parent / "cache"
    key = content_key(pj)
    cf = cache / f"{key}.json"
    if cf.exists():
        sol = json.loads(cf.read_text())
        sol["_meta"] = dict(key=key, cached=True, total_s=0.0)
        if sol.get("refused"):
            raise _refusal(sol)
        return sol
    if not pathlib.Path(hpp_python).exists():
        raise HppPickRefused("hpp_error", f"hpp env unavailable: no interpreter at {hpp_python} and no cached solution for this problem")
    sp = pj.parent / "solution.json"
    if sp.exists():
        sp.unlink()
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    t0 = time.time()
    proc = subprocess.Popen([str(hpp_python), str(SERVER), str(pj), str(sp)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, start_new_session=True)
    try:
        out, _ = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        raise HppPickRefused("timeout", f"the whole-body pick query exceeded {timeout_s:.0f} s (QUERY_TIMEOUT_S, ASSUMED)")
    wall = time.time() - t0
    if not sp.exists():
        raise HppPickRefused("hpp_error", "the HPP server wrote no solution", detail=(out or "")[-1500:])
    sol = json.loads(sp.read_text())
    sol["_meta"] = dict(key=key, cached=False, total_s=wall)
    if sol.get("refused") != "error":
        cache.mkdir(parents=True, exist_ok=True)
        tmp = cf.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps({k: v for k, v in sol.items() if k != "_meta"}))
        os.replace(tmp, cf)
    if sol.get("refused"):
        raise _refusal(sol)
    return sol
