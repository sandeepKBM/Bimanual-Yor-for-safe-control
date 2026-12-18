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
validated solution wins.  Every try passes the server's own final checks; a server error is not tried again, nor is a planner_defect (part gap, fail-closed guard: reason hpp_error) or a
start / goal config invalid that no seed changes (start_in_collision / goal_in_collision with refused_info["seed_independent"]; reason hpp_no_path); a server timeout of one seed is that seed's no_path (the next seed is
tried, the refusal is not cached).  workers > 1: a solution with a part gap is no winner.  _meta["workers"] lists every try, _meta["seed"] is the winner's.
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
JAW_OPENING = pathlib.Path(__file__).resolve().parents[1] / "robots" / "nero_arm" / "jaw_opening.py"      # the server imports it (the closed jaw angle at the solved tilt)
NO_PATH = ("no_path", "no_junction", "invalid_path", "stats_violation", "discontinuous_path", "tilt_violation", "claw_tilt_violation", "claw_crate_collision", "release_blocked")   # server refusal reasons -> hpp_no_path, tried again at the next seed
ENDPOINT = ("start_in_collision", "goal_in_collision")   # a part's start / goal config is invalid (server.endpoint_refusal): reason hpp_no_path (the failure record reads it), but tried again at the next seed only when the config came from a seed's sampling (refused_info["seed_independent"] false)
DEFECT = "planner_defect"   # this module's own part_gap check and the server's fail-closed guards: a defect of the plan or the planner, reason hpp_error, never tried again with another seed
PART_ORDER = ("G0", "G1", "G2", "P1", "P2", "P3")
PART_GAP_TOL = 1e-4   # ASSUMED [rad, m] (numerics, 2026-12-15): consecutive parts share their junction configuration exactly (the gap of a sound solution is 0.0); a larger gap in the arms / lift / base x, y, yaw / crate xyz means a part did not reach its junction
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
    h.update(JAW_OPENING.read_bytes())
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


# ---- solution_world_mismatch (2026-12-15, wp-place-1215): a SAVED solution is only valid in the world it was planned for
SOLUTION_WORLD_MISMATCH = "solution_world_mismatch"
NUM_SLACK_M, NUM_SLACK_RAD = 1e-6, 1e-6      # MODEL: float slack of the comparison (world 3's plan sits at the table max, off it by 5.5e-8 rad between two measurement runs); 1 um / 0.00006 deg, far below any pose error
# Tolerances are NOT chosen here: the caller derives them per entity from the MEASURED perception error table of the task's noise level (runs/hpp_wb_smoke.derive_tol: translation =
# hypot(max |cx err|, max |cy err|), yaw = max |yaw err|, max over the table's n; tag MEASURED with the table path and n).  No table -> the caller refuses (err_table_missing).  A plan made
# on the measured scene can differ from the sim by up to that error and no more; a plan made for another world differs by far more (stale w2: 48 mm / 5.8 deg crate, 104 mm / 3.0 deg counter2).


def _yaw_of_quat(q):
    x, y, z, w = (float(v) for v in q)
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _env_links(urdf_path, names):
    """{name: (x, y, yaw, top_z)} of the box links `names` of an exported env.urdf (a fixed joint "<name>_fix" with origin xyz / rpy, a box of size sx sy sz; top = z + sz / 2)."""
    import re
    txt = pathlib.Path(urdf_path).read_text()
    out = {}
    for n in names:
        j = re.search(r'<joint name="%s_fix"[^>]*>.*?<origin xyz="([^"]+)" rpy="([^"]+)"' % re.escape(n), txt, re.S)
        b = re.search(r'<link name="%s">.*?<box size="([^"]+)"' % re.escape(n), txt, re.S)
        if j is None or b is None:
            continue
        xyz, rpy, size = (np.array(v.split(), float) for v in (j.group(1), j.group(2), b.group(1)))
        out[n] = (float(xyz[0]), float(xyz[1]), float(rpy[2]), float(xyz[2] + 0.5 * size[2]))
    return out


def check_solution_world(solution_dir, world_poses, tol=None, tol_m=None, tol_deg=None, half_turn=()):
    """a saved solution (<solution_dir>/problem.json + env/env.urdf) is run in a sim world: refuse PlanRefused(reason="solution_world_mismatch") when the problem's start crate pose
    or the poses of counter / counter2 in its env differ from the world's by more than the entity's tolerance.
    world_poses = {"crate": (x, y, yaw), "counter": (x, y, yaw), "counter2": (x, y, yaw)} read from the SIM (the runner's model).
    tol = {entity: dict(m=position tolerance [m], rad=yaw tolerance [rad], src=str)} (MEASURED, derived by the caller from the noise table); an entity of world_poses with no entry -> PlanRefused
    reason "err_table_missing" (fail closed).  tol_m / tol_deg (TESTS ONLY): one tolerance for every entity instead of `tol`.
    half_turn = the entities whose geometry is symmetric under a half turn about the vertical axis (decided from the sim MODEL by the caller: runs/hpp_wb_smoke.half_turn_symmetric); only for those the
    yaw is compared modulo 180 deg.  Every other entity (the crate, a shelf with a back panel and side walls) compares the full yaw: a shelf turned by 180 deg is a mismatch.
    -> dict(max_pos_m, max_yaw_deg, rows) on success (a row = entity, d_pos_m, d_yaw_deg, tol_m, tol_deg, planned, world).  Cause of the check: stela_sol_copy/w2 was planned for the fixed scene
    (crate x 0.3799, counter2 x -1.4006) and run in drawn world 2 (crate x 0.3317, counter2 x -1.4962): the box was put 80 mm over the stand edge and fell."""
    if tol_m is not None or tol_deg is not None:
        tol = {n: dict(m=float(tol_m if tol_m is not None else 0.0), rad=float(np.radians(tol_deg if tol_deg is not None else 0.0)), src="override (tests only)") for n in world_poses}
    d = pathlib.Path(solution_dir)
    P = json.loads((d / "problem.json").read_text())
    urdf = d / "env" / "env.urdf"
    if not urdf.exists():
        urdf = pathlib.Path(P["files"]["env_still_urdf"])
    planned = {"crate": (float(P["crate_pose"][0]), float(P["crate_pose"][1]), _yaw_of_quat(P["crate_pose"][3:7]))}
    planned.update({n: v[:3] for n, v in _env_links(urdf, [n for n in world_poses if n != "crate"]).items()})
    lost = [n for n in world_poses if n in planned and n not in (tol or {})]
    if lost:
        raise PlanRefused(f"{SOLUTION_WORLD_MISMATCH}: no measured pose-error tolerance for {lost} (noise table missing or lacks them): fail closed", reason="err_table_missing", entities=lost)
    rows, bad = [], []
    for n, (x, y, yaw) in world_poses.items():
        if n not in planned:
            continue
        px, py, pyaw = planned[n]
        dp = float(np.hypot(px - x, py - y))
        per = 180.0 if n in half_turn else 360.0     # modulo a half turn only where the model says the geometry is symmetric (the stand: the sim's counter2 geom is the 180-deg mirror of the planner's link)
        dyw = float(abs((np.degrees(pyaw - yaw) + per / 2) % per - per / 2))
        tm, td_ = float(tol[n]["m"]), float(np.degrees(tol[n]["rad"]))
        rows.append(dict(entity=n, d_pos_m=dp, d_yaw_deg=dyw, tol_m=tm, tol_deg=td_, tol_src=tol[n].get("src"), planned=[px, py, pyaw], world=[float(x), float(y), float(yaw)]))
        if dp > tm + NUM_SLACK_M or dyw > td_ + float(np.degrees(NUM_SLACK_RAD)):
            bad.append(f"{n}: planned ({px:.4f}, {py:.4f}, {np.degrees(pyaw):.2f} deg) vs world ({x:.4f}, {y:.4f}, {np.degrees(yaw):.2f} deg): {1e3 * dp:.1f} mm (tol {1e3 * tm:.1f}), {dyw:.2f} deg (tol {td_:.2f})")
    if bad:
        raise PlanRefused(f"{SOLUTION_WORLD_MISMATCH}: the saved solution was planned for another world (tolerance = the MEASURED perception error): " + "; ".join(bad),
                          reason=SOLUTION_WORLD_MISMATCH, rows=rows)
    return dict(max_pos_m=max((r["d_pos_m"] for r in rows), default=0.0), max_yaw_deg=max((r["d_yaw_deg"] for r in rows), default=0.0), rows=rows)


def _env():
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env.update(BIMANUAL_NO_NETWORK="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1",
               PYTHONHASHSEED="0")      # pyhpp's constraint graph factory lists a Python set of constraint names: without a fixed hash seed their order, and so the plan, changes at every start
    return env


def problem_gaps(P):
    """the problem.json files this server needs and the problem lacks (a problem built before a schema change: it has no key, or the file is gone) -> [name, ...]; [] when complete.  The same rule as
    planners/hpp/server.check_problem (the server env imports nothing of this repo, so the rule is written twice; tests/fast/test_hpp_problem_stale.py pins both)."""
    F, need = P.get("files") or {}, ["robot_urdf", "robot_srdf", "crate_urdf", "crate_srdf"]
    need += [f"env_{e}_{x}" for e in (P.get("envs") or {}) for x in ("urdf", "srdf")]
    if P.get("mode") == "grasp" and (P.get("grasp") or {}).get("tilt") is None:     # the pot / hold_q grasp: a second robot with the claw open (Ctx: rb = "robot_open")
        need += ["robot_open_urdf", "robot_open_srdf"]
    return [k for k in need if k not in F or not pathlib.Path(F[k]).exists()]


def require_complete(P):
    """PlanRefused(reason="hpp_problem_stale") when problem_gaps(P) is not empty."""
    gaps = problem_gaps(P)
    if gaps:
        raise PlanRefused(f"hpp: problem.json is stale or incomplete (missing {gaps}); rebuild it (backends/hpp_problem) before solving", reason="hpp_problem_stale", part="", detail=f"missing: {gaps}")


def _solution(problem_json, P, timeout_s, hpp_python, parts=None, seed=None):
    """one server run -> (solution dict, CompletedProcess).  The server writes to a TEMP name next to solution.json; the temp file is renamed onto solution.json only when it is a solved answer, or when no solved
    solution.json is there to lose (2026-12-15: a re-solve of an old problem.json wrote a KeyError refusal over a solved solution.json, after unlinking it first).  An old / incomplete problem is refused with a
    named code (hpp_problem_stale) before the server starts."""
    require_complete(P)
    work = pathlib.Path(problem_json).resolve().parent
    sol_path = work / "solution.json"
    tmp_path = work / f"solution.json.run{os.getpid()}"
    if tmp_path.exists():
        tmp_path.unlink()
    try:
        cmd = [hpp_python, str(SERVER), str(problem_json), str(tmp_path)] + (["--seed", str(int(seed))] if seed is not None else []) + (["--parts", ",".join(parts)] if parts else [])
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, env=_env())
    except subprocess.TimeoutExpired:                                          # review 2026-12-15, item 23: a timed-out seed is a "no_path" of that seed (the next seed is tried), not an exception out of the seed loop
        if tmp_path.exists():
            tmp_path.unlink()
        return dict(seed=seed, parts={}, refused="no_path", part="", detail=f"hpp: server timeout after {timeout_s} s", timed_out=True, refused_info=dict(timeout_s=timeout_s)), None
    if not tmp_path.exists():
        raise PlanRefused("hpp: no solution file", reason="hpp_error", part="", detail=(r.stderr or r.stdout)[-1500:])
    sol = json.loads(tmp_path.read_text())
    if not sol.get("refused") or not _is_solved_file(sol_path):                # a failed solve never replaces a solved solution.json
        os.replace(tmp_path, sol_path)
    else:
        tmp_path.unlink()
    return sol, r


def _is_solved_file(path):
    """True when `path` is a readable solution.json with parts and no refusal."""
    try:
        d = json.loads(pathlib.Path(path).read_text())
    except (OSError, ValueError):
        return False
    return bool(d.get("parts")) and not d.get("refused")


def junction_gap(mp, qa, qb):
    """the largest difference between two FULL HPP rows that are one junction configuration: both arms and the lift, the base x, y and yaw (wrapped to [-pi, pi]) and the crate xyz (the last 7 columns are the
    crate pose; its quaternion is left out, q and -q are one rotation).  The finger joints are left out (the jaws close at JG by design).  -> (gap, HPP q index, name); the index of the yaw is the cos column."""
    qa, qb = np.asarray(qa, float), np.asarray(qb, float)
    idx = [int(i) for i in list(mp["left"]) + list(mp["right"])] + [int(mp["lift"]), int(mp["x"]), int(mp["y"])]
    d = np.abs(qa[idx] - qb[idx])
    names = [f"q[{i}]" for i in idx[:-2]] + ["base_x", "base_y", "base_yaw", "crate_x", "crate_y", "crate_z"]
    ya = np.arctan2(qa[int(mp["sin"])], qa[int(mp["cos"])])
    yb = np.arctan2(qb[int(mp["sin"])], qb[int(mp["cos"])])
    dyaw = abs(float((ya - yb + np.pi) % (2.0 * np.pi) - np.pi))
    dc = np.abs(qa[-7:-4] - qb[-7:-4])
    allv = np.r_[d, dyaw, dc]
    k = int(allv.argmax())
    where = idx + [int(mp["cos"])] + [len(qa) - 7, len(qa) - 6, len(qa) - 5]
    return float(allv[k]), int(where[k]), names[k]


def part_gap(P, sol, tol=PART_GAP_TOL):
    """the first place where a part of a solved `sol` does not end where the next part starts (arms and lift, base x, y, yaw and crate xyz, in HPP q; see junction_gap: the finger joints, the base heading's 2 pi and the crate
    quaternion are left out) -> None or dict(part (the one that ends short), next, gap, joint (HPP q index), what (its name), tol).  Found 2026-12-15 (acvar a_s1 / c_s1): a bent grasp leg's G2 was a zero-length path that ended
    at the pre-grasp JP, not at JG (0.28 / 2.78 rad from P1's start); the executor welded at JP.  Both ends are junction configs, so a sound solution has a gap of exactly 0.0."""
    mp = P["mapping"]
    names = [n for n in PART_ORDER if n in (sol.get("parts") or {})]
    for a, b in zip(names[:-1], names[1:]):
        gap, joint, what = junction_gap(mp, sol["parts"][a]["waypoints"][-1], sol["parts"][b]["waypoints"][0])
        if not gap <= float(tol):                                         # NaN is a gap
            return dict(part=a, next=b, gap=gap, joint=joint, what=what, tol=float(tol))
    return None


def _gap_refusal(P, sol):
    """sol with a part gap -> the same solution as a refusal "planner_defect" (refused_info["part_gap"] holds the gap; not tried again with another seed, not cached as final: see run()); sol unchanged when it has none
    or is already refused."""
    g = None if sol.get("refused") else part_gap(P, sol)
    if g is None:
        return sol
    return dict(sol, refused=DEFECT, part=g["part"],
                detail=f"{g['part']} ends {g['gap']:.4g} rad / m ({g['what']}) from where {g['next']} starts (tolerance {g['tol']:g}, ASSUMED): the planned path does not reach its junction",
                refused_info=dict(part_gap=g))


def _retry(sol):
    """a refusal the next seed may fix: a NO_PATH reason, or an invalid start / goal config that came from a seed's own sampling."""
    r = sol.get("refused")
    return r in NO_PATH or (r in ENDPOINT and not (sol.get("refused_info") or {}).get("seed_independent"))


def _is_gap_defect(sol):
    return sol.get("refused") == DEFECT and "part_gap" in (sol.get("refused_info") or {})


def _with_config18(info, mapping):
    """the server's refused_info (failure information, planners/hpp/server.py) + `config18` (MuJoCo order: base x, y, yaw, lift, left 7, right 7) of the failing configuration its FULL-q rows
    `config_hpp` (or the straight probe's first invalid config) give.  None stays None.  Data only."""
    if not info:
        return info
    info = dict(info)
    cfg = info.get("config_hpp") or ((info.get("probe") or {}).get("first_invalid") or {}).get("config_hpp")
    if cfg:
        try:
            info["config18"] = _to_mujoco_order(np.asarray([cfg], float), mapping)[0].tolist()
        except Exception:
            pass
    return info


def _outcome(i, seed, sol, wall_s, killed):
    """one process's record from its solution.json (None when it wrote none)."""
    sol = sol or {}
    p2 = sol.get("parts", {}).get("P2", {})
    return dict(worker=i, seed=seed, solved=bool(sol) and not sol.get("refused") and bool(sol.get("parts")) and not killed,
                refused=sol.get("refused"), part=sol.get("part"), solve_s=p2.get("solve_s", sol.get("refused_info", {}).get("solve_s")),
                wall_s=wall_s, killed=killed, detail=str(sol.get("detail", ""))[:200])


def run_workers(problem_json, timeout_s, hpp_python, parts, workers, wait_all=False, junctions=None, seed0=None, check=None):
    """`workers` server processes on one problem, seeds seed0 + i (seed0 default: the problem's seed).  First complete solution wins and the rest are
    killed by PID (wait_all=True: none is killed, all run to their end or the timeout).  junctions: a solution.json with "junction_q" shared by all.
    check (solution -> solution, e.g. a refusal made of one that fails a further check): applied to every solution read, so a solution that fails it is no winner and the others are not killed for it.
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
            sol_ = json.loads(q["sp"].read_text())
        except ValueError:
            return None
        return check(sol_) if (check is not None and isinstance(sol_, dict)) else sol_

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
    when a part's sampled clearance is below its need, ("claw_tilt_violation") when the claw tilt of a timed part leaves the user range or is not the grasp's, ("hpp_error") when the check could not run or a part could not be checked."""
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
    tilt_bad = {n: v["tilt_bad"] for n, v in res["parts"].items() if v.get("tilt_bad")}      # the claw tilt of the timed path: range and constancy JUDGED (review 2026-12-15)
    if tilt_bad:
        n0 = next(iter(tilt_bad))
        raise PlanRefused(f"hpp: timed path claw tilt: {tilt_bad}", reason="claw_tilt_violation", part=n0, detail=json.dumps(tilt_bad)[:1500])
    bad = {n: v["bad"] for n, v in res["parts"].items() if not v["ok"]}
    if bad:
        n0 = next(iter(bad))
        raise PlanRefused(f"hpp: timed path below its clearance need: {bad}", reason="hpp_timed_clearance", part=n0, detail=json.dumps(bad)[:1500])
    return res


def _cached(P, problem_json, parts, cache_dir, workers, tries):
    """-> (key, cache dir, cache file, the cached solution gap-checked or None, its tried seeds, final).  final: run() answers from the cache.  A cached solution that fails the part gap check (made before the
    check) is no answer: it is solved again (planner_defect is never cached as final); a cached refusal that a further seed may fix is final only when `tries` seeds were tried (workers = 1)."""
    key = content_key(problem_json, parts)
    cdir = pathlib.Path(cache_dir) if cache_dir else pathlib.Path(problem_json).parent / "cache"
    cfile = cdir / f"{key}.json"
    sol = json.loads(cfile.read_text()) if cfile.exists() else None
    if sol is not None:
        sol = _gap_refusal(P, sol)
    done = list((sol or {}).get("workers") or [])
    final = sol is not None and not _is_gap_defect(sol) and not (workers <= 1 and _retry(sol) and len(done) < tries)
    return key, cdir, cfile, sol, done, final


def needs_solve(problem_json, cache_dir=None, parts=None, workers=1, tries=SEED_TRIES):
    """True when run() on this problem would start the server (no final cached answer), so the HPP env is needed; False when the cache answers (a solution, or a final refusal)."""
    problem_json = pathlib.Path(problem_json).resolve()
    P = json.loads(problem_json.read_text())
    return not _cached(P, problem_json, parts, cache_dir, workers, tries)[5]


def run(problem_json, timeout_s=None, cache_dir=None, hpp_python=HPP_PYTHON, parts=None, workers=1, tries=SEED_TRIES):
    t0 = time.time()
    problem_json = pathlib.Path(problem_json).resolve()
    P = json.loads(problem_json.read_text())
    if P.get("margins", {}).get("move") is None:
        raise PlanRefused("hpp: the card margin is missing", reason="missing_card", part="P2", detail="problem.json has no move margin")
    key, cdir, cfile, sol, done, cached = _cached(P, problem_json, parts, cache_dir, workers, tries)
    if _is_gap_defect(sol or {}):
        sol, done = None, []
    if not cached:
        require_complete(P)
        timeout = timeout_s if timeout_s is not None else sum(P["budget_s"].values()) + 3 * P["shortcut_s"] + 600.0
        if workers <= 1:
            n_timeout = 0
            for k in range(len(done), max(1, int(tries))):
                seed = int(P["seed"]) + k
                sol, _ = _solution(problem_json, P, timeout, hpp_python, parts, seed)
                sol = _gap_refusal(P, sol)
                n_timeout += bool(sol.get("timed_out"))
                done.append(_outcome(k, seed, sol, sol.get("total_s"), False))
                if not _retry(sol):
                    break
            sol["workers"] = done
            if n_timeout and sol.get("refused"):
                sol["timed_out"] = True                                         # not cached below: a timeout is not a final answer
        else:
            sol, outs, sols = run_workers(problem_json, timeout, hpp_python, parts, workers, check=lambda s_: _gap_refusal(P, s_))      # the first worker whose solution is complete AND gap-free wins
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
        if sol.get("refused") != "error" and not _is_gap_defect(sol) and not sol.get("timed_out"):      # a gap refusal (planner_defect) and a timeout are never cached as final
            cdir.mkdir(parents=True, exist_ok=True)
            cfile.write_text(json.dumps(sol))
    if sol.get("refused"):
        reason = "hpp_no_path" if (sol["refused"] in NO_PATH or sol["refused"] in ENDPOINT) else "hpp_error"
        raise PlanRefused(f"hpp: {sol['refused']} in {sol.get('part')}: {str(sol.get('detail'))[:300]}", reason=reason, part=sol.get("part"),
                          detail=sol.get("detail"), server_reason=sol["refused"], parts_done=sorted(sol.get("parts", {})), workers=sol.get("workers"),
                          refused_info=_with_config18(sol.get("refused_info"), P["mapping"]))
    out = {}
    for name, part in sol["parts"].items():
        hq = np.asarray(part["waypoints"], float)
        out[name] = {**{k: v for k, v in part.items() if k != "waypoints"}, "q": _to_mujoco_order(hq, P["mapping"]), "hpp_q": hq}
    won = next((w["seed"] for w in reversed(sol.get("workers") or []) if w.get("solved")), P["seed"])
    out["_meta"] = dict(key=key, cached=cached, seed=won, total_s=time.time() - t0, server_total_s=sol.get("total_s"),
                        workers=sol.get("workers"), tilt=sol.get("tilt"))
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
        if needs_solve(pj) and not pathlib.Path(HPP_PYTHON).exists():      # a cached solution that fails the part gap check is solved again, so it needs the env too
            raise RuntimeError(f"hpp env unavailable: no interpreter at {HPP_PYTHON} (a fresh solve needs it) and no cached solution for this problem")
        sol = run(pj, timeout_s=args.get("timeout_s"))
        segs, summ = HP.segments(sol, (box.v, box.a, box.w, box.alpha), a_plan=a_plan, cmd=cmd)
        return BimanualPlan(segments=segs, planner=NAME,
                            provenance=dict(base_cmd=cmd, box=BX.as_dict(box), a_plan=a_plan, problem=str(pj), meta=sol.get("_meta"), timing=summ, grasp_guess=guess_src),
                            assumptions=dict(base_cmd=dict(value=cmd, tag="ASSUMED"), a_plan=dict(value=a_plan, tag="ASSUMED" if "a_plan" in args else "USER 2026-12-04")))
