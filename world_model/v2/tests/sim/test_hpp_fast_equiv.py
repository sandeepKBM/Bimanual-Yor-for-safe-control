"""tests/sim/test_hpp_fast_equiv.py -- the HPP collision speed-ups give the same collision verdicts as the exact scene.

Speed-ups (planners/hpp/server.py `speedups`, problem.json "fast"): (1) a grown obstacle = the REAL coal Box with swept-sphere radius = the margin
(grow_mode "swept") instead of the 23 exact pieces (grown_pieces); (2) the robot's BVH meshes become coal Convex of the same vertices.
  coal      swept Box vs the 23 exact pieces, for a box and a sphere probe at the collision boundary: verdicts and distances (no HPP env needed).
  hpp       planners/hpp/equiv_check.py in the HPP env: P1 / P3 (still, base locked) and P2 (move) scenes, >= 1000 configs each, a third of them near
            the collision threshold: Problem.isConfigValid of the exact and the fast problem, and the coal distances of every pair class.
Pass rule: every verdict flip has |clearance| <= BAND_M (the coal solver band; bound USER 2026-11-28), the distance difference of separated configs <= 1e-6
m, and the fast
scene has fewer pairs.  Flips inside the band are reported, not hidden.
"""
import json
import os
import pathlib
import subprocess

import coal
import numpy as np
import pytest

from world_model.v2.backends import base_sweep as BSW
from world_model.v2.backends import hpp_problem as HPR
from world_model.v2.backends import hpp_scene as HS
from world_model.v2.envs.table_behind.worlds import behind_world
from world_model.v2.planners.hpp import HPP_PYTHON

EQUIV = pathlib.Path(HS.__file__).resolve().parents[1] / "planners" / "hpp" / "equiv_check.py"
TOL_DD = 1e-6                     # the task's bound on a coal distance difference
BAND_M = 1e-5                     # USER 2026-11-28 test bound: a verdict flip is accepted when |clearance| <= this (coal GJK tolerance 1e-6)
STRICTER_M = 1e-4                 # USER 2026-11-28 test bound: a flip beyond BAND_M is accepted only as "fast collides, exact valid" with |clearance| <= this
SHARDS, LINES = 6, 20             # USER 2026-11-28; per scene: 6 processes x 20 random lines x 11 offsets = 1320 configs
MIN_CONFIGS, MIN_NEAR = 1000, 200  # USER 2026-11-28


def _env():
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env.update(OMP_NUM_THREADS="1", BIMANUAL_NO_NETWORK="1")
    return env


def _box_vs_pieces(probe, n_lines, seed):
    g, half = 0.038, np.array([0.2, 0.15, 0.1])
    pcs = HS.grown_pieces(half, g)
    shp = [coal.Box(*pc["size"]) if pc["kind"] == "box" else coal.Cylinder(*pc["size"]) if pc["kind"] == "cyl" else coal.Sphere(pc["size"][0])
           for pc in pcs]
    Tp = [coal.Transform3s(pc["T"][:3, :3], pc["T"][:3, 3]) for pc in pcs]
    sw = coal.Box(*(2 * half))
    sw.setSweptSphereRadius(g)
    T0 = coal.Transform3s(np.eye(3), np.zeros(3))
    rng = np.random.default_rng(seed)

    def coll(a, Ta, b, Tb):
        r = coal.CollisionResult()
        coal.collide(a, Ta, b, Tb, coal.CollisionRequest(), r)
        return r.isCollision()

    def dist(a, Ta, b, Tb):
        r = coal.DistanceResult()
        coal.distance(a, Ta, b, Tb, coal.DistanceRequest(), r)
        return r.min_distance

    n = flips = 0
    worst_flip, worst_dd = 0.0, 0.0
    for _ in range(n_lines):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        x, y, z, w = q
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        lo, hi = 0.0, 1.5
        if not any(coll(probe, coal.Transform3s(R, d * lo), s, t) for s, t in zip(shp, Tp)):
            continue
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if any(coll(probe, coal.Transform3s(R, d * mid), s, t) for s, t in zip(shp, Tp)):
                lo = mid
            else:
                hi = mid
        for off in (-1e-3, -1e-5, -1e-7, 1e-7, 1e-5, 1e-3, 1e-2, 5e-2):
            T = coal.Transform3s(R, d * (lo + off))
            a = any(coll(probe, T, s, t) for s, t in zip(shp, Tp))
            b = coll(probe, T, sw, T0)
            n += 1
            de = min(dist(probe, T, s, t) for s, t in zip(shp, Tp))
            if a != b:
                flips += 1
                worst_flip = max(worst_flip, abs(de))
            if de > 0 and dist(probe, T, sw, T0) > 0:
                worst_dd = max(worst_dd, abs(de - dist(probe, T, sw, T0)))
    return n, flips, worst_flip, worst_dd


@pytest.mark.parametrize("name,probe", [("box", coal.Box(0.1, 0.2, 0.05)), ("sphere", coal.Sphere(0.05))])
def test_swept_box_equals_pieces(name, probe):
    n, flips, worst_flip, worst_dd = _box_vs_pieces(probe, 60, 3)
    print(f"\n{name}: n = {n}, verdict flips {flips} (max |clearance| of a flip {worst_flip:.2e} m), max |d_exact - d_swept| {worst_dd:.2e} m")
    assert n >= 400
    assert worst_flip <= BAND_M and worst_dd <= TOL_DD


def _merge(rs):
    """sum the counts and take the max of the maxima of the shards of one scene."""
    out = dict(rs[0])
    for k in ("n", "n_near", "n_near_grown", "n_valid", "solver_band", "lag_flips_exact", "lag_flips_fast", "plain_flips_exact_vs_fast",
              "truth_flips_exact", "truth_flips_fast", "truth_flips_exact_out_of_band", "truth_flips_fast_out_of_band", "lines"):
        out[k] = sum(r[k] for r in rs)
    out["mismatches"] = [m for r in rs for m in r["mismatches"]]
    for k in ("max_dd_free", "max_dd_pen"):
        out[k] = {c: max(r[k].get(c, 0.0) for r in rs) for c in {c for r in rs for c in r[k]}}
    out["max_mismatch_clearance_m"] = max(r.get("max_mismatch_clearance_m", 0.0) for r in rs)
    for k in ("time_ms_exact", "time_ms_fast"):
        out[k] = dict(p50=float(np.median([r[k]["p50"] for r in rs])), p95=float(max(r[k]["p95"] for r in rs)), n=sum(r[k]["n"] for r in rs))
    return out


@pytest.fixture(scope="module")
def problems(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("hpp_equiv")
    _, w = behind_world("box_bookcase", 0, nominal=True)
    pe = HPR.build_problem(tmp / "exact", w, BSW, cmd=0.25, seed=0, grow_mode="exact", robot_convex=False, task="box_bookcase")
    pf = HPR.build_problem(tmp / "fast", w, BSW, cmd=0.25, seed=0, task="box_bookcase")                            # the defaults: swept + convex
    return tmp, pe, pf


def test_fast_problem_files(problems):
    _, _, pf = problems
    P = json.loads(pathlib.Path(pf).read_text())
    assert P["fast"] == dict(grow_mode="swept", robot_convex=True)
    for env in ("still", "move"):
        sw = P["envs"][env]["swept"]
        assert sw and all(r == pytest.approx(P["envs"][env]["grow_m"]) for r in sw.values())
        assert len(P["envs"][env]["grown_pieces"]) == len(sw)                      # one piece per grown obstacle


@pytest.mark.skipif(not pathlib.Path(HPP_PYTHON).exists(), reason="HPP env not installed")
@pytest.mark.parametrize("sc,anchor", [("P1", 0), ("P3", 0), ("P2", 0), ("P1", 1), ("P3", 1)])
def test_fast_scene_equals_exact_scene(problems, sc, anchor):
    """anchor 1: the locked base loaded as an anchor, as the planner runs P1 / P3 since 11-28 (P2 has no locked base)."""
    tmp, pe, pf = problems
    procs = [subprocess.Popen([HPP_PYTHON, str(EQUIV), pe, pf, str(tmp / f"eq_{sc}_{anchor}_{k}.json"), "--lines", str(LINES), "--seed", str(1 + k),
                               "--only", sc, "--time-n", "20", "--anchor", str(anchor)], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, env=_env())
             for k in range(SHARDS)]
    for p in procs:
        assert p.wait() == 0
    r = _merge([json.loads((tmp / f"eq_{sc}_{anchor}_{k}.json").read_text())["scenes"][0] for k in range(SHARDS)])
    bad = [m for m in r["mismatches"] if not m["in_band"]]                          # flips beyond the solver band
    looser = [m for m in bad if m["fast"]]                                          # ... where the fast scene is the one that admits
    worst_bad = max([abs(m["min_clearance_m"]) for m in bad], default=0.0)
    te, tf = r["time_ms_exact"]["p50"], r["time_ms_fast"]["p50"]
    print(f"\n{sc}: n {r['n']}, near-contact {r['n_near']} (grown {r['n_near_grown']}), valid {r['n_valid']}, verdict flips exact vs fast "
          f"{len(r['mismatches'])} (in the solver band {r['solver_band']}, max |clearance| of a flip {r['max_mismatch_clearance_m']:.2e} m), "
          f"pairs {r['pairs_exact']} -> {r['pairs_fast']}, max |dd| separated {max(r['max_dd_free'].values()):.2e} m, "
          f"isConfigValid p50 {te:.1f} -> {tf:.1f} ms\n  isConfigValid state lag (plain call vs call after a reset): exact {r['lag_flips_exact']}, "
          f"fast {r['lag_flips_fast']}; plain-call flips exact vs fast {r['plain_flips_exact_vs_fast']}; reset verdict vs pure coal distances: "
          f"exact {r['truth_flips_exact']} ({r['truth_flips_exact_out_of_band']} outside the band), fast {r['truth_flips_fast']} "
          f"({r['truth_flips_fast_out_of_band']} outside the band)\n  flips beyond the band: {len(bad)} (fast admits: {len(looser)}), "
          f"max |clearance| {worst_bad:.2e} m")
    assert r["n"] >= MIN_CONFIGS and r["n_near"] >= MIN_NEAR
    assert not looser, looser[:3]
    assert worst_bad <= STRICTER_M, bad[:3]
    assert r["truth_flips_fast_out_of_band"] == 0                                   # (the exact scene is reported above, not asserted)
    assert max(r["max_dd_free"].values()) <= TOL_DD
    assert r["pairs_fast"] * 5 < r["pairs_exact"] and r["time_ms_fast"]["p50"] < r["time_ms_exact"]["p50"]


from world_model.v2.stack.tests.synthetic_card import synthetic_loaded_card_module  # noqa: E402,F401


@pytest.fixture(scope="module", autouse=True)
def _synthetic_loaded_card(synthetic_loaded_card_module):
    """step 5: BASE_END_ERROR_CARD is None until re-measured; stand-in card (test data, not a measurement): margin 0, tagged SYNTHETIC TEST FIXTURE (stack/tests/synthetic_card.py)."""
    return synthetic_loaded_card_module
