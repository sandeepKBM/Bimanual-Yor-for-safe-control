"""tests/sim/test_hpp_problem.py -- H3 of the HPP plan: exact obstacle growth, the problem.json, the HPP server through the adapter.

  growth    the exact Minkowski sum (3 slabs + 12 edge cylinders + 8 corner spheres, hpp_scene.grown_pieces): coal distance of a probe to the union ==
            the distance to the real box - g, for probes closest to a face, an edge and a corner (<= 1e-6 m); the exported env.urdf holds those
  pieces. problem   problem.json round trip: margins from their one source (base_route.sweep_threshold, base_sweep.CLEARANCE_MIN), the mapping table,
  the
            content key (same world exported twice = same key; another seed = another key).
  server    P1 of the nominal world through planners/hpp_planner.run with a SHORT budget: either a solution (sampled real clearance >= the part
            margin, closed-chain residual <= 1e-3 m, MuJoCo-order q, the cache returns the same path; the planner RNG is not seedable) or a clean
            PlanRefused (never a crash).
"""
import json
import pathlib
import xml.etree.ElementTree as ET

import coal
import numpy as np
import pytest

from world_model.v2.planners.hpp import HPP_PYTHON
from world_model.v2.backends import base_route as BR
from world_model.v2.backends import base_sweep as BSW
from world_model.v2.backends import hpp_export as HE
from world_model.v2.backends import hpp_problem as HPR
from world_model.v2.backends import hpp_scene as HS
from world_model.v2.core.types import PlanRefused
from world_model.v2.envs.table_behind.worlds import behind_world

TOL_GROWTH = 1e-6                 # ASSUMED (USER 2026-11-29)
TOL_RESID_M = 1e-3                # ASSUMED (USER 2026-11-29)
SHORT_BUDGET_S = 20.0             # ASSUMED (USER 2026-11-29): P1 of the nominal world solves in ~3 s; a refusal is also accepted


def _shape(pc):
    if pc["kind"] == "box":
        return coal.Box(*pc["size"])
    if pc["kind"] == "cyl":
        return coal.Cylinder(pc["size"][0], pc["size"][1])
    return coal.Sphere(pc["size"][0])


def _dist(shape1, T1, shape2, T2):
    req, res = coal.DistanceRequest(), coal.DistanceResult()
    coal.distance(shape1, coal.Transform3s(T1[:3, :3], T1[:3, 3]), shape2, coal.Transform3s(T2[:3, :3], T2[:3, 3]), req, res)
    return float(res.min_distance)


def test_exact_growth():
    half, g = np.array([0.30, 0.20, 0.10]), 0.0381
    pcs = HS.grown_pieces(half, g)
    assert [p["kind"] for p in pcs].count("box") == 3 and [p["kind"] for p in pcs].count("cyl") == 12 and [p["kind"] for p in pcs].count("sph") == 8
    probe_r = 1e-3
    probe = coal.Sphere(probe_r)
    real = coal.Box(*(2 * half))
    rng = np.random.default_rng(0)
    worst, n = 0.0, {"face": 0, "edge": 0, "corner": 0}
    for kind in ("face", "edge", "corner"):
        for _ in range(60):
            p = np.clip(rng.uniform(-1, 1, 3) * half * 1.0, -half, half)             # a point of the real box ...
            fixed = {"face": 1, "edge": 2, "corner": 3}[kind]
            ax = rng.permutation(3)[:fixed]
            p[ax] = np.sign(rng.uniform(-1, 1, fixed)) * half[ax]                     # ... on `fixed` faces: a face point, an edge point or a corner
            out = np.sign(p) * (np.abs(p) >= half - 1e-12)                            # outward direction (sum of the face normals)
            u = out / np.linalg.norm(out) * rng.uniform(g + 0.002, g + 0.2)
            x = p + u
            Tx = np.eye(4)
            Tx[:3, 3] = x
            d_real = _dist(probe, Tx, real, np.eye(4))
            d_union = min(_dist(probe, Tx, _shape(pc), pc["T"]) for pc in pcs)
            worst = max(worst, abs(d_union - (d_real - g)))
            n[kind] += 1
    print(f"\nexact growth: {n}, max |dist(union) - (dist(real) - g)| = {worst:.3e} m")
    assert worst <= TOL_GROWTH
    # a rotated, offset box: the union is rigidly attached to it
    T = HE._T([0.4, -0.2, 0.7], HE._rpy_to_R(0.0, 0.0, 0.7))
    Tx = np.eye(4)
    Tx[:3, 3] = T[:3, 3] + T[:3, :3] @ (half + 0.5 * g * np.ones(3) + 0.05)
    d_real = _dist(probe, Tx, real, T)
    assert abs(min(_dist(probe, Tx, _shape(pc), T @ pc["T"]) for pc in pcs) - (d_real - g)) <= TOL_GROWTH


@pytest.fixture(scope="module")
def nom(tmp_path_factory):
    _, w = behind_world("box_bookcase", 0, nominal=True)
    out = tmp_path_factory.mktemp("hpp_problem")
    pj = HPR.build_problem(out / "a", w, BSW, cmd=0.25, seed=0, budget=dict(P1=SHORT_BUDGET_S), task="box_bookcase")
    return dict(w=w, out=out, pj=pj, P=json.loads(pathlib.Path(pj).read_text()))


def test_exact_env_urdf(nom, tmp_path):
    pj = HPR.build_problem(tmp_path / "exact", nom["w"], BSW, cmd=0.25, seed=0, budget=dict(P1=SHORT_BUDGET_S), grow_mode="exact", robot_convex=False, task="box_bookcase")
    P = json.loads(pathlib.Path(pj).read_text())
    root = ET.parse(P["files"]["env_move_urdf"]).getroot()
    links = {e.get("name") for e in root.iter("link")}
    for g, ln in (("counter", None),):
        assert "counter" in links and "counter__real" in links and "counter__cnnn" in links and "counter__exnn" in links
    boxes = [n for n in P["envs"]["move"]["grown_pieces"]]
    assert len(boxes) == 23 * (len(boxes) // 23) and len(boxes) > 0                  # 3 + 12 + 8 per grown box
    assert P["envs"]["move"]["grow_m"] == pytest.approx(P["margins"]["move"]) and P["envs"]["still"]["grow_m"] == pytest.approx(P["margins"]["still"])


def test_problem_json(nom, tmp_path):
    P = nom["P"]
    thr, clr = BR.sweep_threshold(BSW, BR.carry_tracking_margin(0.25, "box_bookcase", None)[0])
    assert P["margins"]["move"] == pytest.approx(thr) and P["margins"]["still"] == pytest.approx(clr) == pytest.approx(BSW.CLEARANCE_MIN)
    assert "MEASURED" in P["margins"]["tags"]["m_move"] and "ASSUMED" in P["margins"]["tags"]["m_still"]
    mp = P["mapping"]
    assert len(mp["left"]) == 7 and len(mp["right"]) == 7 and mp["lift"] != mp["lift_2"] and mp["nq"] == len(P["q_robot"])
    assert all(pathlib.Path(v).exists() for v in P["files"].values())
    assert P["pairs"]["claw_geoms"] and len(P["pairs"]["crate_geoms"]) == 8
    from world_model.v2.planners import hpp_planner as HPL
    k0 = HPL.content_key(nom["pj"])
    pj2 = HPR.build_problem(tmp_path / "b", nom["w"], BSW, cmd=0.25, seed=0, budget=dict(P1=SHORT_BUDGET_S), task="box_bookcase")        # same world, another folder: same key
    assert HPL.content_key(pj2) == k0
    pj3 = HPR.build_problem(tmp_path / "c", nom["w"], BSW, cmd=0.25, seed=1, budget=dict(P1=SHORT_BUDGET_S), task="box_bookcase")        # another seed: another key
    assert HPL.content_key(pj3) != k0


@pytest.mark.skipif(not pathlib.Path(HPP_PYTHON).exists(), reason="HPP env not installed")
def test_server_p1(nom, tmp_path):
    from world_model.v2.planners import hpp_planner as HPL
    P = nom["P"]
    try:
        r = HPL.run(nom["pj"], timeout_s=400, cache_dir=tmp_path / "cache1", parts=["P1"])
    except PlanRefused as e:                                            # a clean refusal is an accepted outcome
        assert e.info["reason"] in ("hpp_no_path", "hpp_error", "missing_card"), e.info
        print(f"\nclean refusal: {e.info['reason']} {str(e)[:300]}")
        return
    p = r["P1"]
    s = p["stats"]
    print(f"\nP1: {p['wall_s']:.1f} s, {p['nodes']} nodes, {len(p['q'])} waypoints, "
          f"min real clearance {s['min_grown_pair_real_clearance_m'] * 1e3:.2f} mm "
          f"(margin {p['margin_m'] * 1e3:.1f} mm), chain residual {s['closed_chain_residual_max_m']:.2e} m")
    assert p["validated"] and p["q"].shape[1] == 18 and p["q"].shape[0] == p["n_waypoints"]
    assert s["min_grown_pair_real_clearance_m"] >= p["margin_m"] - 1e-9
    assert s["min_real_support_pair_m"] >= 0.0 and s["closed_chain_residual_max_m"] <= TOL_RESID_M
    q0 = np.asarray(P["q_robot"])
    assert np.allclose(r["P1"]["hpp_q"][0][:len(q0)], q0, atol=1e-6)    # starts at the exported start config
    # base and lift locked
    assert np.allclose(r["P1"]["q"][:, 3], r["P1"]["q"][0, 3]) and np.allclose(r["P1"]["q"][:, :3], r["P1"]["q"][0, :3], atol=1e-9)
    # the planner's own RNG is NOT controlled by the seed (measured: P1 length_raw 0.2256 vs 0.1897 for two runs with seed 0; see server.py): the
    # junction draws differ too (J1 crate z 0.8949 vs 0.9048).  A rerun without the cache is a new valid path.
    r2 = HPL.run(nom["pj"], timeout_s=400, cache_dir=tmp_path / "cache2", parts=["P1"])
    assert not r2["_meta"]["cached"] and r2["P1"]["validated"]
    r3 = HPL.run(nom["pj"], timeout_s=400, cache_dir=tmp_path / "cache1", parts=["P1"])
    assert r3["_meta"]["cached"] and np.array_equal(r3["P1"]["q"], p["q"])


@pytest.mark.skipif(not pathlib.Path(HPP_PYTHON).exists(), reason="HPP env not installed")
def test_parallel_workers(nom, tmp_path):
    """workers = 2: two server processes (seeds 0 and 1) on the same problem; exactly one
    winner, whose path the cache stores; every process has an outcome record."""
    from world_model.v2.planners import hpp_planner as HPL
    r = HPL.run(nom["pj"], timeout_s=400, cache_dir=tmp_path / "cache", parts=["P1"], workers=2)
    ws = r["_meta"]["workers"]
    print(f"\nworkers: {ws}")
    assert [w["seed"] for w in ws] == [0, 1] and sum(w["solved"] for w in ws) == 1 and r["P1"]["validated"]
    r2 = HPL.run(nom["pj"], timeout_s=400, cache_dir=tmp_path / "cache", parts=["P1"], workers=2)
    assert r2["_meta"]["cached"] and np.array_equal(r2["P1"]["q"], r["P1"]["q"]) and r2["_meta"]["workers"] == ws


def test_set_problem_uses_point_crate(nom, tmp_path):
    """SET worlds: the crate (pose, boxes, handles) comes from the planning POINT world, the obstacles from the grown scene (H2 finding 6)."""
    from world_model.v2.backends import geom_world as GW
    from world_model.v2.tests.sim.test_hpp_scene import _truth_set
    w = nom["w"]
    gw = GW.GeomWorld(_truth_set(BSW._episode(w).m, w), "box_bookcase", base_world=w)
    pj = HPR.build_problem(tmp_path, gw, GW, cmd=0.25, seed=0, task="box_bookcase")
    Ps = json.loads(pathlib.Path(pj).read_text())
    grown_T = HS.obj_pose(GW.compose(gw))
    print(f"\nSET problem: crate start z {Ps['crate_pose'][2]:.4f} (truth {nom['P']['crate_pose'][2]:.4f}; "
          f"the grown scene's crate z {grown_T[2, 3]:.4f})")
    assert Ps["backend"] == "geom_world"
    # the point crate = the truth crate (the fixture's readings are the truth)
    assert np.allclose(Ps["crate_pose"], nom["P"]["crate_pose"], atol=1e-6)
    assert abs(Ps["crate_pose"][2] - grown_T[2, 3]) > 1e-3                           # and not the grown crate
    assert np.allclose(Ps["q_robot"], nom["P"]["q_robot"], atol=1e-6)


from world_model.v2.stack.tests.synthetic_card import synthetic_loaded_card_module  # noqa: E402,F401


@pytest.fixture(scope="module", autouse=True)
def _synthetic_loaded_card(synthetic_loaded_card_module):
    """step 5: BASE_END_ERROR_CARD is None until re-measured; stand-in card (test data, not a measurement): margin 0, tagged SYNTHETIC TEST FIXTURE (stack/tests/synthetic_card.py)."""
    return synthetic_loaded_card_module
