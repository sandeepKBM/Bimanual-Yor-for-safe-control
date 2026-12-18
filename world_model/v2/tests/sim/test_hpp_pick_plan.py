"""H2: the whole-body HPP pick plan (planners/house/pick/nero_plan.plan_proposal -> backends/hpp_pick_problem + planners/hpp_pick -> planners/hpp/pick_server.py in the HPP env).
Needs the HPP env (westeros: /data/local/ss5772/envs/hpp); skipped elsewhere.  Minutes on a loaded host (BiRRT budget 60 s); answers are cached by content (hpp_pick.default_work_dir()/cache)."""
import dataclasses
import time

import mujoco
import numpy as np
import pytest

from world_model.v2.planners import hpp_pick as HP
from world_model.v2.planners.hpp import HPP_PYTHON

pytestmark = pytest.mark.skipif(not HP.pathlib.Path(HPP_PYTHON).exists(), reason="HPP env not installed on this host")


def _setup(scene, standoff, gt, tracked=True):
    from world_model.v2.core.config import override
    with override(arms="nero"):
        from world_model.v2.backends.house.pick import props as PP
        from world_model.v2.backends.house.teleop import sim as S
        from world_model.v2.executor.house.pick import session as SE
        from world_model.v2.planners.house.pick import nero_plan as NP
        from world_model.v2.planners.house.pick import propose as PR
        from world_model.v2.runs.house.pick import smoke as SM
        sim = S.TeleopSim(scene, with_people=False, task="pick", pick_props="default", pick_table="off", seed=0)
        sim.teleport_standoff(standoff)
        for _ in range(25):
            sim.tick(S.Cmd())
        ps = SE.PickSession(planner="rule", backend="mock", mock_labels=SM.LABELS)
        ps.propose(sim)
        time.sleep(1.0)
        ps.refresh_decisions()
        props = ps.proposals_raw()               # carries `_gt`: the planner drops the model's own copy of the object from the obstacles
        tp = PP.truth(sim, gt)
        c = PR.to_robot_frame(tp["pos"][None], sim.pose())[0]
        prop = min(props, key=lambda p: np.linalg.norm(np.array(p["centroid"][:2]) - c[:2]))
        if tracked:                                                              # a live track: the catalogue model box at the scan pose (session._plan_job); untracked = the sized box (scan + unseen depth + pad)
            from world_model.v2.perception.house import pick_catalogue as CAT
            prop = dict(CAT.extend(prop), _tracked=True)
        d = mujoco.MjData(sim.m)
        mujoco.mj_copyData(d, sim.m, sim.d)
        ps.close()
        return sim, d, prop, NP


@pytest.fixture(autouse=True)
def _fixture_card(monkeypatch, tmp_path):
    """TEST FIXTURE, not a measurement: a small cross-track card so these plan-STRUCTURE tests do not depend on the measured one (which, 12-10, refuses the tracked h5 bottle at the approach leg: docs in the smoke table).  The measured card is exercised by the smoke rows."""
    import json
    from world_model.v2.backends import hpp_pick_problem as HPR
    from world_model.v2.core import results as R
    p = tmp_path / "CARD.json"
    p.write_text(json.dumps(dict(channels={f"cart_{k}_m": dict(max=v) for k, v in dict(transit=0.004, approach=0.001, lift=0.004).items()})))
    monkeypatch.setattr(R, "HPP_CROSS_TRACK_CARD", str(p))
    monkeypatch.setattr(HPR, "USE_CROSS_CARD", True)


@pytest.fixture(scope="module")
def h5():
    return _setup("h5", "worktop", "pp_bottle")


@pytest.fixture(scope="module")
def h5_untracked():
    return _setup("h5", "worktop", "pp_bottle", tracked=False)


def test_untracked_pick_is_refused_unseen_extent(h5_untracked):
    """review 2026-12-10 item 2: untracked, the open fingers keep the margin from the SIZED box (scan + unseen depth + pad) until CLOSE: a pick whose approach needs the fingers inside it is refused by name."""
    sim, d, prop, NP = h5_untracked
    r = NP.plan_proposal(sim.m, d, sim.pose().copy(), prop, prop.get("mass_est") or 0.5)
    assert isinstance(r, NP.PickRefusal) and r.code == "unseen_extent", getattr(r, "code", r)


def test_whole_body_plan_h5_worktop_bottle(h5):
    sim, d, prop, NP = h5
    base = sim.pose().copy()
    t0 = time.time()
    wp = NP.plan_proposal(sim.m, d, base, prop, prop.get("mass_est") or 0.5)
    assert isinstance(wp, NP.NeroWaypoints), getattr(wp, "why", wp)
    arm = wp.arms[0]
    wb = wp.wb
    n = len(wp.transit[arm])
    assert wb is not None and wb.base.shape == (n, 3) and wb.lift.shape == (n,) and n > 5     # lock-step with the arm samples
    assert np.allclose(wb.base[0, :2], base[:2], atol=1e-6) and abs(np.arctan2(np.sin(wb.base[0, 2] - base[2]), np.cos(wb.base[0, 2] - base[2]))) < 1e-6
    assert abs(wb.lift[0] - sim.lift_actual()) < 5e-3
    q_now = np.array([sim.d.qpos[sim.m.joint(f"{arm}_arm_joint{i}").qposadr[0]] for i in range(1, 8)])
    assert np.abs(np.asarray(wp.transit[arm][0]) - q_now).max() < 1e-6
    assert np.abs(np.asarray(wp.transit[arm][-1]) - np.asarray(wp.approach[arm][0])).max() < 1e-6    # transit ends at the (backed-off) start of the approach leg
    assert np.abs(np.asarray(wp.approach[arm][-1]) - wp.q_grasp[arm]).max() < 1e-9
    gs = wb.info["grasp_step"]
    assert gs["min_clearance_m"] >= gs["clearance_min_m"]
    assert wb.info["transit_spot_check"]["min_clearance_m"] >= gs["clearance_min_m"]
    assert wb.info["plan_s"] > 0 and "base_moved_m" in wb.info
    bx = wb.info["boxes"]                                                                  # both boxes and the back-off distance are recorded per plan (2026-12-10)
    assert bx["tracked"] is True and 0.0 <= bx["backoff_m"] <= bx["backoff_max_m"]
    tt, sc = bx["transit"], bx["scanned"]
    assert 0.0 <= tt["scale"] <= 1.0 and all(h >= s_ - 1e-9 for h, s_ in zip(tt["half"], sc["half"]))     # the transit box contains the scanned box
    assert bx["escape_box"]["scale"] in (0.0, 0.25, 0.5, 0.75, 1.0) and bx["escape_box"]["start_clearance_m"] is not None
    tg = wb.info["transit_guarantee"]
    assert tg["type"] == "sampled" and tg["validation_step"] and tg["motion_per_step_m_bound"] > 0
    assert np.asarray(wp.approach[arm]).shape[0] >= 3
    print("boxes", {k: bx[k] for k in ("backoff_m", "backoff_max_m")}, "transit scale", tt["scale"], "half", np.round(tt["half"], 3).tolist(), "scanned half", np.round(sc["half"], 3).tolist())
    print(f"plan {time.time() - t0:.1f} s, base moved {wb.info['base_moved_m']:.3f} m, lift {wb.info['lift_change_m']:.3f} m, cached {wb.info['cached']}")


def test_two_arm_squeeze_is_refused_by_name(h5, monkeypatch):
    sim, d, prop, NP = h5
    real = NP.plan_pick

    def two(*a, **k):
        p = real(*a, **k)
        return dataclasses.replace(p, arms=("left", "right"))
    monkeypatch.setattr(NP, "plan_pick", two)
    r = NP.plan_proposal(sim.m, d, sim.pose().copy(), prop, 0.5)
    assert isinstance(r, NP.PickRefusal) and r.code == "hpp_two_arm_not_covered"


@pytest.mark.parametrize("code", HP.REFUSALS)
def test_hpp_refusals_reach_the_pick_refusal(h5, monkeypatch, code):
    sim, d, prop, NP = h5

    def boom(*a, **k):
        raise HP.HppPickRefused(code, "canned")
    monkeypatch.setattr(HP, "run", boom)
    r = NP.plan_proposal(sim.m, d, sim.pose().copy(), prop, 0.5)
    assert isinstance(r, NP.PickRefusal) and r.code == code


def test_problem_content_follows_the_planner_rules(h5):
    """the exported problem: margin = PickCfg.clearance_min_m (read, not copied), the idle arm is not in the active joint list, goal poses = FK of the plan's joint vectors, no closed chain."""
    import json
    sim, d, prop, NP = h5
    wp = NP.plan_proposal(sim.m, d, sim.pose().copy(), prop, prop.get("mass_est") or 0.5)
    assert isinstance(wp, NP.NeroWaypoints)
    P = json.load(open(wp.wb.info["problem"]))
    cfg = NP.PickCfg()
    arm = wp.arms[0]
    idle = "left" if arm == "right" else "right"
    assert P["margin_m"] == cfg.clearance_min_m and P["active"] == arm
    assert len(P["q_start"]) == 19 and "lift" in P["joints"]                    # the idle arm is in q (at its snapshot values); the server locks it (equal bounds) -- see test below
    assert not any("constraint" in k or "closed_chain" in k for k in P)
    assert set(P["goal"]) >= {"pregrasp", "grasp", "lift", "seed_q"}
    assert max(P["goal"]["plan_pose_err_m"].values()) < 1e-6                                   # the goals are the planner's own claw poses
    for k in ("pregrasp", "grasp", "lift"):
        assert np.array(P["goal"][k]).shape == (4, 4)
    assert P["env_counts"]["exported"] > 0
    sol = HP.run(wp.wb.info["problem"])                                          # the cached answer of the plan above
    idx = [P["q_map"][f"{idle}_arm_joint{i}"] for i in range(1, 8)]
    for part in ("transit", "approach", "lift"):
        W = np.array(sol["parts"][part]["waypoints"])
        assert np.abs(W[:, idx] - np.array(P["q_start"])[idx]).max() < 1e-9, part  # the idle arm stays locked at its snapshot pose
    A, L = np.array(sol["parts"]["approach"]["waypoints"]), np.array(sol["parts"]["lift"]["waypoints"])
    T = np.array(sol["parts"]["transit"]["waypoints"])
    free = [P["q_map"]["lift"]] + [P["q_map"][f"{arm}_arm_joint{i}"] for i in range(1, 8)]
    for W in (A, L):                                                             # approach and lift legs: base locked (x, y, cos, sin) and lift locked
        assert np.abs(W[:, [0, 1, 2, 3, P["q_map"]["lift"]]] - W[0, [0, 1, 2, 3, P["q_map"]["lift"]]]).max() < 1e-9
    assert np.abs(T[-1] - A[0]).max() < 1e-6                                     # the transit ends at the first approach sample


def test_missing_card_is_refused_by_name(h5, monkeypatch):
    """review 2026-12-10: no cross-track card -> missing_card (not hpp_error, not a plan at the bare CLEARANCE_MIN)."""
    from world_model.v2.backends import hpp_pick_problem as HPR
    from world_model.v2.core import results as R
    sim, d, prop, NP = h5
    monkeypatch.setattr(HPR, "USE_CROSS_CARD", True)
    monkeypatch.setattr(R, "HPP_CROSS_TRACK_CARD", "/nonexistent/CARD.json")
    r = NP.plan_proposal(sim.m, d, sim.pose().copy(), prop, prop.get("mass_est") or 0.5)
    assert isinstance(r, NP.PickRefusal) and r.code == "missing_card", getattr(r, "code", r)


def test_anchored_scene_matches_the_full_scene_and_margins_sit_on_env_and_target_only(h5, tmp_path):
    """PRE-REGISTERED 2026-12-10 (anchor_check.py): N = 300 configs (base at the start pose, lift at its start value, the active arm uniform in its limits, the idle arm as it is): the anchored arm-only scene and the
    full planar scene give the same verdict (0 flips outside the 1e-5 m solver band) and the anchored scene has fewer pairs.  The swept-sphere radii: robot shapes margin0/2, env shapes margin0/2 + extra, the anchored target
    margin0/2 + extra, the CARRIED object (lift leg) margin0/2, where extra = the leg's cross-track margin from the card."""
    import json
    import subprocess
    from world_model.v2.planners.hpp import HPP_PYTHON
    sim, d, prop, NP = h5
    wp = NP.plan_proposal(sim.m, d, sim.pose().copy(), prop, prop.get("mass_est") or 0.5)
    assert isinstance(wp, NP.NeroWaypoints), getattr(wp, "why", wp)
    pj = wp.wb.info["problem"]
    out = tmp_path / "anchor.json"
    script = HP.pathlib.Path(__file__).resolve().parents[2] / "planners" / "hpp" / "anchor_check.py"
    r = subprocess.run([str(HPP_PYTHON), str(script), pj, str(out)], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-500:]
    res = json.load(open(out))
    assert res["n"] == 300 and not res["flips_outside_band"], res["flips_outside_band"][:3]
    assert res["n_pairs"]["anchored"] < res["n_pairs"]["full"] and res["static"]["ok_at_start"]
    P = json.load(open(pj))
    for kind, rr in res["radii"].items():
        m0 = P["margin_m"]
        extra = rr["margin_m"] - m0
        assert rr["robot"] == [round(0.5 * m0, 6)], (kind, rr)
        assert rr["env"] == [round(0.5 * m0 + extra, 6)], (kind, rr)
        if kind == "lift":
            assert rr["obj"] == [round(0.5 * m0, 6)], (kind, rr)
        else:
            assert rr["obj"] == [round(0.5 * m0 + extra, 6)], (kind, rr)
