"""tests/sim/test_rule1_hpp.py -- the recovery truth service (backends/rule1_hpp through runs/recovery_truth.build) on the STORED HPP solution of the nominal box_stand world
(core/results.HPP_SOLUTION_STAND, seed 0; no HPP server, no HPP env), base command 0.25.  The timed recheck record is the stored sim_s0.recheck.json next to it (the 12-14 smoke run at
a_plan 1.0, cmd 0.25; MEASURED there, not bound to the solution by hash).  Minutes (one Ctx per a_plan; the per-key utilisation is cached).

  gate      u at the static keys (waypoint rows) equals hpp_static.admit's u_nom and its per-segment torque rows (unrounded, captured from checks.admit.admit) to 1e-9
  light     contents [0.5, 0.6] kg at a_plan = a_admit / sqrt 2 (the hpp_carry timing): every candidate is evaluated at every branch point; the stop-only skills (hold, let_go)
            are refused at their landing (USER 11-17) with the motion part reported apart; the collision row reads the stored recheck (never missing)
  no recheck  the same rows without a recheck record: no candidate is possible (collision MISSING), none is "pass"
  prior     the full prior [0.5, 5.0] kg: holding the crate still exceeds the rated limits (still u > 1), the plan is refused, a recovery that keeps the crate is refuted
"""
import pathlib

import numpy as np
import pytest

from world_model.v2.backends import rule1_hpp as R
from world_model.v2.backends import static_admission as SA
from world_model.v2.backends.carry import probe as PR
from world_model.v2.checks import admit as AD
from world_model.v2.core import results as RS
from world_model.v2.envs.table_behind.worlds import behind_world
from world_model.v2.runs import recovery_truth as RT

SOL_DIR = pathlib.Path(RS.HPP_SOLUTION_STAND)
RECHECK = SOL_DIR.parent / "sim_s0.recheck.json"
TASK, CMD, A_PLAN = "box_stand", 0.25, 1.0
LIGHT = (0.5, 0.6)                                    # contents kg (test_hpp_recovery_sim runs 0.5 kg)
pytestmark = pytest.mark.skipif(not (SOL_DIR.exists() and RECHECK.exists()), reason=f"stored HPP solution {SOL_DIR} or its recheck {RECHECK} missing")


def _total(c):
    em = PR.empty_mass("box_stand")
    return (em + c[0], em + c[1])


def _ctx(world, a_plan, recheck=f"stored:{RECHECK}"):
    static, data, recover, hplan, ass = RT.build(TASK, world, SOL_DIR, CMD, a_plan=a_plan, recheck=recheck)
    return R.Ctx(TASK, world, static, data, recover), hplan, ass


@pytest.fixture(scope="module")
def world():
    return behind_world(TASK, 0, nominal=True)[1]


@pytest.fixture(scope="module")
def ctx1(world):
    return _ctx(world, A_PLAN)


@pytest.fixture(scope="module")
def light(world, ctx1):
    ctx, _, _ = ctx1
    a_admit = ctx.plan_admission(R.RC.theta_box(*_total(LIGHT)))["a_admit"]
    assert a_admit is not None
    c2, hplan, ass = _ctx(world, min(A_PLAN, float(a_admit) / np.sqrt(2.0)))
    cands, nc = RT.candidates(hplan.start_support, hplan.goal_support)
    res = R.evaluate(c2, cands, _total(LIGHT), assumptions=ass)
    print("\n" + RT.table(res, nc), f"\nwall {res['wall_s']} s, {res['n_keys']} keys, a_plan {res['a_plan']:.4f}")
    return c2, cands, res


def test_u_equals_hpp_static_admit_at_the_static_keys(ctx1, monkeypatch):
    ctx, _, _ = ctx1
    seen = []
    real = AD.admit
    monkeypatch.setattr(SA.AD, "admit", lambda *a, **k: seen.append(real(*a, **k)) or seen[-1])
    theta = R.RC.theta_box(*_total(LIGHT))
    ctx._adm.clear()
    ctx.plan_admission(theta)
    adm = seen[-1]
    assert adm.a_admit is not None
    u_nom = ctx.static_u(theta, AD.A_NOM)
    assert abs(u_nom - adm.u_nom) <= 1e-9, (u_nom, adm.u_nom)
    for seg in ("lift", "carry", "place"):
        row = next(r for r in adm.rows if r.name == f"torque_payload[{seg}]")
        u_seg = ctx.u_max(theta, ctx.ps.per_seg[seg], adm.a_admit)[0]
        assert abs(u_seg - row.worst["u_max"]) <= 1e-9, (seg, u_seg, row.worst["u_max"])


def test_light_every_candidate_at_every_branch_point(light):
    ctx, cands, res = light
    assert res["plan"]["action"] and not res["plan"]["action"].startswith("refuse") and res["still"]["ok"]
    for seg, p in res["parts"].items():
        assert [c["skill"] for c in p["candidates"]] == [sk for sk, _ in cands[seg]]
        for c in p["candidates"]:
            assert c["n_branch_points"] == len(p["branch_times"]) and [b["t"] for b in c["per_branch"]] == p["branch_times"]
            assert c["possible"] in ("pass", "fail", "missing") and (c["possible"] != "pass" or c["guarantee"] == "sampled")
            for b in c["per_branch"]:
                assert not any(f.get("row") == "collision" and f.get("guarantee") == "missing" for f in b["failing"])     # the stored recheck is read


def test_light_stop_only_skills_are_refused_at_their_landing(light):
    ctx, cands, res = light
    for seg, p in res["parts"].items():
        for c in p["candidates"]:
            if c["skill"] in ("hold", "let_go"):
                assert c["landing"] == "fail" and c["possible"] == "fail" and c["first_fail_t"] == p["branch_times"][0]
                assert all(b["recovery"]["pieces"] == [] for b in c["per_branch"])
                assert any("USER 11-17" in (f.get("why") or "") for f in c["per_branch"][0]["failing"])
            else:
                assert {b["landing_kind"] for b in c["per_branch"]} <= {"set_down:start", "set_down:goal"}


def test_without_a_recheck_no_candidate_is_possible(light):
    ctx, cands, res = light
    saved = ctx.data
    try:
        ctx.data = dict(saved, recheck=None)
        for seg, _ in R.SEGS:
            for sk, g in cands[seg]:
                c = R.candidate(ctx, seg, sk, g, R.RC.theta_box(*_total(LIGHT)))
                assert c["possible"] != "pass" and c["motion"] in ("missing", "fail")
    finally:
        ctx.data = saved


def test_prior_still_pose_refutes(ctx1):
    ctx, _, _ = ctx1
    theta = R.RC.theta_box(*_total(PR.prior_contents("box_stand")))
    still = ctx.still_row(theta)
    assert not still.ok and still.worst["u_max"] > 1.0 and "holding the crate still" in still.why
    assert ctx.plan_admission(theta)["action"].startswith("refuse")
    c = R.candidate(ctx, "carry", "retrace", dict(support="counter", region=None), theta)
    assert c["possible"] == "fail" and c["guarantee"] == "refuted"
