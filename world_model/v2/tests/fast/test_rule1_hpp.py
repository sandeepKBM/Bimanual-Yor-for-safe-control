"""tests/fast/test_rule1_hpp.py -- backends/rule1_hpp and its hooks, no physics (synthetic HPP parts of tests/fast/test_hpp_recovery; no HPP env, no world).

  clock     path_clock.stop_from is the executor's stop loop (clock_step with r_goal = 0); reference_ratio reads lim_a_t on a tube part (the limit clock_step brakes within)
  data      runs/recovery_truth.path_data is plain and complete (lim_a_t carried when the part has it)
  keys      motion keys, branch keys, stop-end keys; the finish case; unique names; keys_between; the keys the recovery pieces walk
  rows      landing_of; collision_row on both recheck record forms and without one
  service   candidate() evaluates every branch point (no first-pass stop) and splits motion from landing; skill_goal agrees with runs/carry/hpp_carry.recovery_backups
"""
import types

import numpy as np
import pytest

from world_model.v2.backends import rule1_hpp as R
from world_model.v2.checks import rule1 as R1
from world_model.v2.checks import theta as TH
from world_model.v2.checks.row import Row
from world_model.v2.controllers import path_clock as PC
from world_model.v2.core.types import DT, PlanRefused
from world_model.v2.planners import hpp_plan as HP
from world_model.v2.planners import hpp_recovery as HR
from world_model.v2.runs import recovery_truth as RT
from world_model.v2.tests.fast.test_hpp_recovery import _plan
from world_model.v2.tests.fast.test_path_clock import _at, _smooth_refs

RECHECK_SUMMARY = dict(ok=True, parts={n: dict(ok=True, n=10, min_grown=0.03) for n in HP.CARRY_PARTS})


def _data(recheck=RECHECK_SUMMARY):
    hp, sol = _plan()
    for n in HP.CARRY_PARTS:
        hp.parts[n].full_q[:, -4:] = (0.0, 0.0, 0.0, 1.0)
    cr, ce = hp.parts["P1"].full_q[0][-7:], hp.parts["P3"].full_q[-1][-7:]
    return hp, sol, RT.path_data(hp, sol, recheck=recheck, crate_rest=cr, crate_end=ce, base_yaw_grasp=0.0)


# ---------------------------------------------------------------------------------------------------------------- clock
def test_stop_from_is_the_executor_stop_loop():
    rng = np.random.default_rng(11)
    for _ in range(8):
        refs = _smooth_refs(rng)
        T = (len(refs["y_d"]) - 1) * DT
        tau0 = float(rng.uniform(0, 0.6 * T))
        st = PC.stop_from(refs, tau0, 1.0, T, record=True)
        tau, r, n = tau0, 1.0, 0
        while tau < T - 1e-12 and r > 0.0:                         # executor._run_wb(until_rest=True) with r_goal = 0
            tau, r = PC.clock_step(refs, tau, r, 0.0, T)
            n += 1
        assert (st["tau_end"], st["r_end"], st["steps"]) == (tau, r, n) and not st["capped"]
        assert st["finish"] == (tau >= T - 1e-9) and len(st["taus"]) == n + 1 and st["taus"][0] == tau0
        assert st["ratio_max"] <= 1.0 + HP.RATIO_TOL


def test_reference_ratio_reads_lim_a_t():
    """on a tube part the clock brakes within lim_a_t (per sample); the ratio of the stop is taken against the same limit, so it stays <= 1 + RATIO_TOL there and equals the
    hand-computed ratio against lim_a_t; read against the constant lim_a it would differ."""
    rng = np.random.default_rng(5)
    n_diff = 0
    for _ in range(8):
        refs = _smooth_refs(rng)
        lat = np.maximum(0.35 * refs["lim_a"], 1.05 * np.abs(refs["y_dd"]))
        rr = dict(refs, lim_a_t=lat)
        T = (len(refs["y_d"]) - 1) * DT
        tau0 = float(rng.uniform(0, 0.5 * T))
        st = PC.stop_from(rr, tau0, 1.0, T, record=True)
        assert st["ratio_max"] <= 1.0 + HP.RATIO_TOL
        tau, r, worst, worst_const = tau0, 1.0, 0.0, 0.0
        while tau < T - 1e-12 and r > 0.0:
            r0, tb = r, tau
            tau, r = PC.clock_step(rr, tau, r, 0.0, T)
            yd, ydd = _at(refs["y_d"], tb), _at(refs["y_dd"], tb)
            for q in (r0, r):
                worst = max(worst, float(np.max(np.abs((r - r0) / DT * yd + q * q * ydd) / _at(lat, tb))))
            worst_const = max(worst_const, PC.reference_ratio(refs, tb, r0, r))
        assert st["ratio_max"] == pytest.approx(worst, rel=1e-9, abs=1e-12)
        n_diff += abs(worst_const - worst) > 1e-6
    assert n_diff >= 1


# ---------------------------------------------------------------------------------------------------------------- data
def test_path_data_is_plain_and_complete():
    hp, sol, d = _data()
    assert d["motion_key_s"] == HR.MOTION_KEY_S == 0.05 and d["ratio_tol"] == HP.RATIO_TOL and d["a_recovery"] == hp.a_recovery and d["start_support"] == "counter"
    for P in HP.CARRY_PARTS:
        p = d["parts"][P]
        n = len(p["t"])
        assert p["q18"].shape == (n, 18) and p["s_t"].shape == (n,) and {"y_d", "y_dd", "lim_a"} <= set(p["refs"]) and p["T"] == pytest.approx(p["t"][-1])
        assert ("lim_a_t" in p["refs"]) == (hp.parts[P].lim_a_t is not None)
        assert d["static_q"][P].shape[1] == 18
    assert d["plan_key"] == hp.plan_key() and d["crate_rest"].shape == (7,) and d["recheck"] is RECHECK_SUMMARY


# ---------------------------------------------------------------------------------------------------------------- keys
def test_motion_keys_branch_keys_and_stop_end_keys():
    hp, sol, d = _data()
    K = R.HppKeys(d)
    for seg, P in R.SEGS:
        T = K.T[seg]
        taus = sorted(K.order[P])
        grid = [k * 0.05 for k in range(int(np.ceil(T / 0.05 - 1e-9))) if k * 0.05 < T - 1e-9] + [T]
        assert all(any(abs(t - g) < 1e-8 for t in taus) for g in grid)
        assert abs(taus[-1] - T) < 1e-9 and abs(taus[0]) < 1e-12
        brs = K.branches[seg]
        assert [b.t for b in brs] == R1.branch_times(T)
        for b in brs:
            assert K.order[P][round(b.tau_b, 9)] == b.key_b and K.order[P][round(b.tau_end, 9)] == b.key_e
            assert b.tau_b - 1e-12 <= b.tau_end <= T + 1e-9
            assert b.finish or b.r_end <= 1e-9
            assert b.ratio_max <= 1.0 + d["ratio_tol"]
        j = 50
        kb = K.order[P].get(round(j * DT, 9))
        if kb is not None:
            assert np.abs(K.q[kb] - d["parts"][P]["q18"][j]).max() < 1e-12


def test_finish_case_and_part_start():
    hp, sol, d = _data()
    K = R.HppKeys(d)
    for seg, P in R.SEGS:
        last = K.branches[seg][-1]
        assert last.t == pytest.approx(K.T[seg]) and last.finish and last.tau_end == pytest.approx(K.T[seg]) and last.key_b == last.key_e and last.steps == 0
        first = K.branches[seg][0]
        assert first.tau_b == 0.0 and first.tau_end >= 0.0
    mid = [b for b in K.branches["carry"] if 0.0 < b.t < K.T["carry"]]
    assert any(not b.finish and b.tau_end > b.tau_b for b in mid), "a mid-part stop travels a positive clock time"


def test_key_names_are_unique_per_time():
    hp, sol, d = _data()
    K = R.HppKeys(d)
    names = [k for P in HP.CARRY_PARTS for k in K.order[P].values()]
    assert len(names) == len(set(names)) == len(K.q)
    for P in HP.CARRY_PARTS:
        for tau, k in K.order[P].items():
            assert abs(float(k.split("@")[1]) - tau) < 1e-9


def test_keys_between_includes_both_ends_in_order():
    hp, sol, d = _data()
    K = R.HppKeys(d)
    b = next(b for b in K.branches["carry"] if 0.0 < b.t < K.T["carry"] and not b.finish)
    ks = K.keys_between("P2", b.tau_b, b.tau_end)
    assert ks[0] == b.key_b and ks[-1] == b.key_e
    taus = [float(k.split("@")[1]) for k in ks]
    assert taus == sorted(taus) and all(b.tau_b - 1e-6 <= t <= b.tau_end + 1e-6 for t in taus)


def test_piece_keys_follow_the_recovery_pieces():
    hp, sol, d = _data()
    K = R.HppKeys(d)
    b = next(b for b in K.branches["carry"] if b.t == pytest.approx(5.0))
    s_end = K.s_end(b)
    back = hp.plan_recovery(HR.BranchState("P2", s_end), HR.RecoveryGoal("counter")).summary()
    ks = K.piece_keys(b, dict(back, s_end=s_end))
    p2 = [k for k in ks if k.startswith("P2@")]
    p1 = [k for k in ks if k.startswith("P1@")]
    assert p2 and p1 and p2[0].endswith("@0.000000000") and p1[0].endswith("@0.000000000") and b.key_e in p2
    assert max(float(k.split("@")[1]) for k in p2) == pytest.approx(b.tau_end, abs=1e-5) and len(p1) == len(K.order["P1"])
    fwd = hp.plan_recovery(HR.BranchState("P2", s_end), HR.RecoveryGoal("shelf")).summary()
    kf = K.piece_keys(b, dict(fwd, s_end=s_end))
    assert min(float(k.split("@")[1]) for k in kf if k.startswith("P2@")) == pytest.approx(b.tau_end) and any(k.startswith("P3@") for k in kf) and not any(k.startswith("P1@") for k in kf)
    assert K.piece_keys(b, dict(end="hold", pieces=[], s_end=s_end)) == []               # a stop-only skill walks no piece


# ---------------------------------------------------------------------------------------------------------------- rows
def test_landing_of():
    L = R.landing_of
    assert L("retrace", dict(end="start")) == "set_down:start" and L("set_down", dict(end="goal")) == "set_down:goal" and L("set_down", dict(end="start")) == "set_down:start"
    assert L("hold", dict(end="hold")) == "hold:stop" and L("let_go", dict(end="hold")) == "let_go:in_place"


def test_collision_row_needs_a_recheck_record():
    r = R.collision_row(None, ["P1"])
    assert not r.ok and r.guarantee == "missing"
    for rc in (dict(ok=False, parts={"P1": dict(ok=True, n=7), "P2": dict(ok=False, n=3), "P3": dict(ok=None)}),                       # summary form (hpp_carry / hpp_wb_smoke)
               dict(parts={"P1": dict(ok=True, stats=dict(n_samples=7)), "P2": dict(ok=False), "P3": dict(ok=None)})):                   # raw hpp_planner.recheck form
        ok = R.collision_row(rc, ["P1"])
        assert ok.ok and ok.guarantee == "sampled" and ok.worst["n_samples"] == 7
        assert R.collision_row(rc, ["P1", "P2"]).guarantee == "refuted" and R.collision_row(rc, ["P1", "P3"]).guarantee == "missing"


# ---------------------------------------------------------------------------------------------------------------- service
class _Stub:
    """a Ctx without physics: the motion row passes where motion_ok(br, skill), the landing row where landing_ok(skill)."""

    def __init__(self, K, motion_ok, landing_ok):
        self.keys, self.motion_ok, self.landing_ok, self.calls = K, motion_ok, landing_ok, []

    def recovery_rows(self, br, skill, goal, theta):
        self.calls.append((br.t, skill))
        ok = self.motion_ok(br, skill)
        mo = Row(f"{skill}@t={br.t:.2f}:motion", ok, margin=None, unit="mixed", guarantee="sampled" if ok else "refuted",
                 worst={"stop": dict(ok=ok, guarantee="sampled" if ok else "refuted", why="" if ok else "stop fails")}, why="" if ok else "stop: stop fails")
        lok = self.landing_ok(skill)
        la = Row("landing", lok, margin=None, unit="", guarantee="proof" if lok else "refuted", why="" if lok else "not on a support")
        return mo, la, dict(landing="set_down:start" if lok else "hold:stop", summary=dict(end="start"), n_stop_keys=2, n_move_keys=3)


def test_candidate_evaluates_every_branch_point_and_splits_motion_from_landing():
    hp, sol, d = _data()
    K = R.HppKeys(d)
    theta = TH.ThetaSet.box(total_kg=(0.75, 0.84))
    brs = K.branches["carry"]
    st = _Stub(K, lambda b, sk: b.t < 3.0 or sk != "retrace", lambda sk: sk in ("retrace", "set_down"))
    c = R.candidate(st, "carry", "retrace", dict(support="counter"), theta)
    assert [t for t, _ in st.calls] == [b.t for b in brs]                                       # no stop at the first failing branch point
    assert c["motion"] == "fail" and c["landing"] == "pass" and c["possible"] == "fail" and c["guarantee"] == "refuted" and c["first_fail_t"] == pytest.approx(3.0)
    assert c["n_branch_points"] == len(brs) and c["per_branch"][-1]["failing"][0]["row"] == "stop"
    s = R.candidate(st, "carry", "set_down", dict(support="counter"), theta)
    assert s["possible"] == "pass" and s["guarantee"] == "sampled" and s["first_fail_t"] is None   # proof landing rows: the candidate is still capped at sampled
    h = R.candidate(st, "carry", "hold", None, theta)
    assert h["motion"] == "pass" and h["landing"] == "fail" and h["possible"] == "fail" and h["first_fail_t"] == 0.0


def test_skill_goal_agrees_with_hpp_carry_recovery_backups():
    from world_model.v2.runs.carry import hpp_carry as HC
    hp, _ = _plan()
    step_of = dict(P1="lift", P2="move", P3="place")
    for sk in HC.RECOVERY_SKILLS:
        cp = types.SimpleNamespace(steps=[dict(index=i, skill=step_of[P], backup=sk, phase="carry") for i, P in enumerate(HP.CARRY_PARTS)])
        out, _ = HC.recovery_backups(cp, hp, ("retreat", 0.05, 0.5))
        for P in HP.CARRY_PARTS:
            g = HR.skill_goal(sk, P, hp.start_support, hp.goal_support)
            if g is None:
                assert out[P][0] == ("wb_stop",)
            else:
                assert out[P][0] == ("wb_recover", g.to_json())
    with pytest.raises(PlanRefused, match="not covered"):
        HR.skill_goal("fly", "P2", "counter", "shelf")


def test_candidates_cover_every_recovery_skill_on_every_part():
    from world_model.v2.proposer import schema as S
    c, nc = RT.candidates("counter", "shelf")
    assert set(c) == {"lift", "carry", "place"} and all(nc[s] == {} for s in nc)
    for seg, lst in c.items():
        assert [sk for sk, _ in lst] == list(S.RECOVERY_SKILLS)
        assert dict(lst)["hold"] is None and dict(lst)["let_go"] is None and dict(lst)["retrace"] == HR.RecoveryGoal("counter").to_json()
    assert dict(c["place"])["set_down"] == HR.RecoveryGoal("shelf").to_json() and dict(c["carry"])["set_down"] == HR.RecoveryGoal("counter").to_json()
