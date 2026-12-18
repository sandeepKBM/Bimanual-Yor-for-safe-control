"""HPP planner review fixes 2026-12-15 (items 16, 18-24): refusal codes and retry rules of planners/hpp_planner, the server's pure helpers (read from planners/hpp/server.py's source: no pyhpp here),
the weld continuity, the problem-key guard of runs/carry/hpp_carry, the pot side check of proposer/compile.  CPU, no HPP env.
PYTHONPATH=. python -m pytest -q world_model/v2/tests/fast/test_hpp_review_1215.py"""
import ast
import json
import pathlib
import subprocess

import numpy as np
import pytest

from world_model.v2.core.types import PlanRefused
from world_model.v2.planners import hpp_planner as HL
from world_model.v2.planners import hpp_plan as HP

SRC = pathlib.Path(HP.__file__).parent / "hpp" / "server.py"
MP = dict(x=0, y=1, cos=2, sin=3, lift=4, left=list(range(5, 12)), right=list(range(12, 19)))


def _problem(d, seed=5):
    files = {}
    for k in ("robot_urdf", "robot_srdf", "crate_urdf", "crate_srdf"):           # the files the server needs (hpp_planner.problem_gaps): a problem without them is refused as stale
        (d / k).write_text(k)
        files[k] = str(d / k)
    p = dict(seed=seed, out_dir=str(d), files=files, margins=dict(move=0.04), budget_s=dict(P2=1.0), shortcut_s=1.0, mapping=MP)
    (d / "problem.json").write_text(json.dumps(p))
    return d / "problem.json"


def _ok():
    return dict(parts=dict(P2=dict(waypoints=[[0.0, 0.0, 1.0] + [0.0] * 16] * 2, solve_s=1.0)))


def _server(monkeypatch, answers):
    asked = []

    def fake(pj, P, timeout_s, hpp_python, parts=None, seed=None):
        asked.append(seed)
        a = answers[seed]
        return (dict(a, parts={}) if a else _ok()), None
    monkeypatch.setattr(HL, "_solution", fake)
    return asked


# ---- 16: start / goal in collision
def test_the_endpoint_codes_are_not_in_no_path_and_name_hpp_no_path():
    assert not set(HL.ENDPOINT) & set(HL.NO_PATH) and HL.ENDPOINT == ("start_in_collision", "goal_in_collision")


def test_a_start_that_no_seed_changes_is_refused_at_once_and_is_final(tmp_path, monkeypatch):
    info = dict(which="start", seed_independent=True, pairs=[["a", "b", -0.003]])
    asked = _server(monkeypatch, {5: dict(refused="start_in_collision", part="G0", detail="start config invalid: x", refused_info=info)})
    pj = _problem(tmp_path)
    for _ in range(2):
        with pytest.raises(PlanRefused) as e:
            HL.run(pj)
        assert e.value.info["reason"] == "hpp_no_path" and e.value.info["server_reason"] == "start_in_collision" and e.value.info["part"] == "G0"
        assert e.value.info["refused_info"]["pairs"] == [["a", "b", -0.003]] and len(e.value.info["workers"]) == 1
    assert asked == [5]                                                  # no seed retry, and the refusal was cached as final


def test_a_start_or_goal_from_a_seeds_sampling_is_tried_at_the_next_seed(tmp_path, monkeypatch):
    bad = dict(refused="goal_in_collision", part="P1", detail="goal config invalid: x", refused_info=dict(which="goal", seed_independent=False))
    asked = _server(monkeypatch, {5: bad, 6: bad, 7: None})
    out = HL.run(_problem(tmp_path))
    assert asked == [5, 6, 7] and out["_meta"]["seed"] == 7


# ---- 23: a timeout tries the next seed
def _timeouts(monkeypatch, n_timeouts):
    calls = []

    def fake_run(cmd, **k):
        calls.append(cmd[cmd.index("--seed") + 1])
        if len(calls) <= n_timeouts:
            raise subprocess.TimeoutExpired(cmd, 1.0)
        pathlib.Path(cmd[3]).write_text(json.dumps(_ok()))
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(HL.subprocess, "run", fake_run)
    return calls


def test_a_server_timeout_tries_the_next_seed(tmp_path, monkeypatch):
    calls = _timeouts(monkeypatch, 1)
    out = HL.run(_problem(tmp_path), timeout_s=1.0)
    assert calls == ["5", "6"] and out["_meta"]["seed"] == 6
    assert [(w["seed"], w["solved"], w["refused"]) for w in out["_meta"]["workers"]] == [(5, False, "no_path"), (6, True, None)]


def test_every_seed_timing_out_is_hpp_no_path_and_not_cached(tmp_path, monkeypatch):
    calls = _timeouts(monkeypatch, 99)
    pj = _problem(tmp_path)
    with pytest.raises(PlanRefused) as e:
        HL.run(pj, timeout_s=1.0)
    assert e.value.info["reason"] == "hpp_no_path" and len(calls) == HL.SEED_TRIES and "timeout" in e.value.info["detail"]
    assert not (tmp_path / "cache").exists() or not list((tmp_path / "cache").glob("*.json"))      # a timeout is not a final answer


# ---- the server's pure helpers
@pytest.fixture(scope="module")
def S():
    want = {"Refused", "TILT_TOL_DEG", "check_part_tilt", "finger_thetas", "try_finger_thetas", "NOT_REACHED", "junction_counts", "junction_refusal", "_js"}
    tree = ast.parse(SRC.read_text())
    name = lambda n: n.targets[0].id if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) else getattr(n, "name", None)

    class JO:
        @staticmethod
        def theta_hold(jaw, pitch):
            if pitch > 25.0:
                raise RuntimeError(f"no jaw angle keeps the gap at pitch {pitch:g} deg")
            return 0.1 * pitch
    ns = dict(json=json, np=np, JO=JO)
    exec(compile(ast.Module([n for n in tree.body if name(n) in want], []), str(SRC), "exec"), ns)
    return ns


def test_a_tilt_with_no_jaw_angle_rejects_the_sample_not_the_solve(S):
    cfg = dict(fingers=dict(jaw=None))
    th, why = S["try_finger_thetas"](cfg, dict(left=dict(tilt_deg=10.0), right=dict(tilt_deg=-20.0)))
    assert why is None and set(th) == {"left", "right"}
    th, why = S["try_finger_thetas"](cfg, dict(left=dict(tilt_deg=10.0), right=dict(tilt_deg=30.0)))
    assert th is None and "no jaw angle" in why
    with pytest.raises(RuntimeError):                                    # finger_thetas itself still raises
        S["finger_thetas"](cfg, dict(left=30.0))


def _tb(j=18.0, lo=-10.0, hi=30.0):
    return dict(range_deg=[lo, hi], left=dict(min=j, max=j), right=dict(min=-8.0, max=-8.0))


def test_a_part_that_holds_the_crate_without_a_solved_tilt_fails_closed(S):
    f, R = S["check_part_tilt"], S["Refused"]
    f("P1", _tb(), dict(left=18.0, right=-8.0))
    with pytest.raises(R) as e:
        f("P1", _tb(), None)
    assert e.value.reason == "planner_defect" and e.value.part == "P1"
    with pytest.raises(R) as e:
        f("P2", _tb(j=18.5), dict(left=18.0, right=-8.0))
    assert e.value.reason == "claw_tilt_violation" and "changes along the path" in e.value.detail
    with pytest.raises(R) as e:
        f("P2", _tb(j=31.0), dict(left=31.0, right=-8.0))
    assert e.value.reason == "claw_tilt_violation" and "outside the range" in e.value.detail


def test_the_junction_label_counts_samples_that_reached_the_collision_checks(S):
    jr, R = S["junction_refusal"], S["Refused"]
    draws = lambda **fails: dict(draws=[dict(JG=dict(tries=9, fails=dict(dict(project=0, chain=0, invalid=0), **fails)))])
    assert jr("G1", "m", draws(claw_crate=5, invalid=2), "grasp").reason == "claw_crate_collision"
    assert jr("G1", "m", draws(claw_crate=2, invalid=5), "grasp").reason == "no_junction"
    # draws that never reached the collision checks (projection, chain, tilt range, no jaw angle, time) are on neither side
    assert jr("G1", "m", draws(claw_crate=1, project=40, chain=3, tilt=30, jaw=30, time=2), "grasp").reason == "claw_crate_collision"
    info = dict(draws=[dict(fail="claw_crate: the closed claw is 1 mm from the crate"), dict(fail="jaw: no jaw angle"), dict(fail="jaw: no jaw angle"), dict(fail="JB invalid: x")])
    e = jr("G1", "m", info, "grasp")
    assert e.reason == "claw_crate_collision" and e.info["label_counts"] == dict(claw_crate=1, other=1)
    assert jr("G1", "m", dict(draws=[]), "grasp").reason == "no_junction"


def test_out_of_time_is_no_junction_with_why_time(S):
    e = S["junction_refusal"]("G1", "m", dict(timed_out=True, budget_s=60.0, draws=[dict(JG=dict(fails=dict(claw_crate=9, invalid=0)))]), "grasp")
    assert e.reason == "no_junction" and e.info["why"] == "time" and e.info["junction_info"]["timed_out"] is True


# ---- 17: weld continuity over base and crate
def test_the_weld_continuity_also_compares_base_and_crate():
    from world_model.v2.backends import hpp_static as HS
    q = np.linspace(0.0, 1.0, 18)
    h = np.r_[np.linspace(0.0, 1.0, 24), [0.4, -0.2, 0.9, 0, 0, 0, 1.0]]
    mk = lambda qq, hh: dict(q=np.tile(qq, (3, 1)), hpp_q=np.tile(hh, (3, 1)))
    assert HS.weld_continuity(dict(G2=mk(q, h), P1=mk(q, h))) == 0.0
    for col, d in ((0, 0.01), (1, 0.01)):
        q2 = q.copy()
        q2[col] += d
        with pytest.raises(ValueError, match="weld_continuity"):
            HS.weld_continuity(dict(G2=mk(q, h), P1=mk(q2, h)))
    q2 = q.copy()
    q2[2] += 2 * np.pi                                                   # another unwrapping of the same heading: no gap
    assert HS.weld_continuity(dict(G2=mk(q, h), P1=mk(q2, h))) == 0.0
    q2[2] = q[2] + 0.3
    with pytest.raises(ValueError, match="weld_continuity"):
        HS.weld_continuity(dict(G2=mk(q, h), P1=mk(q2, h)))
    h2 = h.copy()
    h2[-5] += 0.01                                                       # crate z
    with pytest.raises(ValueError, match="weld_continuity"):
        HS.weld_continuity(dict(G2=mk(q, h), P1=mk(q, h2)))
    h3 = h.copy()
    h3[-4:] = [0, 0, 0, -1.0]                                            # the crate quaternion's sign is no gap
    assert HS.weld_continuity(dict(G2=mk(q, h), P1=mk(q, h3))) == 0.0


# ---- 22: the problem on disk is this plan's problem
def test_the_problem_key_guard(tmp_path):
    from world_model.v2.runs.carry import hpp_carry as HC
    pj = _problem(tmp_path)
    key = HL.content_key(pj)
    assert HC.problem_key_error(pj, key) is None and HC.plan_assign(pj, key) == dict(left="left", right="right")
    assert "another plan's problem" in HC.problem_key_error(pj, "0" * 64)
    assert "no solution key" in HC.problem_key_error(pj, None)
    with pytest.raises(PlanRefused) as e:
        HC.plan_assign(pj, "0" * 64)
    assert e.value.info["reason"] == "planner_defect"
    p = json.loads(pj.read_text())
    p["seed"] = 9                                                        # another plan wrote this folder afterwards
    pj.write_text(json.dumps(p))
    assert HC.problem_key_error(pj, key) is not None
    assert HC.plan_assign(pj) == dict(left="left", right="right")        # key=None: not checked (the old call)


# ---- 21: pot side
def test_a_swap_is_refused_for_the_pot_and_named():
    from world_model.v2.proposer import compile as PC
    errs = PC.grasp_side_errors("pot", dict(side="swap", roll_deg=None), "steps[1].args")
    assert len(errs) == 1 and "steps[1].args.side" in errs[0]
    assert PC.grasp_side_errors("pot", dict(side="same"), "w") == [] and PC.grasp_side_errors("box_stand", dict(side="swap"), "w") == []


def test_recovery_per_part_errors_keep_the_base_level_tag_when_a_base_command_error_is_present():
    from world_model.v2.proposer import compile as PC
    base, other, rec = "step 1 base_move: no base command passes the tip row", "the plan places on 'x'", "steps[2] (move) names recovery 'a' (reason=recovery_per_part part=P2)"
    e = PC.behind_rejection([base, other, rec], [rec], True)
    assert e.stage == "planner" and e.reasons == [base, "reason=base_level", other, rec]
    e = PC.behind_rejection([other, rec], [rec], True)                  # recovery errors without a base-command error: a compile rejection, as before
    assert e.stage == "compile" and e.reasons == [other, rec]
    e = PC.behind_rejection([other], [], True)                          # no recovery errors: tagged, as before
    assert e.stage == "planner" and e.reasons == ["reason=base_level", other]
    assert PC.behind_rejection([base, rec], [rec], False).stage == "compile"          # a command was given: not a base-level failure
