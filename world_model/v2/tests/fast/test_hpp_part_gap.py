"""planners/hpp_planner.part_gap: a solved HPP solution whose part does not end where the next starts is refused as a planner_defect (acvar a_s1 / c_s1, 2026-12-15: a bent grasp leg's G2 was a zero-length path at the
pre-grasp; review 2026-12-15 items 17, 18: base x, y, yaw and crate xyz are compared too, the refusal is a defect that no other seed retries, and with several workers the first gap-free one wins).
CPU, no HPP env.  PYTHONPATH=. python -m pytest -q world_model/v2/tests/fast/test_hpp_part_gap.py"""
import json
import pathlib

import numpy as np
import pytest

from world_model.v2.core.types import PlanRefused
from world_model.v2.planners import hpp_planner as HL

MAP = dict(x=0, y=1, cos=2, sin=3, lift=4, left=list(range(5, 12)), right=list(range(12, 19)), fingers=dict(left=[19, 20], right=[21, 22]))
NQ = 23 + 7                                                              # robot (fingers last) + crate pose


def _q(**set_):
    q = np.linspace(0.1, 1.0, NQ)
    q[2], q[3] = 1.0, 0.0                                                # heading 0
    q[-4:] = [0.0, 0.0, 0.0, 1.0]
    for k, v in set_.items():
        q[int(k[1:])] = v
    return q


def _sol(g2_end_shift=0.0, finger_shift=0.0):
    q = _q()
    qj = q.copy()
    qj[5] += g2_end_shift
    qf = q.copy()
    qf[19] += finger_shift
    return dict(parts={"G1": dict(waypoints=[q.tolist(), q.tolist()]), "G2": dict(waypoints=[q.tolist(), qf.tolist()]), "P1": dict(waypoints=[q.tolist(), qj.tolist()])})


P = dict(mapping=MAP)


def test_a_sound_solution_has_no_gap():
    assert HL.part_gap(P, _sol()) is None
    assert HL.part_gap(P, _sol(finger_shift=0.5)) is None                 # the jaws close at JG by design


def test_a_part_that_ends_short_is_found():
    sol = _sol()
    sol["parts"]["P1"]["waypoints"][0][5] += 0.28                         # the c_s1 case: 0.28 rad at a left-arm joint
    g = HL.part_gap(P, sol)
    assert g["part"] == "G2" and g["next"] == "P1" and g["joint"] == 5 and abs(g["gap"] - 0.28) < 1e-9


def test_base_xy_yaw_and_crate_xyz_are_compared_too():
    def gap(**shift):
        sol = _sol()
        for k, v in shift.items():
            sol["parts"]["P1"]["waypoints"][0][int(k[1:])] += v
        return HL.part_gap(P, sol)
    assert gap(i0=0.3)["what"] == "base_x" and gap(i1=0.3)["what"] == "base_y"
    for idx, nm in ((NQ - 7, "crate_x"), (NQ - 6, "crate_y"), (NQ - 5, "crate_z")):
        g = gap(**{f"i{idx}": 0.02})
        assert g["what"] == nm and g["joint"] == idx and abs(g["gap"] - 0.02) < 1e-12
    sol = _sol()
    sol["parts"]["P1"]["waypoints"][0][-4:] = [0.0, 0.0, 0.0, -1.0]      # the crate quaternion with the other sign: the same rotation, no gap
    assert HL.part_gap(P, sol) is None
    sol = _sol()
    th = 0.2
    sol["parts"]["P1"]["waypoints"][0][2:4] = [np.cos(th), np.sin(th)]    # a heading 0.2 rad off
    g = HL.part_gap(P, sol)
    assert g["what"] == "base_yaw" and abs(g["gap"] - 0.2) < 1e-9 and g["joint"] == MAP["cos"]


def test_the_yaw_difference_is_wrapped():
    sol = _sol()
    sol["parts"]["G2"]["waypoints"][-1][2:4] = [np.cos(np.pi - 1e-6), np.sin(np.pi - 1e-6)]
    sol["parts"]["P1"]["waypoints"][0][2:4] = [np.cos(-np.pi + 1e-6), np.sin(-np.pi + 1e-6)]      # 2e-6 rad apart across the +-pi cut
    assert HL.part_gap(P, sol) is None


def test_a_nan_is_a_gap():
    sol = _sol()
    sol["parts"]["P1"]["waypoints"][0][5] = float("nan")
    assert HL.part_gap(P, sol) is not None


def test_the_gap_becomes_a_planner_defect_that_no_seed_retries():
    sol = _sol()
    sol["parts"]["P1"]["waypoints"][0][6] += 1.0
    r = HL._gap_refusal(P, sol)
    assert r["refused"] == "planner_defect" and r["refused"] not in HL.NO_PATH and "part_gap" not in HL.NO_PATH and r["part"] == "G2" and r["refused_info"]["part_gap"]["gap"] > 0.9
    assert HL._is_gap_defect(r) and not HL._retry(r)
    assert HL._gap_refusal(P, _sol()).get("refused") is None


def _problem(d, seed=5):
    files = {}
    for k in ("robot_urdf", "robot_srdf", "crate_urdf", "crate_srdf"):           # the files the server needs (hpp_planner.problem_gaps): a problem without them is refused as stale
        (d / k).write_text(k)
        files[k] = str(d / k)
    p = dict(seed=seed, out_dir=str(d), files=files, margins=dict(move=0.04), budget_s=dict(P2=1.0), shortcut_s=1.0, mapping=MAP)
    (d / "problem.json").write_text(json.dumps(p))
    return d / "problem.json"


def test_a_gap_solution_is_not_retried_not_cached_and_named_a_planner_defect(tmp_path, monkeypatch):
    asked = []

    def fake(pj, P_, timeout_s, hpp_python, parts=None, seed=None):
        asked.append(seed)
        s = _sol()
        s["parts"]["P1"]["waypoints"][0][6] += 1.0
        return s, None
    monkeypatch.setattr(HL, "_solution", fake)
    pj = _problem(tmp_path)
    for _ in range(2):
        with pytest.raises(PlanRefused) as e:
            HL.run(pj)
        assert e.value.info["reason"] == "hpp_error" and e.value.info["server_reason"] == "planner_defect" and e.value.info["part"] == "G2"
    assert asked == [5, 5]                                               # one seed each call (no retry), and nothing was cached as final: the second call solved again
    assert not (tmp_path / "cache").exists() or not list((tmp_path / "cache").glob("*.json"))


def test_a_cached_solution_with_a_gap_is_solved_again(tmp_path, monkeypatch):
    sol = _sol()
    sol["parts"]["P1"]["waypoints"][0][6] += 1.0
    pj = _problem(tmp_path)
    monkeypatch.setattr(HL, "content_key", lambda p, parts=None: "k0")
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache" / "k0.json").write_text(json.dumps(sol))
    assert HL.needs_solve(pj)                                            # the cached file is no answer: the env is needed (hpp_goal_planner raises its RuntimeError without it)
    good = _sol()
    (tmp_path / "cache" / "k0.json").write_text(json.dumps(good))
    assert not HL.needs_solve(pj)
    (tmp_path / "cache" / "k0.json").write_text(json.dumps(dict(refused="no_path", part="P2", parts={}, workers=[{}])))
    assert HL.needs_solve(pj)                                            # a refusal tried with fewer seeds than `tries` goes on
    (tmp_path / "cache" / "k0.json").write_text(json.dumps(dict(refused="no_path", part="P2", parts={}, workers=[{}] * HL.SEED_TRIES)))
    assert not HL.needs_solve(pj)


def _worker_stub(monkeypatch, sols):
    """run_workers with canned solutions: `check` is applied as the real one does; the first complete AND checked one wins."""
    def fake(problem_json, timeout_s, hpp_python, parts, workers, check=None, **k):
        sols_ = [check(s) if (check and s) else s for s in sols]
        win = next((s for s in sols_ if s and not s.get("refused") and s.get("parts")), None)
        return win, [HL._outcome(i, 5 + i, s, 1.0, False) for i, s in enumerate(sols_)], sols_
    monkeypatch.setattr(HL, "run_workers", fake)


def test_several_workers_the_first_gap_free_one_wins(tmp_path, monkeypatch):
    bad = _sol()
    bad["parts"]["P1"]["waypoints"][0][6] += 1.0
    _worker_stub(monkeypatch, [bad, _sol()])
    out = HL.run(_problem(tmp_path), workers=2)
    assert "G2" in out and out["_meta"]["seed"] == 6                      # worker 0 had a gap: worker 1's solution is the answer
    assert [w["solved"] for w in out["_meta"]["workers"]] == [False, True]
    assert (tmp_path / "cache").exists() and len(list((tmp_path / "cache").glob("*.json"))) == 1


def test_several_workers_all_with_gaps_is_a_defect_and_not_cached(tmp_path, monkeypatch):
    bad = _sol()
    bad["parts"]["P1"]["waypoints"][0][6] += 1.0
    _worker_stub(monkeypatch, [bad, bad])
    with pytest.raises(PlanRefused) as e:
        HL.run(_problem(tmp_path), workers=2)
    assert e.value.info["server_reason"] == "planner_defect" and e.value.info["reason"] == "hpp_error"
    assert not (tmp_path / "cache").exists() or not list((tmp_path / "cache").glob("*.json"))
