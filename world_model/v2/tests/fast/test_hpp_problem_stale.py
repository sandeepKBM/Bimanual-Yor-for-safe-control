"""planners/hpp_planner: an old / incomplete problem.json is a NAMED refusal (hpp_problem_stale), never a KeyError in the server; a failed solve never replaces (or removes) a solved solution.json (round 5, item 4:
2026-12-15 a re-solve of hpp_dev4_w3_drawn/box_stand_w03_clean, whose problem.json had no robot_open_urdf, unlinked the solved solution.json and wrote a KeyError refusal in its place)."""
import json
import pathlib
import subprocess
import sys

import pytest

from world_model.v2.core.types import PlanRefused
from world_model.v2.planners import hpp_planner as HPL

MP = dict(x=0, y=1, cos=2, sin=3, lift=4, left=list(range(5, 12)), right=list(range(12, 19)))
SOLVED = dict(seed=5, parts=dict(P2=dict(waypoints=[[0.0] * 19] * 2, solve_s=1.0)))


def _problem(d, with_open=True, tilt=None, mode="grasp"):
    keys = ["robot_urdf", "robot_srdf", "crate_urdf", "crate_srdf", "env_move_urdf", "env_move_srdf", "env_still_urdf", "env_still_srdf"] + (["robot_open_urdf", "robot_open_srdf"] if with_open else [])
    files = {}
    for k in keys:
        (d / k).write_text("x")
        files[k] = str(d / k)
    p = dict(seed=5, out_dir=str(d), files=files, envs=dict(move={}, still={}), mode=mode, grasp=dict(tilt=tilt), margins=dict(move=0.04), budget_s=dict(P2=1.0), shortcut_s=1.0, mapping=MP)
    (d / "problem.json").write_text(json.dumps(p))
    return d / "problem.json", p


def test_problem_gaps_names_the_missing_robot_open(tmp_path):
    pj, P = _problem(tmp_path, with_open=False)
    assert HPL.problem_gaps(P) == ["robot_open_urdf", "robot_open_srdf"]
    with pytest.raises(PlanRefused) as e:
        HPL.require_complete(P)
    assert e.value.info["reason"] == "hpp_problem_stale"
    pj2, P2 = _problem(tmp_path, with_open=False, tilt=dict(open_theta=0.1))                       # claw-tilt problems use ONE robot: complete without robot_open
    assert HPL.problem_gaps(P2) == []
    (tmp_path / "robot_urdf").unlink()
    assert HPL.problem_gaps(P2) == ["robot_urdf"]                                                  # a listed file that is gone


def test_run_refuses_a_stale_problem_before_the_server_and_keeps_the_solved_file(tmp_path, monkeypatch):
    pj, P = _problem(tmp_path, with_open=False)
    (tmp_path / "solution.json").write_text(json.dumps(SOLVED))
    called = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: called.append(a))
    with pytest.raises(PlanRefused) as e:
        HPL.run(pj)
    assert e.value.info["reason"] == "hpp_problem_stale" and not called
    assert json.loads((tmp_path / "solution.json").read_text()) == SOLVED


def _fake_server(monkeypatch, answer):
    """subprocess.run stand-in: the server writes `answer` to its OUT argument (argv[2])."""
    def run(cmd, **k):
        pathlib.Path(cmd[3]).write_text(json.dumps(answer))
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(subprocess, "run", run)


def test_a_failed_solve_does_not_overwrite_a_solved_solution(tmp_path, monkeypatch):
    pj, P = _problem(tmp_path)
    (tmp_path / "solution.json").write_text(json.dumps(SOLVED))
    _fake_server(monkeypatch, dict(seed=6, parts={}, refused="error", part="", detail="KeyError: 'x'"))
    sol, _ = HPL._solution(pj, P, 10.0, sys.executable)
    assert sol["refused"] == "error"                                                               # the caller sees the failure ...
    assert json.loads((tmp_path / "solution.json").read_text()) == SOLVED                          # ... the solved file is untouched
    assert not list(tmp_path.glob("solution.json.run*"))                                           # no temp file left


def test_a_solved_answer_replaces_the_file_and_a_refusal_replaces_a_refusal(tmp_path, monkeypatch):
    pj, P = _problem(tmp_path)
    (tmp_path / "solution.json").write_text(json.dumps(dict(parts={}, refused="no_path", part="P2")))
    _fake_server(monkeypatch, SOLVED)
    HPL._solution(pj, P, 10.0, sys.executable)
    assert json.loads((tmp_path / "solution.json").read_text()) == SOLVED
    (tmp_path / "solution.json").write_text(json.dumps(dict(parts={}, refused="no_path", part="P2")))
    _fake_server(monkeypatch, dict(parts={}, refused="invalid_path", part="P2"))
    HPL._solution(pj, P, 10.0, sys.executable)
    assert json.loads((tmp_path / "solution.json").read_text())["refused"] == "invalid_path"       # an unsolved file has nothing to protect


def test_server_check_problem_rule_matches_the_planner_rule(tmp_path):
    """the server (HPP env: cannot import the repo) repeats problem_gaps: the same keys on the same inputs (its source is parsed, the HPP libraries are not imported)."""
    import ast
    src = (pathlib.Path(HPL.SERVER)).read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "check_problem")
    ns = {"pathlib": pathlib}
    class Refused(Exception):
        def __init__(self, reason, part, detail="", **info):
            super().__init__(reason)
            self.reason, self.info = reason, info
    ns["Refused"] = Refused
    exec(compile(ast.Module([fn], []), "server.check_problem", "exec"), ns)
    for with_open, tilt in ((True, None), (False, None), (False, dict(open_theta=0.1))):
        d = tmp_path / f"{with_open}_{bool(tilt)}"
        d.mkdir()
        pj, P = _problem(d, with_open=with_open, tilt=tilt)
        gaps = HPL.problem_gaps(P)
        if gaps:
            with pytest.raises(Refused) as e:
                ns["check_problem"](P)
            assert e.value.reason == "problem_stale" and e.value.info["missing"] == gaps
        else:
            ns["check_problem"](P)
