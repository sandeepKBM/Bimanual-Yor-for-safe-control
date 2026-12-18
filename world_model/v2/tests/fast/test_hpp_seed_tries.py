"""planners/hpp_planner.run: a refusal of the search is tried again with the next seeds, in order, and the first validated solution wins (USER 2026-12-14)."""
import json

import pytest

from world_model.v2.core.types import PlanRefused
from world_model.v2.planners import hpp_planner as HPL

MP = dict(x=0, y=1, cos=2, sin=3, lift=4, left=list(range(5, 12)), right=list(range(12, 19)))


def _problem(d):
    files = {}
    for k in ("robot_urdf", "robot_srdf", "crate_urdf", "crate_srdf"):           # the files the server needs (hpp_planner.problem_gaps): a problem without them is refused as stale
        (d / k).write_text(k)
        files[k] = str(d / k)
    p = dict(seed=5, out_dir=str(d), files=files, margins=dict(move=0.04), budget_s=dict(P2=1.0), shortcut_s=1.0, mapping=MP)
    (d / "problem.json").write_text(json.dumps(p))
    return d / "problem.json"


def _server(monkeypatch, answers):
    """answers {seed: refusal or None}; returns the list of the seeds asked."""
    asked = []

    def fake(pj, P, timeout_s, hpp_python, parts=None, seed=None):
        asked.append(seed)
        ref = answers[seed]
        return (dict(refused=ref, part="P2", detail="d", parts={}) if ref else dict(parts=dict(P2=dict(waypoints=[[0.0] * 2 + [1.0] + [0.0] * 16] * 2, solve_s=1.0)))), None

    monkeypatch.setattr(HPL, "_solution", fake)
    return asked


def test_next_seeds_are_tried_until_one_solves(tmp_path, monkeypatch):
    asked = _server(monkeypatch, {5: "invalid_path", 6: "no_path", 7: None})
    out = HPL.run(_problem(tmp_path))
    assert asked == [5, 6, 7] and out["_meta"]["seed"] == 7 and not out["_meta"]["cached"]
    assert [(w["seed"], w["solved"], w["refused"]) for w in out["_meta"]["workers"]] == [(5, False, "invalid_path"), (6, False, "no_path"), (7, True, None)]
    assert HPL.run(tmp_path / "problem.json")["_meta"]["cached"] and asked == [5, 6, 7]


def test_all_seeds_refused_is_a_refusal_and_is_final(tmp_path, monkeypatch):
    assert HPL.SEED_TRIES == 4
    asked = _server(monkeypatch, {s: "no_path" for s in range(5, 12)})
    pj = _problem(tmp_path)
    for _ in range(2):
        with pytest.raises(PlanRefused) as e:
            HPL.run(pj)
        assert e.value.info["reason"] == "hpp_no_path" and len(e.value.info["workers"]) == 4
    assert asked == [5, 6, 7, 8]


def test_a_cached_refusal_with_fewer_tries_continues_at_the_next_seed(tmp_path, monkeypatch):
    asked = _server(monkeypatch, {5: "no_path", 6: None})
    pj = _problem(tmp_path)
    with pytest.raises(PlanRefused):
        HPL.run(pj, tries=1)
    assert HPL.run(pj)["_meta"]["seed"] == 6 and asked == [5, 6]


def test_a_server_error_is_not_tried_again(tmp_path, monkeypatch):
    asked = _server(monkeypatch, {5: "error", 6: None})
    with pytest.raises(PlanRefused) as e:
        HPL.run(_problem(tmp_path))
    assert e.value.info["reason"] == "hpp_error" and asked == [5]
