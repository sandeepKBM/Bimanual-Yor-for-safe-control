"""D3 (11-20): propose.callback record + budgets.  MOCK backends only; no network, no subprocess.
   PYTHONPATH=. python -m pytest -q world_model/v2/stack/tests/test_callback_gate.py"""
import json
import subprocess
from pathlib import Path

import pytest

from world_model.v2.house.lang.backend import CachedVLM
from world_model.v2.stack.proposer import mock as MK
from world_model.v2.stack.proposer import propose as PP
from world_model.v2.stack.proposer import prompt as PR

TASK = "box"


@pytest.fixture(autouse=True)
def _guards(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("subprocess spawned")
    monkeypatch.setattr(subprocess, "run", boom)
    monkeypatch.setattr(subprocess, "Popen", boom)
    monkeypatch.setenv("BIMANUAL_NO_NETWORK", "1")


@pytest.fixture(scope="module")
def plan(tmp_path_factory):
    p, _ = PP.propose(TASK, backend_spec="mock:fixture", cache_dir=str(tmp_path_factory.mktemp("pc")))
    return p


def test_callback_prompt_content(plan):
    f = PR.scene_facts(TASK)
    t = PR.callback_prompt(TASK, plan, dict(step=1), dict(why="x", worst=[1, 2]), f, 3)
    assert PR.CALLBACK_MARK in t and "ADOPT STEP: 3" in t and "YOUR RUNNING PLAN" in t and "ROBOT STATE AT SEND TIME" in t and "EVIDENCE" in t
    assert "[1, 2]" not in t                                                                      # belief-box corners are scrubbed


def test_callback_record_has_latency(tmp_path, plan):
    be = CachedVLM(MK.MockCallback(2.5), tmp_path / "c", "rw")
    new, rec = PP.callback(TASK, plan, dict(step=1), dict(why="x"), vlm=be, budget=PP.RequestBudget(4), timeout_s=300.0, adopt_step=2, spec="mock:callback")
    assert rec["status"] == "ok" and new["status"] == "ok" and rec["latency_s"] == pytest.approx(2.5) and rec["adopt_step"] == 2 and rec["cached"] is False
    # a cache hit reports the STORED original latency, not the replay's wall time
    new2, rec2 = PP.callback(TASK, plan, dict(step=1), dict(why="x"), vlm=be, budget=PP.RequestBudget(4), timeout_s=300.0, adopt_step=2, spec="mock:callback")
    assert rec2["cached"] is True and rec2["latency_s"] == pytest.approx(2.5) and rec2["request_hash"] == rec["request_hash"] and rec2["wall_s"] < 1.0      # cached: no request sent (wall_s = cache read time; 0.01 s seen under load)
    # a stored record without a latency fails closed
    f = Path(rec["raw_reply_path"])
    d = json.loads(f.read_text())
    d["response"].pop("wall_s")
    f.write_text(json.dumps(d))
    new3, rec3 = PP.callback(TASK, plan, dict(step=1), dict(why="x"), vlm=be, budget=PP.RequestBudget(4), timeout_s=300.0, adopt_step=2, spec="mock:callback")
    assert new3 is None and rec3["status"] == "error" and "latency" in " ".join(rec3["reasons"])
    # the other records of the proposer carry latency_s too
    _, rp = PP.propose(TASK, backend_spec="mock:fixture", cache_dir=str(tmp_path / "p"))
    assert "latency_s" in rp and rp["latency_s"] == 0.0


def test_callback_budget_separate_from_plan_budget(tmp_path, plan):
    plan_budget, cb_budget = PP.RequestBudget(8), PP.RequestBudget(PP.CALLBACK_BUDGET_MAX)
    assert PP.CALLBACK_BUDGET_MAX == 4
    PP.propose(TASK, backend_spec="mock:fixture", cache_dir=str(tmp_path / "p"), budget=plan_budget)
    be = CachedVLM(MK.MockCallback(1.0), tmp_path / "c", "rw")
    for i in range(4):
        new, rec = PP.callback(TASK, plan, dict(step=i), dict(why="x"), vlm=be, budget=cb_budget, adopt_step=i)
        assert rec["status"] == "ok"
    assert plan_budget.used == 1 and cb_budget.used == 4                                           # separate counters
    new, rec = PP.callback(TASK, plan, dict(step=9), dict(why="x"), vlm=be, budget=cb_budget, adopt_step=9)
    assert new is None and rec["status"] == "cap" and cb_budget.used == 4 and plan_budget.remaining == 7
