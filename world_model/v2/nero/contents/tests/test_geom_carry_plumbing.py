"""G7 (11-21): the carry phase of run_world_geo in geometry mode.  SIMULATION ONLY, CPU, offline mock only.
PYTHONPATH=. BIMANUAL_NO_NETWORK=1 BIMANUAL_PLAN_CACHE=<fresh dir> python -m pytest -q -p no:cacheprovider world_model/v2/nero/contents/tests/test_geom_carry_plumbing.py

mock:geo:oracle (plan aimed from the TRUE world, flagged) + GeoCfg.exact_readings=True (TEST-ONLY: each reading = the true value, half-width 0) on world 2, which compiles at truth with no pre-move.
The measured set is a point at the truth, so the planner's clearance rows pass and the run reaches the pre-grasp rows, grasp, weigh, Rule 1 (on check_world) and the carry.

  test_world2_exact_plumbing  exact point set, plan compiled on the set backend, pre-grasp rows ran, budgets per world, BR override None
  test_world2_reaches_carry   XFAIL today (no world reaches the carry): the carry-phase assertions
  test_exact_readings_never_in_prompts  no true number in any prompt
"""
import json
import re
from pathlib import Path

import pytest

from world_model.v2.runs.carry import geom_loop as GL
from world_model.v2.backends import base_route as BR

TASK = "box_bookcase"
_NUM = re.compile(r"-?\d+\.\d+|-?\d+e-?\d+")


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    monkeypatch.setenv("BIMANUAL_NO_NETWORK", "1")
    monkeypatch.setenv("BIMANUAL_PLAN_CACHE", str(tmp_path / "plancache"))


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    import os
    tp = tmp_path_factory.mktemp("carry")
    os.environ["BIMANUAL_NO_NETWORK"] = "1"
    os.environ["BIMANUAL_PLAN_CACHE"] = str(tp / "plancache")
    from world_model.v2.envs.table_behind import worlds as SM
    from world_model.v2.perception.carry import geom_probe as GP
    GL.EXACT_TRUTH = GP.true_box                                              # TEST-ONLY hook (the loop source never reads the truth)
    g = GL.GeoCfg(spec="mock:geo:oracle", task="box_bookcase", cache_dir=tp / "llm_cache", out_dir=tp, noise="clean", noise_seed=1002, exact_readings=True)
    rec = GL.run_world_geo(TASK, 2, SM.behind_world(TASK, 2)[1], g)
    g2 = GL.GeoCfg(spec="mock:geo:oracle", task="box_bookcase", cache_dir=tp / "llm_cache3", out_dir=tp, noise="clean", noise_seed=1003, exact_readings=True)
    rec3 = GL.run_world_geo(TASK, 3, SM.behind_world(TASK, 3)[1], g2)       # budgets are per world: a second world starts at 0
    GL.EXACT_TRUTH = None
    return tp, rec, rec3


def _floats(text):
    return [float(x) for x in _NUM.findall(text)]


def test_world2_exact_plumbing(result):
    """what runs today on world 2 with a point set at the truth: readings exact, plan COMPILED on the set backend, pre-grasp rows ran (and, today, reject), budgets per world, override restored."""
    tp, rec, rec3 = result
    assert rec["outcome"] != "error", rec["refusal"]
    assert rec["exact_readings"] is True and any("exact_readings" in a for a in rec["assumptions"])
    assert rec["proposer"]["oracle"] is True
    rd = rec["geometry"]["readings"]
    assert rd and all(x["err"] == 0 and x["guarantee"] == "proof" for x in rd)
    st = rec["geometry"]["set"]
    assert st and rec["geometry"]["set_key"]
    assert all(fd["set"][0] == fd["set"][1] for e in st["entities"] for fd in e["fields"].values() if fd.get("set"))      # the set is a point
    assert rec["refused_by"] != "compile", rec["refusal"]
    att = rec["plan"].get("rejected_attempts") or []
    if rec["plan"]["final"] is None:
        # the plan was refused on the SET backend at the pre-grasp rows (the grasp approach), never a schema / compile failure
        assert att and all(a["stage"] in ("pre_grasp_rows", "planner") for a in att), att
    assert rec["requests"]["plan"]["max"] == 8 and rec["requests"]["callback"]["max"] == 4
    assert 1 <= rec["requests"]["plan"]["used"] <= 8
    assert rec3["requests"]["plan"]["used"] <= 8 and rec3["requests"]["plan"]["log"][0]["i"] == 1       # a second world starts at 0
    assert BR._BACKEND_OVERRIDE is None and rec["backend_override_after"] is None and rec3["backend_override_after"] is None


@pytest.mark.xfail(reason="G7 finding 11-21: with a point set at the truth, worlds 2, 3, 9 (and 1) are still refused before the carry (pre_grasp_rows / planner approach_clearance); no world reaches the carry", strict=False)
def test_world2_reaches_carry(result):
    """the carry phase proper: grasp, weigh, Rule 1 on check_world, carry.  Passes once some exact-set world gets past the plan phase."""
    tp, rec, _ = result
    phase = rec["phases"]
    assert "plan_s" in phase and "run_s" in phase, (rec["outcome"], rec["refused_by"], rec["refusal"])
    run = rec["run"] or {}
    assert run
    names = [(r["phase"], r["name"]) for r in rec["rows"]]
    assert "rule1" in {p for p, _ in names} or "rule1" in json.dumps(run).lower(), names
    carry_stage = ("pre_grasp_rows", "rule1", "path_rows", "base_cmd", "cert_mismatch", "escalation_refused", "geo_remeasure_not_built")
    assert rec["outcome"] == "delivered" or rec["refused_by"] in carry_stage, (rec["outcome"], rec["refused_by"], rec["refusal"])


def test_exact_readings_never_in_prompts(result):
    """no number within 1e-4 of a true scene number in any prompt after the first, unless it is a set bound / reading / query answer shown to the model (the helper of test_run3_geo)."""
    from world_model.v2.envs.table_behind import worlds as SM
    from world_model.v2.perception.carry import geom_probe as GP
    from world_model.v2.runs.carry import box_score as BSC
    tp, rec, _ = result
    _, w = SM.behind_world(TASK, 2)
    m, d = BSC._settled(w)
    truth = []
    for n in GP.ENTITY_NAMES:
        try:
            tb = GP.true_box(m, d, n)
        except Exception:
            continue
        truth += [float(v) for v in (tb.values() if isinstance(tb, dict) else tb)]
    # robot outputs shown to the model are allowed, as in test_run3_geo: set bounds, readings, query answers.  Under exact_readings those ARE the true numbers (the point set), so this test checks
    # only that nothing ELSE (the plan oracle's aim, photos' truth) carries a true number into a prompt.
    allowed = _floats(json.dumps(rec["geometry"]["set"])) + _floats(json.dumps(rec["geometry"]["readings"])) + _floats(json.dumps(rec["queries"]))
    recs = sorted((json.loads(f.read_text()) for f in (tp / "llm_cache").glob("*.json")), key=lambda x: x["t_unix"])
    texts = [r["request"]["text"] + "\n" + (r["request"].get("system") or "") for r in recs]
    assert len(texts) >= 2
    base = set(round(x, 6) for x in _floats(texts[0]))
    leaks = []
    for t in texts:
        for x in _floats(t):
            if round(x, 6) in base:
                continue
            if any(abs(x - tv) < 1e-4 for tv in truth) and not any(abs(x - a) < 2e-4 for a in allowed):
                leaks.append(x)
    assert not leaks, leaks[:10]
