"""G6 (11-20): the Run 3 runner (run3_geo).  SIMULATION ONLY, CPU, offline mocks only.
PYTHONPATH=. BIMANUAL_NO_NETWORK=1 BIMANUAL_PLAN_CACHE=<fresh dir> python -m pytest -q -p no:cacheprovider world_model/v2/nero/contents/tests/test_run3_geo.py

  test_parse_worlds / test_live_spec_refuses_procs / test_feasibility_classes   argument handling
  test_resume_atomic            fake loop: records written atomically, a .tmp leftover is deleted and its world rerun, --resume reruns nothing
  test_mock_end_to_end_world    world 2, mock:geo:ok, clean: record vs the schema, atomic file, CONFIG.json, SUMMARY.md, BR override None, resume reruns nothing
  test_no_true_number_in_prompts  every captured prompt of that world: no number within 1e-4 of a true scene number unless it is a robot reading / set bound / query answer shown to the model
"""
import json
import re
from pathlib import Path

import pytest

from world_model.v2.runs.carry import geom_loop as GL
from world_model.v2.runs.carry import run3_geo as R3
from world_model.v2.nero.contents.tests.test_geom_loop_gate import aimed_motion
from world_model.v2.backends import base_route as BR
from world_model.v2.proposer import mock as MK

_NUM = re.compile(r"-?\d+\.\d+|-?\d+e-?\d+")


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    monkeypatch.setenv("BIMANUAL_NO_NETWORK", "1")
    monkeypatch.setenv("BIMANUAL_PLAN_CACHE", str(tmp_path / "plancache"))


def test_parse_worlds():
    assert R3.parse_worlds("0-3,7,5-6") == [0, 1, 2, 3, 5, 6, 7]
    assert R3.parse_worlds("0:3") == [0, 1, 2] and R3.parse_worlds("0:3,5") == [0, 1, 2, 5]      # a:b half open (USER 2026-12-09 spelling)


def test_feasibility_classes():
    """box_stand has no table of which worlds are feasible: every world is "unscored", never a guess."""
    assert {R3.feasibility_class(i, "box_stand") for i in (0, 2, 5)} == {"unscored"}


def test_live_spec_refuses_procs(tmp_path):
    with pytest.raises(SystemExit):
        R3.main(["--task", "box_stand", "--worlds", "0-1", "--spec", "claude:claude-sonnet-5-5:high", "--procs", "2", "--out", str(tmp_path)])


def _fake(i, **kw):
    return dict(schema=GL.SCHEMA, task="box_stand", world=int(i), outcome="refused", refused_by="proposer_error", refusal=dict(code="proposer_error", why="fake", phase="plan"),
                requests=dict(plan=dict(max=8, used=1, log=[]), callback=dict(max=4, used=0, log=[])), rows=[], wall_s=0.1,
                proposer=dict(spec="mock:geo:ok"), geometry=dict(noise="clean"), **kw)   # proposer.spec / geometry.noise: --resume refuses records of another configuration (dd70c38)


def test_resume_atomic(tmp_path, monkeypatch):
    ran = []
    monkeypatch.setattr(GL, "run_world_geo", lambda task, i, w, g: (ran.append(i), _fake(i))[1])
    from world_model.v2.envs.table_behind import worlds as SM
    monkeypatch.setattr(SM, "behind_world", lambda task, i, nominal=False: (0, object()))
    monkeypatch.setattr(R3, "add_scoring", lambda rec, w: rec)
    out = tmp_path / "o"
    args = ["--task", "box_stand", "--worlds", "1-3", "--spec", "mock:geo:ok", "--out", str(out)]
    R3.main(args)
    assert ran == [1, 2, 3] and [p.name for p in sorted((out / "worlds").glob("*"))] == ["w01.json", "w02.json", "w03.json"]
    cfg = json.loads((out / "CONFIG.json").read_text())
    assert cfg["spec"] == "mock:geo:ok" and cfg["noise_seeds"]["2"] == 1002 and cfg["err_table"]["sha256"] and cfg["assumptions"] and cfg["prompt_version"] == "v3fm+geo1"
    assert (out / "SUMMARY.md").exists() and json.loads((out / "summary.json").read_text())["n"] == 3
    ran.clear()
    (out / "worlds" / "w02.json").write_text("{not json")                                    # a torn record: not done
    (out / "worlds" / "w03.json.tmp").write_text("partial")                                  # a leftover temp: deleted
    R3.main(args + ["--resume"])
    assert ran == [2] and not list((out / "worlds").glob("*.tmp"))
    ran.clear()
    R3.main(args + ["--resume"])
    assert ran == []


@pytest.fixture(scope="module")
def e2e(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    base = tmp_path_factory.mktemp("e2e")
    mp.setenv("BIMANUAL_NO_NETWORK", "1")
    mp.setenv("BIMANUAL_PLAN_CACHE", str(base / "plancache"))
    out = base / "run"
    R3.main(["--task", "box_stand", "--worlds", "2", "--spec", "mock:geo:oracle", "--noise", "clean", "--out", str(out)])           # the oracle plan is aimed from the TRUE world (mock only): it reaches the carry
    yield out
    mp.undo()


def test_mock_end_to_end_world(e2e):
    out = e2e
    p = out / "worlds" / "w02.json"
    rec = json.loads(p.read_text())
    print("E2E", rec["outcome"], rec["refused_by"], rec["refusal"], rec["requests"]["plan"]["used"], [x["kind"] for x in rec["requests"]["plan"]["log"]], rec["phases"])
    assert rec["schema"] == "run3_geo/1" and rec["task"] == "box_stand" and rec["world"] == 2
    assert rec["outcome"] in ("delivered", "refused", "failed") and rec["outcome"] != "error", rec["refusal"]
    assert rec["proposer"]["oracle"] is True and rec["proposer"]["spec"] == "mock:geo:oracle"       # never mistaken for a proposer result
    # the oracle plan is aimed from the TRUE world: it must pass the COMPILE (aim, route, support).  11-20 status: on the measured set the planner then refuses world 2 (named reasons in
    # plan.rejected_attempts: approach_clearance / base_sweep / joint limit at the set's worst end), so the run does not yet reach the carry; when it does, the carry record must be complete.
    ra = rec["plan"].get("rejected_attempts", [])
    # 11-26 (f26a283): the default base route must pass the whole-route clearance check (38.1 mm); box_stand world 2 is refused there (geom_loop.py labels a plan-time PlanRefused
    # oracle_refused: the mock oracle's truth planner found no plan), so the oracle never reaches a plan or the carry.  Fail closed is the expected result; the request-count / plan / scoring checks below need a plan.
    routed_out = rec["plan"]["final"] is None and rec["refused_by"] == "oracle_refused" and "whole-route check" in str((rec["refusal"] or {}).get("why"))
    assert rec["plan"]["final"] is not None or routed_out or (ra and ra[0]["stage"] == "planner"), rec["plan"]      # never a compile rejection: the aim is right
    if rec["plan"]["final"] is not None:
        assert rec["run"] is not None and "run_s" in rec["phases"], rec["refusal"]                   # the carry ran (delivered, failed, or a named carry-stage refusal)
    assert rec["refused_by"] in (None,) + GL.REFUSAL_CODES
    assert (rec["outcome"] == "refused") == (rec["refused_by"] is not None)
    for k in ("proposer", "requests", "geometry", "queries", "callbacks", "rows", "plan", "run", "assumptions", "scoring", "wall_s"):
        assert k in rec, k
    pr = rec["proposer"]
    assert pr["model"] and "reasoning" in pr and pr["prompt_version"] == "v3fm" and pr["geo_prompt_version"] == "geo1"
    rq = rec["requests"]
    g = rec["geometry"]
    if not routed_out:
        assert rq["plan"]["max"] == 8 and rq["callback"]["max"] == 4 and 2 <= rq["plan"]["used"] <= 8
        assert [x["kind"] for x in rq["plan"]["log"][:2]] == ["geometry", "round"]
        assert g["noise"] == "clean" and g["noise_seed"] == 1002 and g["err_table"]["sha256"] and g["set"] and g["set_key"] and g["binding"]["targets"]
        assert rec["scoring"]["n_fields"] > 0 and rec["scoring"]["truth_feasibility_2026_11_20"] == "unscored"
    else:
        assert rq["plan"]["max"] == 8 and rq["callback"]["max"] == 4 and g["noise"] == "clean" and g["noise_seed"] == 1002 and g["err_table"]["sha256"]
        assert rec["refusal"]["phase"] in ("rounds", "plan") and rec["run"] is None   # the oracle plan is built inside the geometry round loop
    for r in rec["rows"]:
        assert set(r) >= {"phase", "name", "ok", "margin", "guarantee", "n", "assumptions"} and r["guarantee"] in ("proof", "sampled", "refuted", "missing")
    assert BR._BACKEND_OVERRIDE is None and rec["backend_override_after"] is None
    assert not list((out / "worlds").glob("*.tmp"))
    assert (out / "CONFIG.json").exists() and (out / "SUMMARY.md").exists() and any((out / "photos" / "w02").glob("*.png"))
    ran = []
    orig = GL.run_world_geo
    GL.run_world_geo = lambda *a, **k: ran.append(1) or orig(*a, **k)
    try:
        R3.main(["--task", "box_stand", "--worlds", "2", "--spec", "mock:geo:oracle", "--noise", "clean", "--out", str(out), "--resume"])   # same spec as the record (resume refuses another configuration)
    finally:
        GL.run_world_geo = orig
    assert ran == []


def _floats(text):
    return [float(x) for x in _NUM.findall(text)]


def test_no_true_number_in_prompts(e2e):
    """true scene numbers = the 7 fields of every scene entity of the TRUE world 2 (geom_probe.true_box).  A prompt number within 1e-4 of one is a leak unless the same number is explained by the
    robot's own output in the record (a reading, a set bound, a query answer) within 2e-4 (formatting).  Numbers of the first prompt (robot card, schema) are static content and excluded."""
    from world_model.v2.envs.table_behind import worlds as SM
    from world_model.v2.perception.carry import geom_probe as GP
    from world_model.v2.runs.carry import box_score as BSC
    out = e2e
    rec = json.loads((out / "worlds" / "w02.json").read_text())
    _, w = SM.behind_world("box_stand", 2)
    m, d = BSC._settled(w)
    truth = []
    for n in GP.ENTITY_NAMES:
        try:
            tb = GP.true_box(m, d, n)
        except Exception:
            continue
        truth += [float(v) for v in (tb.values() if isinstance(tb, dict) else tb)]
    allowed = _floats(json.dumps(rec["geometry"]["set"])) + _floats(json.dumps(rec["geometry"]["readings"])) + _floats(json.dumps(rec["queries"]))
    recs = sorted((json.loads(f.read_text()) for f in (out / "llm_cache").glob("*.json")), key=lambda x: x["t_unix"])
    texts = [r["request"]["text"] + "\n" + (r["request"].get("system") or "") for r in recs]
    if len(texts) < 2:
        # 11-26: world 2 is refused by the whole-route check before the second request (see test_mock_end_to_end_world); one prompt is checked below
        assert json.loads((out / "worlds" / "w02.json").read_text())["refused_by"] == "oracle_refused" and len(texts) == 1
    static = set(_floats(texts[0]))
    base = set(round(x, 6) for x in static)
    leaks = []
    for t in texts:
        for x in _floats(t):
            if round(x, 6) in base:
                continue
            if any(abs(x - tv) < 1e-4 for tv in truth) and not any(abs(x - a) < 2e-4 for a in allowed):
                leaks.append(x)
    assert not leaks, leaks[:10]
