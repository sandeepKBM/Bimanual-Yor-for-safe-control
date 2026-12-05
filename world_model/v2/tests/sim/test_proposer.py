"""Proposer tests: schema validator, prompt hygiene, propose / reask with the MOCK backend (no network, no model), compile -> closed-chain plan.
SIMULATION ONLY, CPU.   PYTHONPATH=. python -m pytest -q world_model/v2/stack/tests/test_proposer.py
Compiling with build=True plans the geometry (~35 s per task the first time, then the on-disk plan cache of closed_chain)."""
import copy
import json
import os

import numpy as np
import pytest

from world_model.v2.backends.scenes import contents as SC
from world_model.v2.planners import closed_chain as CCP
from world_model.v2.proposer import compile as PC
from world_model.v2.proposer import mock as MK
from world_model.v2.proposer import propose as PP
from world_model.v2.proposer import prompt as PR
from world_model.v2.proposer import schema as S

TASKS = ("box", "tray6", "pot")


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """every test is offline."""
    monkeypatch.setenv("BIMANUAL_NO_NETWORK", "1")


def sup(task):
    return tuple(PR.task_spec(task)["supports"])


# ------------------------------------------------------------------------------------------------------------------ validator
@pytest.mark.parametrize("task", TASKS)
def test_fixture_reply_validates(task):
    tp = S.validate(MK.fixture_plan(task), task, sup(task))
    assert [s.call.skill for s in tp.steps] == ["lift", "move", "place", "release"]
    assert all(s.recoveries for s in tp.steps[:3]) and tp.steps[3].recoveries == []


def bad(task, mut):
    d = copy.deepcopy(MK.fixture_plan(task))
    mut(d)
    with pytest.raises(S.PlanRejected) as e:
        S.validate(d, task, sup(task))
    return e.value


def test_validator_rejects_every_class_of_bad_reply():
    e = bad("box", lambda d: d["steps"].__setitem__(1, dict(skill="teleport", args={}, why="x")))
    assert e.stage == "schema" and any("unknown skill 'teleport'" in r for r in e.reasons)
    assert any("extra" in r or "unknown keys" in r for r in bad("box", lambda d: d.update(notes="hi")).reasons)
    assert any("missing keys" in r for r in bad("box", lambda d: d.pop("fallback")).reasons)
    assert any("outside [0.02, 0.2]" in r for r in bad("box", lambda d: d["steps"][0]["args"].update(dz=0.5)).reasons)          # no clipping
    assert any("finite number" in r for r in bad("box", lambda d: d["steps"][0]["args"].update(dz="0.1")).reasons)
    assert any("must be release()" in r for r in bad("box", lambda d: d["steps"].pop()).reasons)
    assert any("not a support" in r for r in bad("tray6", lambda d: d["steps"][2]["args"].update(support="shelf")).reasons)
    assert any("needs at least one recovery" in r for r in bad("box", lambda d: d["recoveries"].pop("1")).reasons)
    assert any("unknown recovery skill" in r for r in bad("box", lambda d: d["recoveries"]["0"].__setitem__(0, dict(skill="dance", args={}))).reasons)
    assert any("no arguments" in r for r in bad("box", lambda d: d["recoveries"]["0"].__setitem__(0, dict(skill="hold", args=dict(t=1)))).reasons)
    assert any("must be the index of a motion step" in r for r in bad("box", lambda d: d["recoveries"].update({"3": [dict(skill="hold", args={})]})).reasons)
    assert any("1..3 recovery" in r for r in bad("box", lambda d: d.update(fallback=[])).reasons)


def test_parse_takes_last_json_and_never_repairs():
    d = MK.fixture_plan("box")
    assert S.parse_reply("thinking {\"a\": 1} then final:\n```json\n" + json.dumps(d) + "\n```") == d
    for t in ("", "   ", "no json here"):
        with pytest.raises(S.PlanRejected) as e:
            S.parse_reply(t)
        assert e.value.stage == "parse"
    with pytest.raises(S.PlanRejected) as e:                                  # cut reply: no inner dict is returned
        S.parse_reply('{"total_mass_kg": 1.2, "parts": {"cup": {"m": [1, 2]}}, "p_cover": ')
    assert e.value.stage == "parse" and "cut at the token cap" in e.value.reasons[0]
    with pytest.raises(S.PlanRejected):                                       # truncated reply: only an inner fragment decodes; it cannot pass the schema
        S.validate_reply("{\"belief\": {\"contents_kg\": [0, 5]}, \"steps\": [ lift", "box")


# ------------------------------------------------------------------------------------------------------------------ prompt
def test_prompt_has_no_hidden_truth():
    w = SC.BoxWorld(contents_kg=3.1234, contents_xy=(0.0123, -0.0456))
    txt = PR.SYSTEM + PR.user_prompt("box", world=w)
    for needle in ("3.1234", "0.0123", "-0.0456", "contents_mu"):
        assert needle not in txt
    tw = SC.TrayWorld(n_cups=6, fills_kg=[0.0777] * 6)
    assert "0.0777" not in PR.user_prompt("tray6", world=tw)
    assert "(0.5, 5.0)" not in txt and "0.5, 5.0" not in txt                      # the prior box is not shown
    f = PR.scene_facts("box")
    assert f["task"]["goal_xy"] == [0.18, -0.22] and f["task"]["goal_support"] == "shelf"
    assert {x["name"]: x for x in f["robot"]["limits"]}["arm_payload_kg_per_arm"]["value"] == 3.0          # 11-20 (A1b): the robot text is the robot card; limits are {name, value, unit, tag, src}
    assert "teleport" not in txt and set(f["vocabulary"]["recoveries"]) == set(S.RECOVERY_SKILLS)
    assert PR.user_prompt("pot") == PR.user_prompt("pot")                          # deterministic (cache replay)


# ------------------------------------------------------------------------------------------------------------------ propose / reask (mock backend)
def test_propose_writes_cache_then_replays_offline(tmp_path):
    cache = tmp_path / "c"
    plan, rec = PP.propose("box", backend_spec="mock:fixture", cache_dir=cache)
    assert plan["status"] == "ok" and rec["status"] == "ok" and rec["cached"] is False
    assert rec["model"] == "scripted" and rec["spec"] == "mock:fixture" and rec["request_hash"] and os.path.exists(rec["raw_reply_path"])
    assert rec["caveats"] and rec["reasoning"] is not None and rec["plan_id"] == plan["plan_id"]
    saved = json.load(open(rec["raw_reply_path"]))
    assert "TASK_ID: box" in saved["request"]["text"] and saved["request"]["system"]
    plan2, rec2 = PP.propose("box", backend_spec="mock:fixture", cache_dir=cache, offline=True)       # replay
    assert rec2["cached"] is True and plan2 == plan and rec2["request_hash"] == rec["request_hash"]
    with pytest.raises(PP.ProposerCacheMiss):                                                         # a miss offline fails loudly
        PP.propose("pot", backend_spec="mock:fixture", cache_dir=cache, offline=True)


def test_offline_real_spec_never_builds_a_network_backend(tmp_path, monkeypatch):
    import world_model.v2.proposer.pan.llm as LLM
    monkeypatch.setattr(LLM, "make", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network backend built")))
    with pytest.raises(PP.ProposerCacheMiss):
        PP.propose("box", backend_spec="codex:gpt-5.6-sol:high", cache_dir=tmp_path / "c", offline=True)
    with pytest.raises(PP.ProposerCacheMiss):                                                         # env BIMANUAL_NO_NETWORK=1 (autouse) does the same without offline=
        PP.propose("box", backend_spec="codex:gpt-5.6-sol:high", cache_dir=tmp_path / "c")
    # a recorded codex reply replays: write it through a mock-made CachedVLM entry keyed like the real one
    from world_model.v2.proposer.house.lang.backend import CachedVLM
    be = PP.make_backend("codex:gpt-5.6-sol:high", tmp_path / "c2", offline=True)
    assert isinstance(be, CachedVLM) and be.mode == "ro" and be.inner.model == "gpt-5.6-sol"


def test_bad_replies_are_plan_rejected_not_repaired(tmp_path):
    p, rec = PP.propose("box", backend_spec="mock:malformed", cache_dir=tmp_path / "m")
    assert p["status"] == "plan_rejected" and p["stage"] in ("parse", "schema") and rec["status"] == "plan_rejected" and rec["reply_head"]
    p, rec = PP.propose("box", backend_spec="mock:unknown_skill", cache_dir=tmp_path / "u")
    assert p["status"] == "plan_rejected" and p["stage"] == "schema" and any("teleport" in r for r in p["reasons"])
    assert rec["reasons"] == p["reasons"]


@pytest.fixture(scope="module", params=("box", "pot"))          # 11-21: tray6 is not built here - its default hold refuses (claw-vs-mug 5 mm); see test_compile_tray_default_refusal
def compiled(request):
    task = request.param
    plan = dict(MK.fixture_plan(task), status="ok", task=task)
    return task, PC.compile_plan(plan, task)


def test_compile_fixture_matches_default_path_and_reaches_goal(compiled):
    task, cp = compiled
    assert cp.names == ["s0_lift", "s1_move", "s2_place"] and cp.wp.backups == ("set_down",) * 3 and cp.fallback == ("let_go",)
    assert cp.goal["miss_m"] < 1e-9 and cp.goal["end_support"] == cp.goal["goal_support"]
    g = CCP.geometry_for(CCP._nominal_inputs(task, cp.wp))
    g0 = CCP.geometry_for(CCP._nominal_inputs(task))                                      # the default plan
    assert list(g.bounds) == cp.names and np.abs(g.nodes - g0.nodes).max() < 1e-9 and abs(g.info["dy"] - g0.info["dy"]) < 1e-12
    for s in CCP.SIDES:
        assert g.fk_pos[s].max() < 1e-6 and g.margin[s].min() > 0.0
    w = CCP._nominal_inputs(task).world
    assert np.allclose(w.obj_xy[0] + g.offs[-1][0], cp.goal["goal_xy"][0]) and np.allclose(w.obj_xy[1] + g.offs[-1][1], cp.goal["goal_xy"][1])
    plan = CCP.plan_for(CCP._nominal_inputs(task, cp.wp), 0.5)                              # timing built for every segment, named after the steps
    assert list(plan.pieces) == cp.names and all(plan.pieces[n].T > 0 for n in cp.names)
    j = CCP.ClosedChainPlanner().plan(None, CCP.SkillCall("carry_task", dict(task=task, a_plan=0.5)), None, inputs=CCP._nominal_inputs(task, cp.wp))
    assert [s.mode for s in j.segments] == cp.names + ["release"]
    assert j.segments[2].meta["backup_phases"][1] == ("retrace", ("s2_place", "s1_move", "s0_lift")) and j.segments[3].meta["backup_phases"] is None
    j0 = CCP.ClosedChainPlanner().plan(None, CCP.SkillCall("carry_task", dict(task=task, a_plan=0.5)), None, inputs=CCP._nominal_inputs(task))
    assert [s.mode for s in j0.segments] == list(CCP.SEGS) and j0.segments[2].meta["backup_phases"][1] == ("retrace", ("place", "carry", "lift"))   # default unchanged


def test_compile_tray_default_refusal():
    """11-21: compiling (build=True) the tray6 fixture plan hits the nominal tray's default hold, which refuses (claw-vs-mug 5 mm): PlanRejected at the planner stage carrying the cup evidence."""
    plan = dict(MK.fixture_plan("tray6"), status="ok", task="tray6")
    with pytest.raises(S.PlanRejected) as e:
        PC.compile_plan(plan, "tray6")
    assert e.value.stage == "planner" and "grasp_unreachable" in " ".join(e.value.reasons)
    ev = json.loads(next(r for r in e.value.reasons if r.startswith("evidence="))[len("evidence="):])
    assert ev["category"] == "cup" and any("cup" in g for g in ev["pair"]) and ev["clear_best_m"] < 0.005


def test_compiled_plan_roundtrips_json(compiled):
    task, cp = compiled
    cp2 = PC.CompiledPlan.from_json(json.loads(json.dumps(cp.to_json())))
    assert cp2.wp == cp.wp and cp2.belief == cp.belief and cp2.fallback == cp.fallback and hash(cp2.wp) == hash(cp.wp)


def test_compile_rejections_name_the_reason():
    def comp(task, mut):
        d = dict(MK.fixture_plan(task), status="ok", task=task)
        mut(d)
        with pytest.raises(S.PlanRejected) as e:
            PC.compile_plan(d, task, build=False)
        assert e.value.stage == "compile"
        return e.value.reasons

    assert any("tolerance" in r for r in comp("tray6", lambda d: d["steps"][1]["args"].update(dx=-0.25)))                  # ends 15 cm past the goal

    def drag(d):                                                                                                           # slides along the counter without lifting
        d["steps"] = [dict(skill="move", args=dict(dx=-0.1, dy=0.0, dz=0.0), why="slide"), d["steps"][2], d["steps"][3]]
        d["recoveries"] = {"0": [dict(skill="hold", args={})], "1": [dict(skill="hold", args={})]}
    assert any("no dragging" in r for r in comp("tray6", drag))

    def below(d):
        d["steps"][1]["args"].update(dx=0.0, dz=-0.03)                                                                      # lift 5 cm, then down 3 cm, then place: fine ...
        d["steps"][0]["args"].update(dz=0.02)                                                                               # ... but 2 cm lift then -3 cm goes below the start support
    assert any("below it" in r for r in comp("tray6", below))
    assert any("not over the support" in r for r in comp("tray6", lambda d: d["steps"][1]["args"].update(dy=0.25, dx=-0.1)))   # centre off the counter
    assert any("task goal is on 'shelf'" in r for r in comp("box", lambda d: d["steps"][2]["args"].update(support="counter")))


def test_planner_refusal_is_plan_rejected_with_reason():
    d = dict(MK.fixture_plan("box"), status="ok", task="box")
    d["steps"][0]["args"]["dz"] = 0.17                                                              # underside 2 cm above the shelf top: less than the planner's 3 cm clearance
    with pytest.raises(S.PlanRejected) as e:
        PC.compile_plan(d, "box")
    assert e.value.stage == "planner" and any("collides" in r or "unreachable" in r or "reason=" in r for r in e.value.reasons)


# ------------------------------------------------------------------------------------------------------------------ schema v2 (11-09)
BEHIND = ("tray6_behind", "box_behind")
ALL_V2 = TASKS + BEHIND


def sup2(task):
    return tuple(PR.task_spec(task)["supports"])


def bad2(task, mut, plan=None):
    d = copy.deepcopy(plan if plan is not None else MK.fixture_plan(task))
    mut(d)
    with pytest.raises(S.PlanRejected) as e:
        S.validate(d, task, sup2(task))
    assert e.value.stage == "schema"
    return e.value.reasons


@pytest.mark.parametrize("task", ALL_V2)
def test_v2_fixture_validates(task):
    d = MK.fixture_plan(task)
    assert set(d) == set(S.V2_KEYS) and "belief" not in d
    tp = S.validate(d, task, sup2(task))
    assert tp.schema == "v2" and tp.belief == {} and tp.probes == ["weigh"]
    assert [p["id"] for p in tp.phenomena if "measure" in p["handle"]] == ["PH1"]
    td = tp.to_dict()
    assert set(td) == {"status", "task", "phenomena", "probes", "steps", "recoveries", "fallback"}
    assert S.reply_of(dict(td, plan_id="x")) == dict({k: td[k] for k in S.V2_KEYS}, probes=[{"skill": q} for q in td["probes"]])      # reply format: probes are objects (round trip fixed 11-09)
    skills = [s.call.skill for s in tp.steps]
    assert skills == (["lift", "base_move", "place", "release"] if task in BEHIND else ["lift", "move", "place", "release"])


def test_v2_every_bad_reply_class_is_rejected_with_its_reason():
    t = "tray6"
    assert any("belief: not part of this format" in r for r in bad2(t, lambda d: d.update(belief=dict(fill_total_kg=[0, 1]))))
    assert any("covers: not part of this format" in r for r in bad2(t, lambda d: d["recoveries"]["0"][0].update(covers=dict(x=[1, 2]))))
    assert any("unknown phenomenon 'PH9'" in r for r in bad2(t, lambda d: d["phenomena"][0].update(id="PH9")))
    assert any("duplicate phenomenon 'PH1'" in r for r in bad2(t, lambda d: d["phenomena"].append(copy.deepcopy(d["phenomena"][0]))))
    assert any("does not measure 'PH2'" in r for r in bad2(t, lambda d: d["phenomena"][1].update(handle=dict(measure="weigh"))))
    assert any("unknown skill 'tap'" in r for r in bad2(t, lambda d: d["phenomena"][0].update(handle=dict(measure="tap"))))
    assert any("not built" in r for r in bad2(t, lambda d: d["phenomena"][1].update(handle=dict(measure="hold_moment"))))
    assert any("no phenomenon names it" in r for r in bad2(t, lambda d: d["phenomena"][0].update(handle=dict(unmeasurable="skip"))))            # probe without a handle
    assert any("is not in probes" in r for r in bad2(t, lambda d: d.update(probes=[])))                                                       # handle without a probe
    assert any("listed twice" in r for r in bad2(t, lambda d: d["probes"].append(dict(skill="weigh"))))
    assert any("not a built measuring skill" in r for r in bad2(t, lambda d: d["probes"].append(dict(skill="shake_listen"))))
    assert any("exactly one of" in r for r in bad2(t, lambda d: d["phenomena"][0].update(handle=dict(measure="weigh", unmeasurable="x"))))
    assert any("missing keys" in r for r in bad2(t, lambda d: d.pop("probes")))
    assert any("unknown keys" in r for r in bad2(t, lambda d: d["phenomena"][0].update(mass_kg=3)))
    assert any("a number (3.2)" in r for r in bad2(t, lambda d: d["phenomena"][0].update(handle=dict(unmeasurable=3.2))))
    assert any("numbers are allowed only in step args" in r for r in bad2(t, lambda d: d["fallback"][0].update(args=dict(t=1))))
    assert any("missing keys ['name']" in r for r in bad2(t, lambda d: d["phenomena"].append(dict(id="NEW", why="w", handle=dict(unmeasurable="u")))))
    assert any("name" in r and "unknown keys" in r for r in bad2(t, lambda d: d["phenomena"][0].update(name="x")))                          # name only on NEW
    assert any("must be a non-empty string" in r for r in bad2(t, lambda d: d["phenomena"][0].update(why="x" * 401)))
    assert any("unknown skill 'teleport'" in r for r in bad2(t, lambda d: d["steps"].__setitem__(1, dict(skill="teleport", args={}, why="x"))))     # step rules unchanged
    assert any("needs at least one recovery" in r for r in bad2(t, lambda d: d["recoveries"].pop("1")))


def test_v2_new_phenomenon_is_accepted_and_recorded():
    d = MK.fixture_plan_v2("box", "new_phenomenon")
    tp = S.validate(d, "box", sup2("box"))
    new = [p for p in tp.phenomena if p["id"] == "NEW"]
    assert len(new) == 1 and new[0]["name"] == "contents shift" and "unmeasurable" in new[0]["handle"]
    # omitted PH1 and no probe is a valid reply (PH1 then sits on its fallback)
    tp = S.validate(MK.fixture_plan_v2("box", "omit_ph1"), "box", sup2("box"))
    assert tp.probes == [] and all(p["id"] != "PH1" for p in tp.phenomena)
    # 'unmeasurable' for a phenomenon that has a built skill is accepted and recorded
    d = MK.fixture_plan("box")
    d["phenomena"][0]["handle"] = dict(unmeasurable="I do not trust it")
    d["probes"] = []
    assert S.validate(d, "box", sup2("box")).phenomena[0]["handle"] == dict(unmeasurable="I do not trust it")


@pytest.mark.parametrize("kind,frag", [("wrong_skill", "does not measure any of depends_on ['PH2']"), ("numeric", "belief: not part of this format")])
def test_v2_mock_variants_through_propose(tmp_path, kind, frag):
    p, rec = PP.propose("box", backend_spec=f"mock:{kind}", cache_dir=tmp_path / kind)
    assert p["status"] == "plan_rejected" and p["stage"] == "schema" and any(frag in r for r in p["reasons"]) and rec["status"] == "plan_rejected"


def test_v2_mock_variants_that_validate(tmp_path):
    for kind in ("fixture", "omit_ph1", "new_phenomenon"):
        p, rec = PP.propose("pot", backend_spec=f"mock:{kind}", cache_dir=tmp_path / kind)
        assert p["status"] == "ok" and "phenomena" in p and "belief" not in p and p["probes"] == ([] if kind == "omit_ph1" else ["weigh"])
    p, _ = PP.propose("pot", backend_spec="mock:malformed", cache_dir=tmp_path / "m")
    assert p["status"] == "plan_rejected" and p["stage"] in ("parse", "schema")


def test_v2_prompt_has_no_contents_prior_no_sanity_range_no_truth():
    from world_model.v2.core import tasks as TK
    for task in ALL_V2:
        txt = PR.system() + PR.user_prompt(task)
        assert PR.SYSTEM == PR.system() and "belief" not in txt.lower() and "sanity" not in txt.lower() and "hidden_parameters" not in txt and "prior" not in txt.lower()
        assert "covers" in txt and "Recoveries take no" in txt                                  # the rule that forbids covers is the only mention
        f = PR.scene_facts(task)
        assert "hidden_parameters" not in f and f["phenomena"] and [c["id"] for c in f["measuring_skills"]] == ["weigh"]
        lo, hi = TK.prior_box(task)                                                             # the task's contents prior box: its numbers appear in no field of the facts
        assert f"[{lo}, {hi}]" not in txt and f"({lo}, {hi})" not in txt
        assert PR.user_prompt(task) == PR.user_prompt(task)                                     # deterministic
    w = SC.BoxWorld(contents_kg=3.1234, contents_xy=(0.0123, -0.0456))
    t = PR.SYSTEM + PR.user_prompt("box", world=w)
    for needle in ("3.1234", "0.0123", "-0.0456", "contents_mu"):
        assert needle not in t
    assert "0.5, 5.0" not in t and "(0.0, 20.0)" not in t and "20.0" not in PR.user_prompt("box")


def test_v2_behind_prompt_keeps_base_move_and_scene_facts():
    """USER 11-17 "codex should make plans, not your clues": the behind prompts are goal-only (no known-good route, no turning hint); the route
    vocabulary states the real format (line / turn)."""
    for task in BEHIND:
        txt = PR.user_prompt(task)
        f = PR.scene_facts(task)
        v = json.dumps(f["vocabulary"])
        assert "base_move" in v and '\\"line\\"' in v and '\\"turn\\"' in v and "line_m" not in v and f["phenomena"]
        assert "Known-good" not in txt and "Turning in place" not in txt and "routes_known_good" not in json.dumps(f["task"]["base"])
    assert "base_move" not in json.dumps(PR.scene_facts("tray6")["vocabulary"])


def test_v2_reask_prompt_is_built_and_rejection_prompt_uses_v2_keys(tmp_path):
    plan, _ = PP.propose("box", backend_spec="mock:fixture", cache_dir=tmp_path / "c")
    assert PR.REASK_MARK in PR.reask_prompt("box", plan, dict(trigger="T2", readings=[]))          # build step 6 (11-09); full tests in test_coverage.py
    txt = PR.rejection_prompt("box", [dict(plan=plan, reply="r", stage="planner", reasons=["x"])])
    assert '"failure_modes"' in txt and '"belief"' not in txt and "REJECTION 1: stage=planner" in txt


def test_v2_compile_accepts_a_v2_plan_dict():
    plan = dict(MK.fixture_plan("tray6"), status="ok", task="tray6")
    cp = PC.compile_plan(plan, "tray6", build=False)
    assert cp.names == ["s0_lift", "s1_move", "s2_place"] and cp.belief == {}


def test_system_prompt_unchanged_for_non_grasp_tasks():
    """11-20 B2: the phenomena system prompt (SYSTEM_V3_PHENOMENA, prompt_version "v3") is byte-identical to e583b72's SYSTEM (cached replies / replay keys of the old runs stay valid).
    11-22 (failure_modes, wave 1): the current PR.SYSTEM / PR.system(task) is SYSTEM_V3 (prompt_version "v3fm", asks for failure_modes); the grasp task differs."""
    import hashlib
    SHA = "d77689d8c1c4702f9c8cd358321a0c81b547bdf433d25a17919752a12e27d916"       # sha256 of prompt.SYSTEM at e583b72 (3180 chars)
    assert hashlib.sha256(PR.SYSTEM_V3_PHENOMENA.encode()).hexdigest() == SHA
    assert PR.SYSTEM == PR.SYSTEM_V3 != PR.SYSTEM_V3_PHENOMENA and '"failure_modes"' in PR.SYSTEM and PR.PROMPT_VERSION == "v3fm"
    for t in S.TASKS:
        if t not in S.GRASP_TASKS:
            assert PR.system(t) == PR.SYSTEM_V3, t
    assert all(PR.system(t) != PR.SYSTEM for t in S.GRASP_TASKS)


def test_grasp_step_schema():
    """11-20 B2: the grasp task starts with grasp (optionally after one base_move(arms)); every other task rejects a grasp step and the `arms` argument."""
    BK = "box_bookcase"
    sup = ("counter", "bookcase_l1")
    base = MK.fixture_plan_v2(BK)
    assert [s["skill"] for s in base["steps"]][:2] == ["grasp", "lift"]
    assert S.validate(base, BK, sup).steps[0].call.args == dict(side="same", roll_deg=None, pitch_deg=0.0)
    pre = MK.fixture_plan_v2(BK, "pregrasp")
    tp = S.validate(pre, BK, sup)
    assert [s.call.skill for s in tp.steps][:3] == ["base_move", "grasp", "lift"] and tp.steps[0].call.args["arms"] == "pregrasp"
    assert MK.MockProposer("pregrasp").kind == "pregrasp"

    def bad(mut, frag):
        d = copy.deepcopy(base)
        mut(d)
        with pytest.raises(S.PlanRejected) as e:
            S.validate(d, BK, sup)
        assert any(frag in r for r in e.value.reasons), (frag, e.value.reasons)

    bad(lambda d: d["steps"].pop(0), "exactly one grasp")                                                                   # no grasp
    bad(lambda d: (d["steps"].insert(1, dict(d["steps"][0])), d["recoveries"].update({"6": [dict(skill="hold", args={})]})), "exactly one grasp")
    bad(lambda d: d["steps"][0]["args"].update(side="left"), "side")
    bad(lambda d: d["steps"][0]["args"].update(roll_deg=90), "roll_deg")
    bad(lambda d: d["steps"][0]["args"].update(pitch_deg=10.5), "pitch_deg")
    bad(lambda d: d["steps"][0]["args"].update(pitch_deg=True), "pitch_deg")
    bad(lambda d: d["steps"][0]["args"].pop("roll_deg"), "missing keys")
    bad(lambda d: d["steps"][2].update(skill="grasp", args=dict(side="same", roll_deg=0, pitch_deg=0.0)), "exactly one grasp")   # a second grasp in the carry part
    bad(lambda d: d["steps"][1]["args"].update(arms="tucked"), "unknown keys")                                              # arms on a non-base_move step
    d = copy.deepcopy(pre)
    d["steps"][0]["args"].pop("arms")
    with pytest.raises(S.PlanRejected) as e:
        S.validate(d, BK, sup)
    assert any("needs the argument arms" in r for r in e.value.reasons)
    d = copy.deepcopy(pre)
    d["steps"][0]["args"]["arms"] = "folded"
    with pytest.raises(S.PlanRejected) as e:
        S.validate(d, BK, sup)
    assert any("arms" in r for r in e.value.reasons)
    d = copy.deepcopy(pre)
    d["steps"][3]["args"]["arms"] = "tucked"                                                                                   # the carry base_move takes no arms
    with pytest.raises(S.PlanRejected) as e:
        S.validate(d, BK, sup)
    assert any("arms is an argument" in r for r in e.value.reasons)
    # a second pre-grasp-style base_move after the grasp counts against "at most one base_move after the grasp"
    d = copy.deepcopy(base)
    d["steps"].insert(3, dict(skill="base_move", args=dict(route=[dict(line=0.1)]), why="x"))
    d["recoveries"] = {str(i): [dict(skill="hold", args={})] for i in range(7)}
    with pytest.raises(S.PlanRejected) as e:
        S.validate(d, BK, sup)
    assert any("at most one base_move" in r for r in e.value.reasons)
    # non-grasp tasks reject the grasp step and keep their schema
    for task in ("box", "tray6_behind", "box_behind"):
        d = MK.fixture_plan_v2(task)
        d["steps"].insert(0, dict(skill="grasp", args=dict(side="same", roll_deg=None, pitch_deg=0.0), why="x"))
        d["recoveries"] = {str(i): [dict(skill="hold", args={})] for i in range(len(d["steps"]))}
        with pytest.raises(S.PlanRejected) as e:
            S.validate(d, task, sup2(task))
        assert any("unknown skill 'grasp'" in r for r in e.value.reasons), task
        assert "grasp" not in S.step_skills(task) and "arms" not in S.vocabulary(None, base=True)["steps"]["base_move"]
        with pytest.raises(ValueError):
            MK.fixture_plan_v2(task, "pregrasp")
    assert "grasp" in S.step_skills(BK) and S.vocabulary(None, base=True, grasp=True)["steps"]["grasp"]["pitch_deg"] == S.GRASP_PITCH_DEG
    assert "grasp" in S.motion_skills(BK) and "grasp" not in S.motion_skills("box_behind")
