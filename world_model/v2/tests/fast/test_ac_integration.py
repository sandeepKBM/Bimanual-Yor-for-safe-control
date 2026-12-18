"""Actor-critic integration (2026-12-15): the four branches (typed record, renders / tools, critic, evaluation runner) wired together.  No physics, no network: the actor is a scripted backend, the
critic a `mock:critic:*` spec, the checkers a scripted `geo_check` that raises the REAL exceptions (schema.PlanRejected caused by core.types.PlanRefused with a server `refused_info`), so the failure
record is the real backends/failure_record.py output (no stand-in).  The renders and the reach map are replaced by recorders (the real ones are in tests/sim/test_ac_integration.py).

  one `feedback` setting (text | typed | typed_images | critic), GeoCfg / run3_geo read it from core/config.py;
  critic loop with the REAL record on a synthetic HPP refusal: the record reaches the critic digest and the actor's prefix; typed_images attaches the renders; the reach map is computed once per world;
  advice replay (evaluation only) through geo_check; critic_schema.apply_edits / critic.record_improved; the claw_crate_collision record; what-if units.
PYTHONPATH=. python -m pytest -q world_model/v2/tests/fast/test_ac_integration.py"""
import copy
import json
import types

import pytest

from world_model.v2.core import config as CFG
from world_model.v2.core.types import PlanRefused
from world_model.v2.proposer import critic as CR
from world_model.v2.proposer import critic_schema as CS
from world_model.v2.proposer import propose as PP
from world_model.v2.proposer import schema as S
from world_model.v2.runs.carry import geom_loop as GL
from world_model.v2.tests.fast import test_critic_loop as TL
from world_model.v2.backends import failure_record as FR

TASK = TL.TASK


def _refusal(part="G1", server_reason="no_path", detail="time out", **ri):
    ri = dict(dict(solve_s=120.0, budget_s=120.0) if server_reason == "no_path" else {}, **ri)
    return PlanRefused(f"hpp: {server_reason} in {part}: {detail}", reason="hpp_no_path", part=part, detail=detail, server_reason=server_reason, refused_info=ri)


def _rejection(ref):
    e = S.PlanRejected("planner", [str(ref), "reason=hpp_no_path", f"part={ref.info['part']}"])
    e.__cause__ = ref
    return e


def _loop(monkeypatch, tmp_path, refusals, actor_replies, feedback="critic", critic="mock:critic:fixed"):
    """a _Run at the start of plan_phase whose geo_check raises refusals[0], refusals[1], ... then admits (None = admit).  The real failure record; renders and the reach map are recorders."""
    r, actor, first = TL._run(monkeypatch, tmp_path, actor_replies, [], critic=critic, feedback=feedback)
    script = list(refusals)
    checked = []

    def geo_check(plan):
        checked.append(copy.deepcopy(plan))
        v = script.pop(0) if script else None
        if v is not None:
            raise _rejection(v)
        return types.SimpleNamespace(plan_id=plan.get("plan_id"))
    r.geo_check = geo_check
    r.checked = checked
    r.rec.setdefault("failure_images_errors", [])
    return r, actor, first


def _stub_views(monkeypatch, tmp_path):
    from world_model.v2.backends import reach_map as RM
    from world_model.v2.perception.carry import failure_views as FV
    calls = dict(render=[], reach=[])

    def render(task, gw, record, plan, out_dir):
        calls["render"].append(record["kind"])
        out = tmp_path / "views"
        out.mkdir(exist_ok=True)
        ps = []
        for lab in ("top", "front"):
            p = out / f"{len(calls['render'])}_{lab}.png"
            p.write_bytes(b"png")
            ps.append(dict(label=lab, path=str(p), note="n"))
        return ps

    def reach(task, gw, plan=None, grid=None, procs=1, out_dir=None, use_cache=True):
        calls["reach"].append(grid)
        return dict(grid=[dict(dx=0.0, dy=0.0, dyaw=0.0, ok=False)], feasible=[], best=[], tag="SAMPLED", n=1, image=str(tmp_path / "reach.png"))
    monkeypatch.setattr(FV, "render_failure", render)
    monkeypatch.setattr(RM, "reach_map", reach)
    return calls


# ---------------------------------------------------------------------------------------------------------------------------------------------- the one setting
def test_feedback_has_four_values_and_one_source():
    assert GL.FEEDBACK_MODES == CFG.FEEDBACK_MODES == ("text", "typed", "typed_images", "critic")
    for v in CFG.FEEDBACK_MODES:
        with CFG.override(feedback=v):
            assert CFG.config().feedback == v
    with pytest.raises(ValueError):
        with CFG.override(feedback="debate"):
            CFG.config()
    c = CFG.config()
    assert (c.feedback, c.critic_spec, c.critic_budget, c.critic_replay) == ("text", None, 8, False)


def test_geocfg_reads_the_setting_and_a_value_overrides_it(tmp_path):
    g = GL.GeoCfg(spec="mock:geo:ok", cache_dir=tmp_path, task=TASK)
    assert (g.feedback, g.critic_spec, g.critic_budget, g.replay_advice) == ("text", None, 8, False)
    with CFG.override(feedback="critic", critic_spec="mock:critic:fixed", critic_budget=5, critic_replay=True):
        g = GL.GeoCfg(spec="mock:geo:ok", cache_dir=tmp_path, task=TASK)
        assert (g.feedback, g.critic_spec, g.critic_budget, g.replay_advice) == ("critic", "mock:critic:fixed", 5, True)
        g = GL.GeoCfg(spec="mock:geo:ok", cache_dir=tmp_path, task=TASK, feedback="typed", critic_budget=2, replay_advice=False)
        assert (g.feedback, g.critic_spec, g.critic_budget, g.replay_advice) == ("typed", "mock:critic:fixed", 2, False)


def test_a_world_runs_with_the_setting_of_its_geocfg(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(GL, "_run_world_geo", lambda task, i, w, g: seen.append(CFG.config().feedback) or dict(ok=1))
    g = GL.GeoCfg(spec="mock:geo:ok", cache_dir=tmp_path, task=TASK, feedback="typed_images")
    assert CFG.config().feedback == "text"
    GL.run_world_geo(TASK, 0, None, g)
    assert seen == ["typed_images"] and CFG.config().feedback == "text"


def test_run3_geo_flags_override_the_setting(monkeypatch, tmp_path):
    from world_model.v2.runs.carry import run3_geo as R3
    got = {}

    def stop(out, a, gd0, worlds):
        got.update(gd0)
        raise SystemExit(0)
    monkeypatch.setattr(R3, "write_config", stop)
    base = ["--task", TASK, "--worlds", "0", "--spec", "mock:geo:oracle", "--nominal", "--out", str(tmp_path / "o"), "--no-finish"]
    with pytest.raises(SystemExit):
        R3.main(base + ["--feedback", "typed"])
    assert got["feedback"] == "typed" and got["critic_budget"] == 8
    got.clear()
    with CFG.override(feedback="critic", critic_spec="mock:critic:fixed"):
        with pytest.raises(SystemExit):
            R3.main(base)
    assert got["feedback"] == "critic" and got["critic_spec"] == "mock:critic:fixed"       # the setting is the default
    got.clear()
    with pytest.raises(SystemExit):
        R3.main(base + ["--feedback", "critic", "--critic-spec", "mock:critic:whatif", "--critic-budget", "3", "--replay-advice"])
    assert (got["critic_spec"], got["critic_budget"], got["replay_advice"]) == ("mock:critic:whatif", 3, True)
    got.clear()
    with pytest.raises(SystemExit):
        R3.main(base)                                                                         # text: the mode is always in the GeoCfg dict (no critic key)
    assert got["feedback"] == "text" and "critic_spec" not in got


# ---------------------------------------------------------------------------------------------------------------------------------------------- the loop with the real record
def test_the_real_record_reaches_the_critic_and_the_actor(monkeypatch, tmp_path):
    calls = _stub_views(monkeypatch, tmp_path)
    r, actor, first = _loop(monkeypatch, tmp_path, [_refusal()], [TL._reply(-0.45)])
    pd, cp, facts = r.plan_phase(first, "FIRST PROMPT")
    assert cp.plan_id == pd["plan_id"] and r.plan_bud.used == 1 and r.critic_bud.used == 1
    p = actor.prompts[0]
    assert "FAILURE RECORD OF YOUR LAST PLAN" in p and '"kind": "no_path_timeout"' in p and '"part": "G1"' in p and "CRITIC ADVICE" in p
    ent = r.rec["critic"]["attempts"][0]
    assert ent["record_kind"] == "no_path_timeout" and not ent.get("extras_errors") and ent["end"] == "advice"
    assert calls["render"] == ["no_path_timeout"] and len(ent["images"]) == 3                 # top, front, and the reach map
    assert r.rec["plan"]["rejected_attempts"][0]["record"]["kind"] == "no_path_timeout"       # the same record is stored with the attempt


def test_the_reach_map_is_computed_once_per_world_on_a_reach_kind(monkeypatch, tmp_path):
    calls = _stub_views(monkeypatch, tmp_path)
    r, actor, first = _loop(monkeypatch, tmp_path, [_refusal(), _refusal(), _refusal()], [TL._reply(-0.45), TL._reply(-0.40), TL._reply(-0.35)], critic="mock:critic:fixed")
    r.plan_phase(first, "FIRST PROMPT")
    assert len(calls["reach"]) == 1 and calls["reach"][0] == GL.REACH_GRID and len(calls["render"]) == 3
    assert r.rec["critic"]["reach_map_wall_s"] >= 0.0


def test_no_reach_map_for_a_card_rejection(monkeypatch, tmp_path):
    calls = _stub_views(monkeypatch, tmp_path)
    r, actor, first = TL._run(monkeypatch, tmp_path, [TL._reply(-0.45)], [], critic="mock:critic:fixed")
    script = [S.PlanRejected("compile", ["missing_card: route outside the measured family of loaded:box_stand/0.1 (|line| 1.0 m > measured max 0.96 m)"])]
    r.geo_check = lambda plan: (_ for _ in ()).throw(script.pop(0)) if script else types.SimpleNamespace(plan_id=plan.get("plan_id"))
    r.rec.setdefault("failure_images_errors", [])
    r.plan_phase(first, "FIRST PROMPT")
    assert calls["reach"] == [] and r.rec["critic"]["attempts"][0]["record_kind"] == "card_out_of_range"


def test_a_failing_render_or_reach_map_is_logged_not_raised(monkeypatch, tmp_path):
    from world_model.v2.backends import reach_map as RM
    from world_model.v2.perception.carry import failure_views as FV
    monkeypatch.setattr(FV, "render_failure", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no gl")))
    monkeypatch.setattr(RM, "reach_map", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no hold")))
    r, actor, first = _loop(monkeypatch, tmp_path, [_refusal()], [TL._reply(-0.45)])
    r.plan_phase(first, "FIRST PROMPT")
    ent = r.rec["critic"]["attempts"][0]
    assert any("no gl" in e for e in ent["extras_errors"]) and any("no hold" in e for e in ent["extras_errors"]) and ent["images"] == [] and ent["end"] == "advice"


def test_typed_images_attaches_the_renders_to_the_re_ask(monkeypatch, tmp_path):
    calls = _stub_views(monkeypatch, tmp_path)
    seen = {}
    real = PP.reask_rejected

    def spy(task, attempts, *a, **kw):
        seen.update(images=kw.get("images"), note=kw.get("image_note"), prefix=kw.get("prefix"))
        return real(task, attempts, *a, **kw)
    monkeypatch.setattr(PP, "reask_rejected", spy)
    r, actor, first = _loop(monkeypatch, tmp_path, [_refusal()], [TL._reply(-0.45)], feedback="typed_images", critic=None)
    with CFG.override(feedback="typed_images"):
        r.plan_phase(first, "FIRST PROMPT")
    assert len(seen["images"]) == 2 and seen["note"] == GL.IMAGE_NOTE_PLANNED and seen["prefix"] is None and calls["reach"] == []
    assert "FAILURE RECORD computed by code" in actor.prompts[0] and '"kind":"no_path_timeout"' in actor.prompts[0]       # the record in the rejection line (prompt.py)
    assert r.critic_bud.used == 0 and "critic" not in r.rec


def test_typed_has_no_images_and_text_has_no_record(monkeypatch, tmp_path):
    calls = _stub_views(monkeypatch, tmp_path)
    seen = []
    real = PP.reask_rejected
    monkeypatch.setattr(PP, "reask_rejected", lambda task, attempts, *a, **kw: (seen.append(kw.get("images")), real(task, attempts, *a, **kw))[1])
    for fb in ("typed", "text"):
        r, actor, first = _loop(monkeypatch, tmp_path / fb, [_refusal()], [TL._reply(-0.45)], feedback=fb, critic=None)
        with CFG.override(feedback=fb):
            r.plan_phase(first, "FIRST PROMPT")
        assert ("FAILURE RECORD computed by code" in actor.prompts[0]) == (fb == "typed")
    assert seen == [None, None] and calls["render"] == []


# ---------------------------------------------------------------------------------------------------------------------------------------------- the replay (evaluation only)
def test_replay_runs_each_edit_and_all_through_the_checkers(monkeypatch, tmp_path):
    _stub_views(monkeypatch, tmp_path)
    r, actor, first = _loop(monkeypatch, tmp_path, [_refusal()], [TL._reply(-0.45)], critic="mock:critic:fixed")
    r.g.replay_advice = True
    out = {}
    real_check = r.geo_check

    def check(plan):
        out.setdefault("plans", []).append(copy.deepcopy(plan))
        if plan["steps"][2]["args"]["route"][0]["line"] == -0.4 and len(out["plans"]) == 2:      # the replay of the critic's edit: refused at a later stage
            raise S.PlanRejected("pre_grasp_rows", ["pre_grasp_rows: clearance 0.003 m < 0.005 m"])
        return real_check(plan)
    r.geo_check = check
    r.plan_phase(first, "FIRST PROMPT")
    rep = r.rec["critic"]["attempts"][0]["replay"]
    assert len(rep) == 1 and rep[0]["mode"] == "single" and rep[0]["fields"] == ["steps[2].args.route[0].line"]
    assert rep[0]["admitted"] is False and rep[0]["stage"] == "pre_grasp_rows" and rep[0]["improved"] is True       # planner -> pre_grasp_rows is a later stage
    assert "plan_id" not in out["plans"][1]                                                                       # the edited plan is a new plan: the compile recomputes its id
    assert "replay" not in actor.prompts[0].lower()                                                                # never shown to the actor


def test_no_replay_unless_asked(monkeypatch, tmp_path):
    _stub_views(monkeypatch, tmp_path)
    r, actor, first = _loop(monkeypatch, tmp_path, [_refusal()], [TL._reply(-0.45)], critic="mock:critic:fixed")
    r.plan_phase(first, "FIRST PROMPT")
    assert "replay" not in r.rec["critic"]["attempts"][0] and len(r.checked) == 2


def test_apply_edits_and_record_improved():
    plan = TL._reply(-0.5)
    plan.update(status="ok", plan_id="abc123abc123")
    e, err = CS.apply_edits(plan, [dict(field="steps[2].args.route[0].line", value=-0.4, why="w")])
    assert err is None and e["steps"][2]["args"]["route"][0]["line"] == -0.4 and "plan_id" not in e and plan["steps"][2]["args"]["route"][0]["line"] == -0.5 and plan["plan_id"] == "abc123abc123"
    assert CS.apply_edits(plan, [dict(field="steps[9].args.dz", value=1, why="w")])[0] is None
    assert CS.apply_edits(dict(status="plan_rejected"), [])[0] is None
    br = lambda m, n="row": dict(stage="planner", evidence=dict(binding_row=dict(value=dict(name=n, margin=m, limit=0.005), unit="m", tag="MODEL")))      # noqa: E731
    assert CR.record_improved(dict(stage="schema"), dict(stage="planner"))
    assert not CR.record_improved(dict(stage="planner"), dict(stage="schema"))
    assert CR.record_improved(br(-0.05), br(-0.01)) and not CR.record_improved(br(-0.01), br(-0.05))
    assert not CR.record_improved(br(-0.05, "a"), br(-0.01, "b")) and not CR.record_improved(dict(stage="planner"), dict(stage="planner"))


# ---------------------------------------------------------------------------------------------------------------------------------------------- tools and records
def test_what_if_units_and_directions_follow_the_tool():
    assert CS.WHAT_IF_QUERIES["base_shift"]["dyaw"] == (-180.0, 180.0) and set(CS.WHAT_IF_QUERIES["approach_from"]["dir"]) == {"front", "back", "left", "right"}
    items = [dict(query="base_shift", dx=0.1, dy=0.0, dyaw=90.0), dict(query="approach_from", dir="back")]
    errs = []
    assert len(CS._check_what_if(items, errs)) == 2 and not errs
    for bad in (dict(query="base_shift", dx=0.1, dy=0.0, dyaw=270.0), dict(query="approach_from", dir="above")):
        errs = []
        CS._check_what_if([bad], errs)
        assert errs


def test_claw_crate_collision_record():
    ji = dict(draws=[dict(fails=dict(project=0, chain=0, invalid=0, claw_crate=9, other=1))])
    ref = PlanRefused("hpp: claw_crate_collision in G1: x", reason="hpp_no_path", part="G1", detail="x", server_reason="claw_crate_collision", refused_info=dict(junction="grasp", junction_info=ji))
    rec = FR.record_from(_rejection(ref), None, None, "box_shelf")
    assert rec["kind"] == "goal_in_collision" and rec["part"] == "G1" and rec["evidence"]["claw_crate_failed_draws"]["value"] == 9
    assert "claw-crate clearance" in rec["summary"] and rec["plan_field"] == []


def test_g_parts_trace_to_the_grasp_fields():
    """the plan's grasp choices enter the HPP problem (tests/sim/test_ac_integration.py::test_grasp_fields_enter_the_hpp_problem): a G0..G2 failure names the fields that set the part: the pre-grasp route (the base pose
    at the grasp), the grasp side and roll_deg; pitch_deg (the tilt, solved by HPP) and the carry steps are not among them; a plan with no pre-grasp route leaves the base to HPP; P1 still names none."""
    plan = TL._reply()
    g = [i for i, st in enumerate(plan["steps"]) if st["skill"] == "grasp"][0]
    fields = [f"steps[{g}].args.side", f"steps[{g}].args.roll_deg"]
    for part in ("G0", "G1", "G2"):
        rec = FR.record_from(_rejection(_refusal(part=part)), plan, None, TASK)
        assert rec["plan_field"] == fields and "plan_field_basis" in rec["evidence"] and "pre-grasp base_move route" in rec["evidence"]["plan_field_basis"]["value"]
    pre = dict(skill="base_move", args=dict(route=[dict(line=-0.1)], arms="tucked"), why="x")
    plan2 = dict(plan, steps=[pre] + plan["steps"])
    for part in ("G0", "G1", "G2"):
        rec = FR.record_from(_rejection(_refusal(part=part)), plan2, None, TASK)
        assert rec["plan_field"] == ["steps[0].args.route", "steps[1].args.side", "steps[1].args.roll_deg"]
    rec = FR.record_from(_rejection(_refusal(part="P1")), plan, None, TASK)
    assert rec["plan_field"] == [] and "claw tilt" in rec["evidence"]["plan_field_basis"]["value"]


def test_the_render_overlay_numbers_reach_the_critic_digest(monkeypatch, tmp_path):
    """render_failure's overlay lines ride into the digest (render_overlays), so the validator knows the numbers printed on the images."""
    from world_model.v2.backends import reach_map as RM
    from world_model.v2.perception.carry import failure_views as FV
    monkeypatch.setattr(RM, "reach_map", lambda *a, **k: dict(grid=[], feasible=[], best=[], tag="SAMPLED", n=0, image=None))
    monkeypatch.setattr(FV, "render_failure", lambda task, gw, record, plan, out_dir: [dict(label="top", path=str(tmp_path / "t.png"), note="n", overlay=["min clearance counter: -7.0 mm (a vs b)"])])
    seen = {}
    real = CR.advise
    monkeypatch.setattr(CR, "advise", lambda **kw: (seen.update(digest=kw["digest"]), real(**kw))[1])
    r, actor, first = _loop(monkeypatch, tmp_path, [_refusal()], [TL._reply(-0.45)])
    r.plan_phase(first, "FIRST PROMPT")
    assert seen["digest"]["render_overlays"] == [dict(label="top", lines=["min clearance counter: -7.0 mm (a vs b)"])]
    assert -7.0 in CS.numbers_in(seen["digest"])
