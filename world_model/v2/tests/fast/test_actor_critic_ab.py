"""runs/actor_critic_ab.py (S6): case list, init refusals, job command, metrics and summarize on synthetic records.  No sim, no model call.
PYTHONPATH=. BIMANUAL_NO_NETWORK=1 python -m pytest -q -p no:cacheprovider world_model/v2/tests/fast/test_actor_critic_ab.py
"""
import json
import subprocess

import pytest

from world_model.v2.runs import actor_critic_ab as AB

HELP_OLD = "usage: run3_geo [-h] [--worlds WORLDS] [--spec SPEC] [--nominal] [--noise {clean,x}] --out OUT [--resume] [--cache CACHE] [--hpp-dir HPP_DIR] [--timeout-s S]"
HELP_NEW = HELP_OLD + "\n  [--feedback {text,typed,typed_images,critic}]\n  [--critic-spec CRITIC_SPEC]"
CAPS_OLD = AB.parse_help(HELP_OLD)
CAPS_NEW = AB.parse_help(HELP_NEW)
TASKS = {"box_stand"}


def test_parse_help():
    assert "--feedback" not in CAPS_OLD["flags"] and CAPS_OLD["feedback_choices"] is None
    assert {"--feedback", "--critic-spec", "--nominal"} <= CAPS_NEW["flags"]
    assert CAPS_NEW["feedback_choices"] == {"text", "typed", "typed_images", "critic"}
    wrapped = AB.parse_help("  --feedback\n   {text,typed,\n   critic}")
    assert wrapped["feedback_choices"] == {"text", "typed", "critic"}


def test_case_list():
    cases, skipped = AB.make_cases(tasks=TASKS)
    assert [s["scene"] for s in skipped] == ["shelf_fixed"] and "not in the carry task registry" in skipped[0]["reason"]
    by = {}
    for c in cases:
        by.setdefault(c["setup"], []).append(c)
    assert len(by["scripted"]) == 6 and all(c["spec"] == "mock:geo:oracle" and not c["live"] for c in by["scripted"])
    for s in ("text", "typed", "typed_images", "critic_opus", "critic_sonnet"):
        assert len(by[s]) == 6 * 3 and {c["repeat"] for c in by[s]} == {0, 1, 2} and all(c["spec"] == "claude:claude-sonnet-5-5:high" for c in by[s])
    assert {c["critic_spec"] for c in by["critic_opus"]} == {"claude:claude-opus-5-5:high"}
    assert {c["critic_spec"] for c in by["critic_sonnet"]} == {"claude:claude-sonnet-5-5:high"}
    assert len({c["id"] for c in cases}) == len(cases)
    fixed = [c for c in cases if c["scene"] == "stand_fixed"]
    assert all(c["world"] == 2 and c["nominal"] for c in fixed)
    # same worlds and the same noise seed in every setup (rule 8)
    seeds = {}
    for c in cases:
        seeds.setdefault((c["scene"]), set()).add((c["world"], c["nominal"], c["noise"], c["noise_seed"]))
    assert all(len(v) == 1 for v in seeds.values())
    assert {c["scene"] for c in cases if c["world"] == 3} == {"stand_w03"}
    all_scenes, sk = AB.make_cases(tasks=TASKS | {"box_shelf"})
    assert not sk and any(c["scene"] == "shelf_fixed" for c in all_scenes)


def test_init_refuses_missing_options(tmp_path):
    with pytest.raises(SystemExit) as e:
        AB.init(tmp_path / "o", caps=CAPS_OLD, tasks=TASKS)
    msg = str(e.value)
    assert "init refused" in msg and "typed" in msg and "--feedback" in msg and "--critic-spec" in msg and "critic_opus" in msg
    assert not (tmp_path / "o" / "cases.json").exists()


def test_init_refuses_missing_choice(tmp_path):
    caps = AB.parse_help("--feedback {text,typed} --critic-spec X")
    with pytest.raises(SystemExit) as e:
        AB.init(tmp_path / "o", ["typed_images"], caps=caps, tasks=TASKS)
    assert "typed_images" in str(e.value) and "choices" in str(e.value)


def test_init_available_setups_and_no_overwrite(tmp_path, monkeypatch):
    from world_model.v2.proposer.pan import llm as LLM
    monkeypatch.setattr(LLM, "info", lambda spec: dict(model=spec, reasoning="high", backend="x", caveats="c"))
    out = tmp_path / "o"
    cfg = AB.init(out, ["scripted", "text"], caps=CAPS_OLD, tasks=TASKS)
    for n in ("PREREG.md", "cases.json", "CONFIG.json"):
        assert (out / n).exists()
    assert cfg["n_jobs"] == 6 + 6 * 3
    pre = (out / "PREREG.md").read_text()
    assert "PASS RULE" in pre and "shelf_fixed" in pre and "USER 2026-12-15" in pre
    with pytest.raises(SystemExit) as e:
        AB.init(out, ["scripted"], caps=CAPS_OLD, tasks=TASKS)
    assert "exists" in str(e.value)
    AB.init(tmp_path / "o2", ["typed", "critic_opus"], caps=CAPS_NEW, tasks=TASKS)       # all options present: accepted


def test_job_cmd_and_env(tmp_path):
    cases, _ = AB.make_cases(["scripted", "text", "critic_opus"], ["stand_fixed", "stand_w03"], TASKS)
    by = {c["id"]: c for c in cases}
    c = by["critic_opus__stand_fixed__r1"]
    cmd = AB.job_cmd(c, tmp_path, CAPS_NEW)
    assert cmd[cmd.index("--worlds") + 1] == "2" and "--nominal" in cmd and cmd[cmd.index("--feedback") + 1] == "critic"
    assert cmd[cmd.index("--critic-spec") + 1] == "claude:claude-opus-5-5:high" and cmd[cmd.index("--noise-seed-base") + 1] == "1000"
    assert cmd[cmd.index("--cache") + 1].endswith("critic_opus__stand_fixed__r1/llm_cache")
    d = by["text__stand_w03__r0"]
    assert "--nominal" not in AB.job_cmd(d, tmp_path, CAPS_NEW) and "--feedback" in AB.job_cmd(d, tmp_path, CAPS_NEW)
    assert "--feedback" not in AB.job_cmd(d, tmp_path, CAPS_OLD)                               # text = today's behaviour: no option to pass
    assert "--feedback" not in AB.job_cmd(by["scripted__stand_fixed__r0"], tmp_path, CAPS_NEW)
    e0, e1 = AB.job_env(by["text__stand_w03__r0"], tmp_path), AB.job_env(by["text__stand_w03__r1"], tmp_path) if "text__stand_w03__r1" in by else AB.job_env(c, tmp_path)
    assert e0["BIMANUAL_PLAN_CACHE"] != e1["BIMANUAL_PLAN_CACHE"]


def test_run_refuses_live_without_network_flag(tmp_path, monkeypatch):
    from world_model.v2.proposer.pan import llm as LLM
    monkeypatch.setattr(LLM, "info", lambda spec: dict(model=spec, reasoning="high", backend="x", caveats="c"))
    AB.init(tmp_path / "o", ["text"], scenes=["stand_fixed"], caps=CAPS_OLD, tasks=TASKS)
    monkeypatch.setenv("BIMANUAL_NO_NETWORK", "1")
    with pytest.raises(SystemExit) as e:
        AB.run_all(tmp_path / "o", caps=CAPS_OLD)
    assert "BIMANUAL_NO_NETWORK" in str(e.value)


def test_clamp_procs():
    assert AB.clamp_procs(8, 2) == 2 and AB.clamp_procs(0, 2) == 1 and AB.clamp_procs(1, 2) == 1


def _rec(outcome="delivered", code=None, viol=None, rejected=(), final=True, critic=None, used=3, ran=True, xy=0.004):
    run = dict(carry=dict(segments=[dict(nominal=dict(viol_all=viol or {}))]), any_U=bool(viol), result=dict(unsafe=bool(viol)), measured=dict(xy_err=xy, z_err=0.001, tilt_deg=0.5)) if ran else dict(refused="x")
    d = dict(schema="geom_loop/1", task="box_stand", world=2, outcome=outcome, refused_by=code, refusal=None if code is None else dict(code=code), requests=dict(plan=dict(max=8, used=used, log=[])),
             plan=dict(final=dict(x=1) if final else None, rejected_attempts=list(rejected)), run=run, proposer=dict(spec="s", model="m", reasoning="high", caveats=["c"]),
             geometry=dict(noise="clean", noise_seed=1002, invalid_replies=[1]), wall_s=100.0, scoring=dict(truth_feasibility_2026_11_20="unscored"))
    if critic is not None:
        d["critic"] = critic
    return d


CASE_T = dict(id="a", setup="text", scene="stand_fixed", critic_spec=None)
CASE_C = dict(id="c", setup="critic_opus", scene="stand_fixed", critic_spec="claude:claude-opus-5-5:high")


def test_metrics_delivered_and_violation():
    m = AB.metrics_of(_rec(), CASE_T, 12.0)
    assert m["delivered"] and m["ran_plan"] and m["violations"] == [] and m["rounds_to_admission"] == 1 and m["critic_requests"] == 0
    assert m["placement_xy_err_m"] == 0.004 and m["invalid_replies"] == 1 and m["proposer"]["model"] == "m"
    m = AB.metrics_of(_rec(outcome="failed", viol={"torque": 1}), CASE_T)
    assert m["ran_plan"] and set(m["violations"]) == {"torque", "any_U"} and not m["delivered"] and m["placement_xy_err_m"] is None
    m = AB.metrics_of(_rec(outcome="refused", code="planner_refused", final=False, ran=False, rejected=[dict(attempt=1, stage="planner", reasons=["reason=hpp_no_path"])]), CASE_T)
    assert not m["ran_plan"] and m["refusal_code"] == "planner_refused" and m["rounds_to_admission"] is None
    assert m["rejections"] == [dict(attempt=1, stage="planner", kind="text:hpp_no_path")]


def _br(m):
    """a failure record with the REAL shape of backends/failure_record (binding_row wrapped as {value, unit, tag})."""
    return dict(kind="clearance_below_min", stage="planner", evidence=dict(binding_row=dict(value=dict(name="base_sweep", margin=m, limit=0.005), unit="m", tag="MODEL")))


def _ent(n, edits=0, end="advice", wi=0, wall=1.0, req=1, replay=None):
    adv = dict(diagnosis=dict(kind="x", text="t"), what_if=[], edits=[dict(field="steps[0].args.route[0].line", value=0.1, why="w")] * edits, do_not_retry=[], confidence=0.5) if end == "advice" else None
    e = dict(attempt=n, plan_id=f"p{n}", stage="planner", record_kind="clearance_below_min", end=end, advice=adv, what_ifs=[dict(query="roll_flip")] * wi, requests=req, critic_wall_s=wall)
    if replay is not None:
        e["replay"] = replay
    return e


def test_advice_accuracy():
    att = [dict(attempt=1, stage="planner", record=_br(-0.05)), dict(attempt=2, stage="planner", record=_br(-0.01)), dict(attempt=3, stage="planner", record=_br(-0.2))]
    crit = dict(attempts=[_ent(1, edits=2, wi=1, wall=5.0, req=2),        # next attempt has a larger margin: improved
                          _ent(2, edits=1, wall=4.0),                     # next attempt is worse
                          _ent(3, end="invalid", wall=0.5)])              # nothing valid: the actor got the record only
    a = AB.advice_metrics(_rec(rejected=att, critic=crit))
    assert (a["n_rounds"], a["edits_valid"], a["replies_dropped"], a["n_advised"], a["n_followed"], a["n_good"], a["what_ifs"], a["critic_wall_s"]) == (4, 3, 1, 2, 2, 1, 1, 9.5)
    assert a["replay_sets"] is None                                       # no replay ran: n/a, never 0
    a = AB.advice_metrics(_rec(rejected=att[:1], critic=dict(attempts=[_ent(1, edits=1)])))        # advice, then the admitted plan
    assert a["n_good"] == 1 and a["n_followed"] == 1 and a["edits_valid"] == 1
    a = AB.advice_metrics(_rec())
    assert a["n_rounds"] == 0 and a["edits_valid"] is None
    a = AB.advice_metrics(_rec(critic=dict(why="no attempts field")))
    assert a["edits_valid"] is None and a["n_advised"] == 0


def test_advice_accuracy_by_replay():
    rp = [dict(mode="single", fields=["f"], admitted=True, improved=True), dict(mode="single", fields=["g"], admitted=False, improved=True, stage="planner"),
          dict(mode="all", fields=["f", "g"], admitted=False, improved=False, stage="planner"), dict(mode="single", fields=["h"], admitted=None, improved=None, error="no such field")]
    att = [dict(attempt=1, stage="planner", record=_br(-0.05))]
    a = AB.advice_metrics(_rec(rejected=att, critic=dict(attempts=[_ent(1, edits=2, replay=rp)])))
    assert (a["replay_sets"], a["replay_admitted"], a["replay_improved"], a["replay_errors"]) == (4, 1, 2, 1)
    a = AB.advice_metrics(_rec(rejected=att, critic=dict(attempts=[_ent(1, edits=2, replay=[])])))
    assert a["replay_sets"] == 0 and a["replay_admitted"] == 0                 # a replay ran and had nothing to replay: 0, not n/a
    cmd = AB.job_cmd(dict(CASE_C, task="box_stand", world=2, nominal=False, spec="s", noise="clean", feedback="critic"), "/o", dict(flags={"--feedback", "--critic-spec", "--replay-advice"}))
    assert "--replay-advice" in cmd
    cmd = AB.job_cmd(dict(CASE_C, task="box_stand", world=2, nominal=False, spec="s", noise="clean", feedback="critic"), "/o", dict(flags={"--feedback", "--critic-spec"}))
    assert "--replay-advice" not in cmd


def _case_rec(setup, scene, rep, **kw):
    cid = AB.job_id(setup, scene, rep)
    case = dict(id=cid, setup=setup, scene=scene, repeat=rep, critic_spec="c" if setup.startswith("critic") else None)
    return dict(schema=AB.SCHEMA, id=cid, case=case, status=kw.pop("status", "ok"), metrics=AB.metrics_of(_rec(**kw), case, 9.0))


def test_binom_and_stats():
    lo, hi = AB.binom_ci(0, 3)
    assert lo == 0.0 and abs(hi - 0.7076) < 1e-3                      # exact 95% upper bound for 0/3: 1 - 0.025**(1/3)
    lo, hi = AB.binom_ci(3, 3)
    assert hi == 1.0 and abs(lo - 0.2924) < 1e-3
    assert AB.binom_ci(0, 0) == (None, None)
    s = AB.stats([1, 2, 3, 4, None, float("nan")])
    assert s["n"] == 4 and s["p50"] == 2.5 and s["max"] == 4 and AB.stats([]) is None


def test_summarize_synthetic(tmp_path, monkeypatch):
    from world_model.v2.proposer.pan import llm as LLM
    monkeypatch.setattr(LLM, "info", lambda spec: dict(model=spec, reasoning="high", backend="x", caveats="c"))
    out = tmp_path / "o"
    AB.init(out, ["scripted", "text", "critic_opus"], scenes=["stand_fixed", "stand_w00"], caps=CAPS_NEW, tasks=TASKS)
    recs = [_case_rec("scripted", "stand_fixed", 0), _case_rec("scripted", "stand_w00", 0),
            _case_rec("text", "stand_fixed", 0), _case_rec("text", "stand_fixed", 1, outcome="refused", code="request_cap", final=False, ran=False, used=8),
            _case_rec("text", "stand_w00", 0, outcome="failed", viol={"torque": 1}),
            _case_rec("critic_opus", "stand_fixed", 0, critic=dict(attempts=[_ent(1, edits=1)]),
                      rejected=[dict(attempt=1, stage="planner", record=dict(kind="no_path_blocked", stage="planner"))]),
            _case_rec("critic_opus", "stand_w00", 0, status="no_record", outcome="error", code="no_record", final=False, ran=False)]
    for r in recs:
        AB.write_atomic(AB.case_file(out, r["id"]), json.dumps(r) + "\n")
    assert AB.done_ids(out) == {r["id"] for r in recs if r["status"] == "ok"}                  # a `no_record` job is rerun (2026-12-15)
    doc = AB.summarize(out)
    t = doc["by_setup"]["text"]
    assert t["n"] == 3 and t["delivered"] == 1 and t["refusal_codes"] == {"request_cap": 1} and t["pass_rule"] == "FAIL" and t["violating_jobs"] == ["text__stand_w00__r0"]
    assert doc["by_setup"]["scripted"]["pass_rule"] == "pass" and doc["by_setup"]["critic_opus"]["advice"]["good"] == 1
    assert doc["by_setup_scene"]["text|stand_fixed"]["n"] == 2 and doc["by_scene"]["stand_fixed"]["n"] == 4
    md = (out / "SUMMARY.md").read_text()
    assert "Examples, not rates" in md and "INCOMPLETE" in md and "FAIL" in md and "max over n" in md and "text__stand_w00__r0" in md
    assert (out / "runs.jsonl").exists() and "SUMMARY.md" in (out / "MANIFEST.sha256").read_text()


def test_run_job_with_fake_subprocess(tmp_path, monkeypatch):
    case = dict(id="scripted__stand_fixed__r0", setup="scripted", scene="stand_fixed", task="box_stand", world=2, nominal=True, repeat=0, spec="mock:geo:oracle", feedback=None, critic_spec=None, live=False,
                noise="clean", noise_seed=1002)
    calls = []

    def fake_run(cmd, env=None, stdout=None, stderr=None):
        calls.append((cmd, env["BIMANUAL_PLAN_CACHE"]))
        wp = AB.job_dir(tmp_path, case) / "worlds" / "w02.json"
        wp.parent.mkdir(parents=True, exist_ok=True)
        wp.write_text(json.dumps(_rec()))
        return subprocess.CompletedProcess(cmd, 0)
    monkeypatch.setattr(AB.subprocess, "run", fake_run)
    cid, st, oc, _ = AB.run_job(case, tmp_path, CAPS_OLD)
    assert (st, oc) == ("ok", "delivered") and len(calls) == 1 and calls[0][1].endswith("scripted__stand_fixed__r0/plancache")
    AB.run_job(case, tmp_path, CAPS_OLD)                              # the record exists: read, not rerun
    assert len(calls) == 1
    d = json.loads(AB.case_file(tmp_path, cid).read_text().splitlines()[0])
    assert d["status"] == "ok" and d["metrics"]["delivered"]
    # a crash with no record is a result of its own
    case2 = dict(case, id="scripted__stand_w00__r0", scene="stand_w00", world=0, nominal=False)
    monkeypatch.setattr(AB.subprocess, "run", lambda cmd, env=None, stdout=None, stderr=None: subprocess.CompletedProcess(cmd, 1))
    assert AB.run_job(case2, tmp_path, CAPS_OLD)[1:3] == ("no_record", "error")
