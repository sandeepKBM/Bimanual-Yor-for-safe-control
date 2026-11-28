"""probe-selection build steps 3 + 6 (sim): Weigh == today's probe; the v2 per-world run (coverage, Rule 2 T1/T2/T3, re-ask, fixed point).  SIMULATION ONLY, CPU, no network, mock proposer only.
PYTHONPATH=. python -m pytest -q world_model/v2/nero/contents/tests/test_probe_select.py        (each test = one or two simulated worlds: minutes)
Fake skills stand in for the weigh where a reading must be forced (a lower bound above the admissible mass, a contradiction); the Weigh object itself is still built on the episode."""
import argparse
import math

import pytest

from world_model.v2.backends import skills_contents as SK
from world_model.v2.backends.carry import carry_cert as CC
from world_model.v2.backends.carry import probe as P
from world_model.v2.runs import probe_run as PRUN
from world_model.v2.runs.carry import probe_select as PS
from world_model.v2.runs.carry import same_worlds as SW
from world_model.v2.proposer import probing as PB
from world_model.v2.proposer import propose as PP

EPS = (0.0766, 0.0316)               # eps_lo, eps_free: the poslift CALIB's EPS_LO / EPS_FREE (catalog.WEIGH, MEASURED n = 20); fixed so the test does not read the file


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("BIMANUAL_NO_NETWORK", "1")
    monkeypatch.setattr(P, "PROBE_METHOD", "poslift")


def ns(cache, spec="mock:fixture"):
    return argparse.Namespace(plan_spec=spec, plan_cache=str(cache), offline=False, outside_b="refuse")


def plan_for(task, tmp_path, spec="mock:fixture"):
    return SW._proposer_plans([task], ns(tmp_path / "cache", spec), tmp_path)[task]["plan"]


class LowerBound:
    """fake weigh that reads only a lower bound (contents mass >= lo): forces Rule 1 to refuse the heavy end -> T2 (the real weigh is built but not run)."""
    id = "weigh"

    def __init__(self, weigh, lo=4.9):
        self.w, self.lo = weigh, lo

    def limit_rows(self, th):
        return []

    def run(self, th):
        self.w.why = "rung_not_admissible"
        return PB.Reading("weigh", {"contents_mass_kg": (self.lo, math.inf)}, "lower_bound", dict(why="rung_not_admissible", shows=["PH1"]))


class Contradict(LowerBound):
    def run(self, th):
        return PB.Reading("weigh", {"contents_mass_kg": (50.0, 60.0)}, "interval", dict(why="free", shows=["PH1"]))


class Shows(LowerBound):
    """reads the whole prior but shows PH2 (T1: a phenomenon in PHI the plan did not name)."""

    def run(self, th):
        return PB.Reading("weigh", {"contents_mass_kg": tuple(th["contents_mass_kg"])}, "interval", dict(why="free", shows=["PH1", "PH2"]))


def test_weigh_limit_row_is_the_probe_rung_row():
    from world_model.v2.backends.carry import carry as CR
    w = P._world("box", P._seed("e2e", "box", 0))
    ep = P._episode(w)
    wg = SK.Weigh(ep, "box", *EPS, method="poslift")
    c0 = P.prior_contents("box")
    rows = wg.limit_rows({"contents_mass_kg": (float(c0[0]), float(c0[1]))})
    assert [r.name for r in rows] == ["probe_rung"] and rows[0].ok and rows[0].worst["overshoot"] == 0.0 and rows[0].guarantee == "proof"
    assert wg.id == "weigh" and wg.probe.M_lo == P.empty_mass("box") + c0[0]


@pytest.mark.parametrize("task,i", [("box", 0), ("box", 1)])
def test_weigh_theta_and_why_equal_todays_e2e_job(task, i):
    old = PRUN._e2e_job((task, i, *EPS), method="poslift")
    assert "error" not in old, old.get("tb")
    seed = P._seed("e2e", task, i)
    import numpy as np
    w = P._world(task, seed)
    ep = P._episode(w)
    wg = SK.Weigh(ep, task, *EPS, rng=np.random.default_rng(seed), method="poslift")
    cmax = P.c_admit_max(task)
    wg.m_stop = None if cmax is None else P.empty_mass(task) + cmax
    c0 = P.prior_contents(task)
    th = {"contents_mass_kg": (float(c0[0]), float(c0[1]))}
    if old["why"] == "no_probe_needed":
        pytest.skip("this world needs no probe")
    run = PB.run_probes(["weigh"], {"weigh": wg}, th)
    assert wg.why == old["why"] and [wg.probe.M_lo, wg.probe.M_hi] == old["Theta"] and len(wg.probe.rungs) == len(old["rungs"])      # bit-identical
    assert wg.reading.detail["M_lo"] == old["Theta"][0] and wg.reading.detail["M_hi"] == old["Theta"][1]
    assert run.measured == ["PH1"] and run.events[0]["kind"] == "ran" and run.events[0]["output"] == ("interval" if old["why"] == "free" else "lower_bound")
    if old["decision"] is not None:
        e = P.empty_mass(task)
        lo, hi = run.theta_t["contents_mass_kg"]
        assert abs(lo - old["decision"]["contents"][0]) < 1e-12 and abs(hi - old["decision"]["contents"][1]) < 1e-12 and abs(lo + e - old["Theta"][0]) < 1e-12


def test_t2_lower_bound_reask_fixed_point_counted(tmp_path):
    """a lower-bound-only reading above the admissible mass: Rule 1 refuses -> T2 -> re-ask (mock:fixture answers the SAME plan) -> fixed point, counted, refused by static."""
    plan = plan_for("box", tmp_path)
    r = PS.fixed_job(("box", 0, *EPS, plan), method="poslift", make_skills=lambda w: {"weigh": LowerBound(w)})
    assert "error" not in r, r.get("tb")
    v = r["v2"]
    assert r["outcome"].startswith("refused") and r["refused_by"] == "static" and "carry" not in r
    assert v["n_reasks"] == 1 and v["reask_end"] == "reask_fixed_point" and v["t_counts"] == {"T2": 1} and v["t_events"][0]["lower_bound_only"] is True
    assert v["readings"][0]["output"] == "lower_bound" and v["readings"][0]["fields"]["contents_mass_kg"][1] is None and v["probes_run"] == ["weigh"]
    assert v["coverage"]["covered"] and {x["phi"]: x["status"] for x in v["coverage"]["rows"]}["PH1"] == "measured" and "PH4" in v["out_of_scope"]
    assert v["attempts"][0]["decision"]["refused_by"] == "static" and v["reasks"][0]["trigger"] == "T2"


def test_t2_reask_then_admit_with_the_mock_variant(tmp_path):
    """mock:t2_reask: the first plan names no probe (PH1 on its fallback, the whole prior is refused) -> T2 -> the re-ask returns the fixture plan with the weigh -> it runs on the re-asked plan."""
    plan = plan_for("box", tmp_path, spec="mock:t2_reask")
    assert plan["plan_dict"]["probes"] == [] and plan["proposer"]["spec"] == "mock:t2_reask"
    r = PS.fixed_job(("box", 1, *EPS, plan), method="poslift")
    assert "error" not in r, r.get("tb")
    v = r["v2"]
    assert v["n_reasks"] >= 1 and v["t_counts"].get("T2", 0) >= 1 and v["first_plan_id"] != v["plan_id"] and v["probes_run"] == ["weigh"] and v["reasks"][0]["trigger"] == "T2"      # a lower-bound weigh is a 2nd T2 (-> fixed point with this mock)
    assert v["attempts"][0]["probes"] == [] and v["attempts"][1]["probes"] == ["weigh"] and v["attempts"][0]["decision"]["refused_by"] == "static"
    assert {x["phi"]: x["status"] for x in v["attempts"][0]["coverage"]["rows"]}["PH1"] == "fallback"
    assert r["why"] in ("free", "decided_refuse", "rung_not_admissible", "load_guard", "z_cap", "no_probe_needed")
    assert r["theta_sound"] is True


def test_t3_contradiction_stops_and_is_counted(tmp_path):
    plan = plan_for("box", tmp_path)
    r = PS.fixed_job(("box", 0, *EPS, plan), method="poslift", make_skills=lambda w: {"weigh": Contradict(w)})
    assert "error" not in r, r.get("tb")
    v = r["v2"]
    assert r["refused_by"] == "T3" and v["stopped"] == "T3" and v["t_counts"] == {"T3": 1} and v["n_reasks"] == 0 and "carry" not in r and r["decision"] is None
    assert v["t_events"][0]["contradictions"][0]["field"] == "contents_mass_kg" and v["theta_t"]["contents_mass_kg"] == [pytest.approx(P.prior_contents("box")[0]), pytest.approx(P.prior_contents("box")[1])]


def test_t1_phenomenon_shown_and_not_named_reasks(tmp_path):
    """a reading that shows PH2 while the plan never named it (mock fixture names only the kind's phenomena it lists... PH2 IS named there, so drop it from the plan first)."""
    plan = plan_for("box", tmp_path)
    pd = plan["plan_dict"]
    pd2 = dict(pd, phenomena=[p for p in pd["phenomena"] if p["id"] != "PH2"], plan_id="not-the-fixture")
    plan = dict(plan, plan_dict=pd2)
    r = PS.fixed_job(("box", 0, *EPS, plan), method="poslift", make_skills=lambda w: {"weigh": Shows(w)})
    assert "error" not in r, r.get("tb")
    v = r["v2"]
    assert v["t_counts"].get("T1") == 1 and v["reasks"][0]["trigger"] == "T1" and v["attempts"][0]["t1_shown"] == ["PH2"]
    assert v["n_reasks"] >= 1


@pytest.mark.parametrize("kind", ["planner_refused", "grasp_unreachable"])
def test_reask_planner_refusal_is_not_proposer_error(tmp_path, monkeypatch, kind):
    """USER 2026-11-28: a planner / grasp refusal inside the re-ask ends the loop with reask_<kind> and refused_by <kind>, never 'proposer_error'."""
    plan = plan_for("box", tmp_path)

    def refuse(task, cur_pd, ev, check, **kw):
        return {}, None, dict(kind=kind, status="plan_rejected"), dict(n_asks=1, attempts=[], proposer_error=None, failure_kind=kind, wall_s=0.0)

    monkeypatch.setattr(PS.PP, "reask_rule2_until_accepted", refuse)
    r = PS.fixed_job(("box", 0, *EPS, plan), method="poslift", make_skills=lambda w: {"weigh": LowerBound(w)})
    assert "error" not in r, r.get("tb")
    assert r["v2"]["reask_end"] == f"reask_{kind}" and r["refused_by"] == kind and "carry" not in r


def test_reask_error_is_refused_by_proposer_error_not_static(tmp_path, monkeypatch):
    """11-12 B7: the re-ask raises (proposer error) -> the Rule 2 loop ends with reask_error and the run is refused_by 'proposer_error' (was 'static'); no carry."""
    plan = plan_for("box", tmp_path)

    def boom(task, cur_pd, ev, check, **kw):
        return {}, None, dict(kind="proposer_error", status="plan_rejected"), dict(n_asks=1, attempts=[], proposer_error="codex usage_limit: mock", wall_s=0.0)

    monkeypatch.setattr(PS.PP, "reask_rule2_until_accepted", boom)
    r = PS.fixed_job(("box", 0, *EPS, plan), method="poslift", make_skills=lambda w: {"weigh": LowerBound(w)})
    assert "error" not in r, r.get("tb")
    assert r["v2"]["reask_end"] == "reask_error" and r["refused_by"] == "proposer_error" and "carry" not in r
    assert r["recovery"] == {} and r["recovery_bad"] is False
    assert SW._refused_cell([r]) == " (" + "{'proposer_error': 1})" or "proposer_error" in SW._refused_cell([r])


def test_any_U_includes_the_pre_hold_violation(tmp_path, monkeypatch):
    """11-12 B12: a U entry in the ramp / hold between probe and carry (carry.pre_hold_viol) makes any_U True although no probe / segment viol exists.
    outcome.classify already counted it in result.unsafe, so only the record field changes (False -> True where unsafe was already True)."""
    plan = plan_for("box", tmp_path)
    lo, hi = P.prior_contents("box")

    class Light(LowerBound):                                               # reads the light tenth of the prior: Rule 1 admits, the carry runs (stubbed below)
        def run(self, th):
            return PB.Reading("weigh", {"contents_mass_kg": (lo, lo + 0.1 * (hi - lo))}, "interval", dict(why="free", shows=["PH1"]))

    inj = dict(kind="obj_tilt", t=0.2)
    monkeypatch.setattr(PS.CR, "run_segments", lambda ep, p, branch_backups=True, **kw: dict(segments=[], end_in_R=(True, ""), pre_hold_viol=inj))   # **kw: certs= / handles= (11-17)
    # 11-17: the planned-path rows (incl. the per-plan tilt measurement) also call CR.run_segments, which is faked above for the carry only;
    # they are not the subject of this test, so they are stubbed to pass (planned_path_rows has its own gates)
    monkeypatch.setattr(PS, "planned_path_rows", lambda *a, **k: [PS._row_dict("planned_path", True, 0.0, "sampled", "stubbed in this test")])
    # the stubbed path rows give no tilt measurement, so the real Rule 1 refuses (MISSING); Rule 1 is not this test's subject: stub it as admitting every step
    ok = lambda i, sg: dict(step=i, seg=sg, admitted=True, program="stored_backup", per_program={}, rows=[])
    r = PS.fixed_job(("box", 1, *EPS, plan), method="poslift", make_skills=lambda w: {"weigh": Light(w)},
                     rule1=lambda task, cell, wp, a: [ok(0, "lift"), ok(1, "carry"), ok(2, "place")])
    assert "error" not in r, r.get("tb")
    assert "carry" in r and r["carry"]["pre_hold_viol"] == inj and r["probe_viol"] is None
    assert r["any_U"] is True and r["result"]["unsafe"] is True and r["recovery"] == {} and r["recovery_bad"] is False
