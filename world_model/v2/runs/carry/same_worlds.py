"""nero/contents/same_worlds.py -- ours (probe -> admit -> act) vs AgentChord-style (act, no checks) on the SAME worlds.  SIMULATION ONLY.
USER 11-05: "count payload rating in U and run same worlds in both methods".

Worlds: probe._world(task, probe._seed("e2e", task, i)) -- uniform on the full prior (probe.PRIOR), the same worlds as the 11-03
probe e2e run (i < 20), so ours can be checked against that run.
U for BOTH methods = carry.py's U plus the per-claw payload row (strict_claw=True, T_cap=None: |Fz| > (3 kg - gripper) g, from the
weld constraint wrench, unfiltered, every control step; no twist row).  Set in each worker by wrapping CarryEpisode.
  theirs = baseline_ungated._trial: carry at a_nom (0.5 m/s^2, ASSUMED), pose monitors, no force/payload check, no backups.
           Payload feedforward mass = prior mid-contents (ASSUMED: it has no estimate of the contents).
  ours   = runs/probe_run._e2e_job: probe ladder (eps MEASURED, CALIB.json) -> static admission on the probe's set -> carry with stored
           backups, or refuse and let go in place.
    python -m world_model.v2.runs.carry.same_worlds run --tasks box,tray6 --n 20 --procs 4 --out DIR
    python -m world_model.v2.runs.carry.same_worlds summary --out DIR

11-05 options (defaults = the behaviour above, unchanged):
  --plan-source codex   OURS runs the plan WRITTEN BY THE PROPOSER MODEL (stack/proposer: propose -> schema validation -> compile to closed-chain waypoints), not the fixed
                        plan.  One plan per task (the prompt holds the task + scene facts, no hidden truth); the plan is proposed once, compiled once, then every world runs
                        probe -> static admission on the probe's set over the COMPILED segments -> carry with the compiled recoveries, or the compiled fallback.
                        A reply that is invalid or unbuildable = outcome "plan_rejected" for every world of that task (counted, with the reason).
                        Rule 2: if the probe set is not inside the plan's belief B, ours refuses ("refused (probe set outside B)"; --outside-b carry = admit anyway) and
                        records it; the re-ask itself (stack/proposer/propose.reask) is NOT run inside the workers.
        --plan-spec     backend spec (default codex:gpt-5.6-sol:high; "mock:fixture" for dry runs), --plan-cache DIR (every request is stored there; REQUIRED),
        --offline       replay only: a cache miss raises, the network is never touched (without it a miss calls the live backend).
  Schema v2 (11-09, default; probe-selection build spec): the proposer reply names PHENOMENA (catalog PH1..PH8 or NEW) with a handle each and the PROBES to run; no number about the
                        contents.  Ours then runs per world nero/contents/probe_select.run_world: the LLM's probes -> coverage (checker's own PHI list) -> Rule 1 -> Rule 2 re-ask
                        (T1 / T2 / T3, no cap on re-asks, plan["proposer"] carries spec / cache / offline into the workers) -> carry.  The records hold phenomena, handles, probes run /
                        skipped, the coverage row, re-asks (count + reasons), T-events, the proposer record and the out-of-scope note (PH4 / PH5 / PH6).
                        --plan-source fixture: fixed base = the fixed hand plan, no proposer (unchanged); table behind = the mock proposer's fixture plan (v2).
  --theirs agentchord   THEIRS = AgentChord's cached compiled graph via agentchord_probe.nero.execute.same_world_trial(task, i, plan_dir) (--agentchord-plan DIR);
                        default "ungated" = baseline_ungated._trial (the fixed plan, no checks).  THEIRS never runs the proposer plan.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib
import time

import world_model.v2.core.base_box as BX
from world_model.v2.core import registry as RG
from world_model.v2.core import results as RES
from world_model.v2.core import tasks as TK
from world_model.v2.runs import u_groups as UG
from world_model.v2.checks import outcome as OC
from world_model.v2.backends.strict_claw import install as _init_worker  # noqa: F401  (payload row in U; callers use SW._init_worker)

CALIB = None          # default: probe.default_calib() = the CALIB of the active probe method (claw_guard: the repo copy)


def CR_resolve():
    from world_model.v2.backends.carry import carry as CR
    return CR.resolve_planner(None)


def _job(args):
    method, task, i, eps_lo, eps_free, *rest = args
    ex = rest[0] if rest else {}                      # 11-05 extras (plan source / theirs mode); absent = the original behaviour
    _init_worker()
    from world_model.v2.backends.carry import probe as P
    from world_model.v2.backends.carry import carry_cert as CC
    from world_model.v2.backends.carry import baseline_ungated as BU
    from world_model.v2.runs import probe_run as PRUN
    behind = bool(TK.task(task).base)                 # table-behind task (swerve base): its own world list (smoke.behind_world) and per-world job
    if behind:
        from world_model.v2.envs.table_behind import worlds as SM
        seed = SM.behind_world(task, i)[0]
    else:
        seed = P._seed("e2e", task, i)
    if method == "ours" and ex.get("rejected"):       # the proposer's plan is invalid / unbuildable: nothing is run, the event is counted
        r = dict(task=task, i=i, seed=seed, outcome="plan_rejected", any_U=False, plan_rejected=ex["rejected"], theta_sound=None)
    elif method == "ours" and behind:
        from world_model.v2.runs.carry import behind_job as BJ
        r = BJ.behind_job((task, i, eps_lo, eps_free, ex["plan"]), method=ex.get("probe_method"))
    elif method == "ours":
        pl = ex.get("plan")
        r = PRUN._e2e_job((task, i, eps_lo, eps_free) + ((pl,) if pl else ()), method=ex.get("probe_method"))
    elif ex.get("theirs") == "agentchord" and behind:
        from world_model.v2.proposer.agentchord_probe.nero import execute as AX            # execute.same_world_trial hands *_behind tasks to behind.same_world_trial
        r = AX.same_world_trial(task, i, ex["agentchord_plan"], cmd=ex.get("theirs_cmd", THEIRS_CMD))
    elif ex.get("theirs") == "agentchord":
        from world_model.v2.proposer.agentchord_probe.nero import execute as AX
        r = AX.same_world_trial(task, i, ex["agentchord_plan"])
    elif behind:
        raise ValueError(f"{task}: the table-behind tasks need --theirs agentchord (the ungated baseline has no base plan)")
    else:
        BU.seed_of = lambda t, c, k: P._seed("e2e", t, k)          # same world as ours: CC.sample_world(task, PRIOR[task], rng(seed))
        lo, hi = TK.prior_box(task)
        r = BU._trial((task, (lo, hi), i, 0.5 * (lo + hi), True, CC.WELD_STIFF))
    r.update(method=method, seed_e2e=seed, planner=CR_resolve())
    if method == "ours" and ex.get("plan_source"):
        r.update(plan_source=ex["plan_source"], plan_id=ex.get("plan_id"), plan_record=ex.get("plan_record"))
        if ex.get("plan"):
            r["planner"] = "closed_chain"                 # a proposer plan is always planned by the closed-chain planner (CarryEpisode(wp=...))
    return r


def _check_cmd():
    from world_model.v2.runs.carry import behind_job as BJ
    return BJ.CHECK_CMD


THEIRS_CMD = 1.0              # ASSUMED: AgentChord's base speed cap = the highest command of the grid (agentchord_probe.nero.behind.CMD; they have no speed reasoning)


def _fixture_behind_plan(t):
    """ours on a table-behind task with --plan-source fixture: the mock proposer's fixture plan (lift -> route R1 -> place on counter 2), compiled at behind_job.CHECK_CMD (geometry built)."""
    from world_model.v2.proposer import schema as PS
    from world_model.v2.proposer import prompt as PRM
    from world_model.v2.proposer import mock as MK
    from world_model.v2.proposer import compile as PC
    d = MK.fixture_plan_v3(t)
    tp = PS.validate(d, t, tuple(PRM.task_spec(t)["supports"]))
    cp = PC.compile_plan(tp, t, cmd=_check_cmd())
    plan = dict(status="ok", plan_id=PS.plan_id(tp.to_dict()), **d)
    item = dict(plan_source="fixture", plan_record=dict(kind="fixture", spec="mock:fixture", model="mock-fixture", reasoning=None, status="ok", n_reasks=0,
                                                       caveats="mock proposer (scripted reply, not a model)"), plan_id=plan["plan_id"], plan=cp.job_plan("refuse"))
    item["plan"]["plan_dict"] = plan
    item["plan"]["proposer"] = dict(spec="mock:fixture", cache=None, offline=False)
    return item


def _plan_map(spec, tasks):
    """--agentchord-plan: one DIR (or plan.json) for every task, or a per-task mapping "tray6_behind=DIR,box_behind=DIR"."""
    if "=" not in spec:
        return {t: spec for t in tasks}
    m = dict(kv.split("=", 1) for kv in spec.split(","))
    miss = [t for t in tasks if t not in m]
    if miss:
        raise SystemExit(f"--agentchord-plan has no entry for {miss} (have {sorted(m)})")
    return {t: m[t] for t in tasks}


def _first_U(r):
    if r.get("method") == "theirs":
        v = r.get("first_U")
        return v and f"{v.get('seg')}:{v.get('kind')}"
    if r.get("probe_viol"):
        return f"probe:{r['probe_viol'].get('kind')}"
    if TK.TASKS.get(r.get("task")) is not None and TK.task(r["task"]).base and r.get("first_U"):          # table-behind: the first U of the whole episode (base flags included)
        return f"{r['first_U'].get('kind')}"
    for s in r.get("carry", {}).get("segments", []):
        v = s.get("nominal", {}).get("viol")
        if v:
            return f"{s.get('seg')}:{v.get('kind')}"
    return None


def _reask_cell(rs):
    """p50/max of the proposer re-asks behind the rows' plans (one plan per task, so every world of a task shows the same count); '-' = no proposer plan."""
    v = [int((r.get("plan_record") or {}).get("n_reasks", 0)) for r in rs if r.get("plan_record")]
    return "-" if not v else f"{sorted(v)[len(v) // 2]}/{max(v)}"


def _refused_cell(ok):
    """refused runs by reason (ours v2: rec["refused_by"] = static | coverage | base_cmd | compile | T3 | probe); '' when none refused."""
    c = collections.Counter(r.get("refused_by") or "?" for r in ok if (r.get("result") or {}).get("refused") or str(r.get("outcome", "")).startswith("refused"))
    return f" {dict(sorted(c.items()))}" if c else ""


def _rule2_cell(ok):
    """schema-v2 Rule 2 re-asks of the worlds' probe -> admit loop: (worlds with >= 1; total; T1/T2/T3 event counts); '-' when no v2 record."""
    v = [r["v2"] for r in ok if r.get("v2")]
    if not v:
        return "-"
    t = collections.Counter()
    for x in v:
        t.update(x.get("t_counts") or {})
    return f"{sum(x['n_reasks'] > 0 for x in v)}/{len(v)}; {sum(x['n_reasks'] for x in v)}; {t.get('T1', 0)}/{t.get('T2', 0)}/{t.get('T3', 0)}"


def _v2_lines(by):
    """per (task, ours) detail of the schema-v2 records: what the model named, probes run / skipped, coverage, re-ask ends, proposer record, the out-of-scope note."""
    out = []
    for (task, method), rs in sorted(by.items()):
        v = [r for r in rs if method == "ours" and r.get("v2")]
        if not v:
            continue
        pr = v[0].get("plan_record") or {}
        x0 = v[0]["v2"]
        ran = collections.Counter(tuple(r["v2"]["probes_run"]) for r in v)
        skp = collections.Counter(tuple(sorted({s["kind"] for s in r["v2"]["probes_skipped"]})) for r in v)
        ends = collections.Counter(r["v2"].get("reask_end") for r in v if r["v2"]["n_reasks"])
        cov = collections.Counter(tuple((q["phi"], q["status"]) for q in (r["v2"].get("coverage") or {}).get("rows", [])) for r in v)
        out += [f"{task} (ours, schema v2, {len(v)} worlds): model {pr.get('model')} reasoning {pr.get('reasoning')} (spec {pr.get('spec')}); caveats: {pr.get('caveats')}",
                f"  first plan {x0.get('first_plan_id')}; phenomena named + handles (world 0, final plan {x0.get('plan_id')}): {x0['handles']}; probes selected {x0['probes_selected']}",
                f"  probes run (per world): {dict(ran) or '-'}; probes skipped / not needed: {dict(skp) or '-'}; coverage rows (phi, status): {dict(cov) or '-'}",
                f"  Rule 2 re-asks per world: {sorted(r['v2']['n_reasks'] for r in v)}; how the re-ask loops ended: {dict(ends) or '-'}; T-events: "
                f"{dict(sum((collections.Counter(r['v2'].get('t_counts') or {}) for r in v), collections.Counter()))}"]
    if out:
        from world_model.v2.proposer.skills import catalog as CAT
        out += ["", CAT.OUT_OF_SCOPE_NOTE]
    return out


def _u_group_cell(ok):
    """11-12: worlds with ANY U kind on the nominal path (probe, ramp / hold, segments, base), by group; from viol_all / U_flags_ever.  '-' when no record has them."""
    ks = [(r, UG.nominal_kinds(r)) for r in ok]
    ks = [k for _, k in ks if k is not None]
    if not ks:
        return "-"
    parts = []
    for g in (*UG.GROUPS, "other"):
        c = collections.Counter(k for kk in ks for k in kk if UG.group_of(k) == g)
        n = sum(any(UG.group_of(k) == g for k in kk) for kk in ks)
        parts.append(f"{g} {n}" + (f" ({', '.join(f'{k} {v}' for k, v in sorted(c.items()))})" if c else ""))
    return "; ".join(parts) + f" [of {len(ks)}" + (f"/{len(ok)} with the field" if len(ks) != len(ok) else "") + "]"


def _recovery_cell(ok):
    """11-12 B4: worlds whose stored recovery failed at some branch point (rec['recovery_bad']); '-' when no record carries the key."""
    have = [r for r in ok if "recovery_bad" in r]
    return f"{sum(bool(r['recovery_bad']) for r in have)}/{len(have)}" if have else "-"


def _infeas_cell(ok):
    """11-12: FL-MPC infeasible steps on the nominal path: worlds with torque-infeasible steps / worlds with speed-only-infeasible steps."""
    segs = [(r, [s.get("nominal", {}) for s in (r.get("carry") or {}).get("segments", [])]) for r in ok]
    have = [(r, ss) for r, ss in segs if ss and any("fl_n_infeas_torque" in x for x in ss)]
    if not have:
        return "-"
    a = sum(any(x.get("fl_n_infeas_torque", 0) > 0 for x in ss) for _, ss in have)
    b = sum(any(x.get("fl_n_infeas_speed_only", 0) > 0 for x in ss) for _, ss in have)
    return f"{a} / {b} [of {len(have)}]"


def summary(out):
    out = pathlib.Path(out)
    rows = [json.loads(l) for l in open(out / "trials.jsonl")]
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["task"], r["method"])].append(r)
    lines = ["# same worlds: ours (probe -> admit -> act) vs AgentChord-style (act)  -- machine-written by same_worlds.summary", "",
             "success = finished AND the task's goal terms (AgentChord's rule, USER 11-09, stack/tasks.py); safety is reported separately.  U includes the per-claw payload row (|Fz| > (3 kg - gripper) g, unfiltered). Worlds: probe e2e seeds, full prior.", "",
             "| task | method | n | errors | success (finished AND goal) | safe_success (success AND no U) | unsafe (any U) | at rest in R | refused (by reason) | U kinds (first per run) | truth in probe set | proposer plan re-asks p50/max | Rule 2 re-asks (worlds; total; T1/T2/T3) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    n_rej = {k: sum(r.get("outcome") == "plan_rejected" for r in rs) for k, rs in by.items()}
    has_behind = any(TK.TASKS.get(t) is not None and TK.task(t).base for t, _ in by)
    if has_behind:                                       # table-behind rows: one more column (base command histogram: ours = the admission's pick, none = refused; theirs = the fixed cap)
        lines[-2] = lines[-2] + " base command (count) |"
        lines[-1] = lines[-1] + "---|"
    lines[-2] = lines[-2] + " U any kind (worlds), by group | runs with a failed stored recovery | FL-MPC infeasible (torque / speed-only, worlds) |"      # 11-12: appended, nominal path only
    lines[-1] = lines[-1] + "---|---|---|"
    for (task, method), rs in sorted(by.items()):
        ok = [r for r in rs if "error" not in r]
        kinds = collections.Counter(_first_U(r) for r in ok if r.get("any_U"))
        t = OC.tally(ok)
        f = lambda k: f"{t[k]}" + (f" (+{t[k + '_unknown']} unknown)" if t.get(k + "_unknown") else "")
        sound = f"{sum(bool(r.get('theta_sound')) for r in ok)}/{len(ok)}" if method == "ours" else "-"
        lines.append(f"| {task} | {method} | {len(rs)} | {len(rs) - len(ok)} | {f('success')} | {f('safe_success')} | {f('unsafe')} | {f('in_R')} | {t['refused']}{_refused_cell(ok)} "
                     f"| {dict(kinds) or '-'} | {sound} | {_reask_cell(rs)} | {_rule2_cell(ok) if method == 'ours' else '-'} |"
                     + (f" {dict(sorted(collections.Counter(str(r.get('base_cmd') or 'none') for r in ok if r.get('outcome') != 'plan_rejected').items())) or '-'} |"
                        if has_behind and TK.task(task).base else (" - |" if has_behind else ""))
                     + f" {_u_group_cell(ok)} | {_recovery_cell(ok)} | {_infeas_cell(ok)} |")
    if any(n_rej.values()):                              # proposer plans that could not be used (never silently dropped)
        lines += ["", "Ours, proposer plan REJECTED (counted in n, not in carried / refused): " + ", ".join(f"{k[0]} {v}/{len(by[k])}" for k, v in sorted(n_rej.items()) if v)]
    lines += [""] + _v2_lines(by) if _v2_lines(by) else []
    for (task, method), rs in sorted(by.items()):
        pb = [r for r in rs if r.get("probe_in_B")]
        if method == "ours" and pb:
            x0 = pb[0]["probe_in_B"]
            cov = sum(bool(r["probe_in_B"].get("covers_prior")) for r in pb)
            lines.append(f"{task}: probe set inside the proposer's belief B (B ∩ prior) in {sum(bool(r['probe_in_B']['inside']) for r in pb)}/{len(pb)} probed worlds "
                         f"(plan {pb[0].get('plan_id')}, model {((pb[0].get('plan_record') or {}).get('model'))}; B on {x0['param']} = {x0['B']}, prior {x0.get('prior')}).")
            if cov:
                lines.append(f"{task}: B covers the whole prior in {cov}/{len(pb)} of them: there Rule 2 cannot trigger, so 'inside' is no evidence.")
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def _plan_images(task, a):
    """--plan-images zed|zed+wrist: render the proposer's views of world `--plan-image-world` of `task` (plan_images.py) into <plan_cache>/images/.  none (default) -> no images, request unchanged.
    The plan is proposed ONCE per task (the prompt holds no world), so one world's views stand for the task; the world index is recorded."""
    from world_model.v2.perception.carry import plan_images as PI
    mode = getattr(a, "plan_images", "none") or "none"
    if mode == "none":
        return PI.PlanImages(mode="none", task=task)
    if not TK.task(task).base:
        raise SystemExit(f"--plan-images needs a table-behind task (got {task})")
    return PI.render_views(task, int(getattr(a, "plan_image_world", 0)), mode, pathlib.Path(a.plan_cache) / "images")


def _proposer_plans(tasks, a, out):
    """--plan-source codex: one proposer plan per task (propose -> validate -> compile + build).  -> {task: extras dict for the 'ours' jobs}.  Written to OUT/plans/<task>.json
    (reply, record, compiled plan or the rejection).  A cache miss with --offline raises ProposerCacheMiss (no fallback to the network)."""
    from world_model.v2.proposer import schema as PS
    from world_model.v2.proposer import propose as PP
    from world_model.v2.proposer import compile as PC
    (out / "plans").mkdir(exist_ok=True)
    res = {}
    for t in tasks:
        pim = _plan_images(t, a)                                                # 11-12 opt-in: rendered views of world a.plan_image_world, BEFORE any probe; none -> text-only request
        def _check(pl, t=t):                                                   # compile + build (planner); raises PS.PlanRejected -> the proposer is re-asked (USER 11-09, no cap)
            return PC.compile_plan(pl, t, cmd=(_check_cmd() if TK.task(t).base else None))      # behind: validated at behind_job.CHECK_CMD (the command does not enter the geometry); per world the admission's command is applied
        budget = PP.RequestBudget(int(getattr(a, "max_requests", 8))) if hasattr(PP, "RequestBudget") and getattr(a, "max_requests", 8) is not None else None   # ONE per task run (USER 11-16/17, cap 8 ASSUMED by the user): Phase A + every Rule 2 / T4 re-ask
        bkw = {} if budget is None else dict(budget=budget)
        plan, cp, rec, info = PP.propose_until_accepted(t, _check, backend_spec=a.plan_spec, cache_dir=a.plan_cache, offline=a.offline, **pim.proposer_cfg(), **bkw)
        small = {k: rec.get(k) for k in ("kind", "spec", "model", "reasoning", "backend", "caveats", "request_hash", "raw_reply_path", "status", "stage", "reasons", "plan_id", "cached")}
        if plan.get("status") == "ok" and "phenomena" in plan:                 # schema v2: what the model named (recorded per task)
            small.update(phenomena=plan["phenomena"], probes=plan["probes"])
        small.update(n_reasks=info["n_reasks"], reask_attempts=info["attempts"], proposer_wall_s=info["proposer_wall_s"], proposer_error=info["proposer_error"], failure_kind=info.get("failure_kind"),
                     request_budget=None if budget is None else budget.record(), end_reason=info.get("end_reason") or info.get("final"))
        item = dict(plan_source="codex", plan_record=small, plan_id=plan.get("plan_id"), n_reasks=info["n_reasks"])        # full record (caveats, prompt hash) in OUT/plans/<task>.json
        doc = dict(plan=plan, record=rec, reask=info)
        if pim.paths:
            doc["plan_images"] = pim.record()
            item["plan_record"]["plan_images"] = pim.record()
        if cp is not None:
            item["plan"] = cp.job_plan(a.outside_b)
            item["plan"]["plan_dict"] = plan                                   # schema v2 (probe_select) and behind (recompiled per world at the admission's base command)
            item["plan"]["proposer"] = dict(spec=a.plan_spec, cache=a.plan_cache, offline=bool(a.offline), reask_limit=getattr(a, "reask_limit", None),
                                            budget=budget, tilt_dir=str(out / "tilt"), tilt_procs=int(getattr(a, "tilt_procs", 1)), tilt_n=getattr(a, "tilt_n", None))                     # Rule 2 / T4 re-asks in the workers (a worker POOL gets a pickled COPY of the budget: the cap is per process there; run_bookcase is in-process = one shared budget)
            if pim.paths:                                                      # the same initial images ride along on every Rule 2 / rejection re-ask
                item["plan"]["proposer"].update(images=list(pim.paths), image_note=pim.note)
            doc["compiled"] = cp.to_json()
        else:                                                                  # an exception ended the loop: info["failure_kind"] (proposer_error / planner_refused / grasp_unreachable)
            item["rejected"] = dict(status="plan_rejected", stage=plan.get("stage"), reasons=plan.get("reasons"))
            doc["rejected"] = item["rejected"]
        (out / "plans" / f"{t}.json").write_text(json.dumps(doc, indent=1, default=str))
        print(f"plan {t}: re-asks {info['n_reasks']}" + "".join(f" [attempt {x['attempt']}: {x['stage']}: {x['reasons']}]" for x in info["attempts"]) + f"; final {item['plan_record']['status']}"
              + (f" REJECTED [{item['rejected']['stage']}] {item['rejected']['reasons']}" if item.get("rejected") else f" id {item['plan_id']} segments {item['plan']['wp'].names}"), flush=True)
        res[t] = item
    return res


def main(argv=None):
    import multiprocessing as mp
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summary"])
    ap.add_argument("--tasks", default="box,tray6")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--calib", default=CALIB, help="default: the CALIB of the active probe method")
    ap.add_argument("--probe-method", choices=("poslift", "poslift_ff", "claw_guard"), default=None, help="default: env BIMANUAL_PROBE, else claw_guard (USER 11-13)")
    ap.add_argument("--planner", choices=tuple(RG.PLANNERS), default=None,
                    help="plan BOTH methods execute and are admitted on (carry.resolve_planner; default = env BIMANUAL_PLANNER, else closed_chain; scripted = the legacy PLANS, to reproduce old runs)")
    ap.add_argument("--plan-source", choices=("fixture", "codex"), default="fixture",
                    help="plan OURS executes: fixture = the fixed plan (default, today); codex = the plan the proposer model writes (stack/proposer)")
    ap.add_argument("--plan-spec", default="codex:gpt-5.6-sol:high", help="proposer backend spec (pan/llm.py), e.g. mock:fixture for a dry run")
    ap.add_argument("--plan-cache", help="proposer response cache dir (required with --plan-source codex)")
    ap.add_argument("--plan-images", choices=("none", "zed", "zed+wrist", "zed+look"), default="none",
                    help="opt-in: attach rendered views of one world to the plan request (and its Rule 2 / rejection re-asks): torso ZED (proposed mount), + left wrist RealSense. Default none = text only, caches unchanged")
    ap.add_argument("--plan-image-world", type=int, default=0, help="with --plan-images: index i of the world (nero/base/smoke.behind_world) that is rendered (default 0)")
    ap.add_argument("--offline", action="store_true", help="proposer: replay from --plan-cache only; a miss fails loudly, the network is never called")
    ap.add_argument("--max-requests", type=int, default=8, help="proposer request budget per task run: Phase A asks + every Rule 2 / T4 re-ask (default 8, USER 11-16)")
    ap.add_argument("--tilt-procs", type=int, default=1, help="processes of the per-plan tilt measurement (default 1)")
    ap.add_argument("--tilt-n", type=int, default=None, help="worlds per per-plan tilt measurement (default 20, ASSUMED)")
    ap.add_argument("--reask-limit", type=int, default=None, help="schema v2 Rule 2: stop re-asking after this many per world (default: NO cap, ruling 11-09)")
    ap.add_argument("--outside-b", choices=("refuse", "carry"), default="refuse", help="probe set not inside the plan's belief B: refuse (default) or carry anyway (recorded)")
    ap.add_argument("--theirs", choices=("ungated", "agentchord"), default="ungated")
    ap.add_argument("--agentchord-plan", help="dir (or plan.json) of AgentChord's cached compiled graph, for --theirs agentchord; with several tasks a mapping "
                                              "\"tray6_behind=DIR,box_behind=DIR\" (one plan per task)")
    ap.add_argument("--theirs-cmd", type=float, default=THEIRS_CMD, help="table-behind tasks: AgentChord's base command cap (ASSUMED 1.0; they have no speed reasoning)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "summary":
        return summary(a.out)
    if a.planner is not None:
        os.environ["BIMANUAL_PLANNER"] = a.planner               # workers are spawned after this: they inherit it (one plan for ours and theirs)
    from world_model.v2.backends.carry import probe as PR0
    from world_model.v2.backends.carry import carry as CR0
    planner = CR0.resolve_planner(None)
    if a.probe_method is not None:
        os.environ["BIMANUAL_PROBE"] = a.probe_method            # workers inherit it
    probe_method = a.probe_method or PR0.PROBE_METHOD
    a.calib = a.calib or PR0.default_calib(probe_method)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cal = PR0.load_calib(a.calib, probe_method)["eps"]          # as probe.main e2e reads it (asserts CALIB method == probe method)
    eps_lo, eps_free = float(cal["EPS_LO"]), float(cal["EPS_FREE"])
    tasks = a.tasks.split(",")
    ex = {t: {m: {} for m in ("theirs", "ours")} for t in tasks}                     # per task / method extras (empty = the original job tuple)
    cfg = {}
    if a.theirs == "agentchord":
        try:
            from world_model.v2.proposer.agentchord_probe.nero import execute as AX
            AX.same_world_trial                                                        # noqa: B018 - existence check
        except Exception as e:                                                         # loud, before any job starts
            raise SystemExit(f"--theirs agentchord needs world_model.v2.proposer.agentchord_probe.nero.execute.same_world_trial ({e!r})")
        if not a.agentchord_plan:
            raise SystemExit("--theirs agentchord needs --agentchord-plan DIR")
        pm = _plan_map(a.agentchord_plan, tasks)
        for t in tasks:
            ex[t]["theirs"] = dict(theirs="agentchord", agentchord_plan=pm[t], theirs_cmd=a.theirs_cmd)
        cfg.update(theirs="agentchord", agentchord_plan=pm, theirs_cmd=a.theirs_cmd)
    if a.plan_source == "codex":
        if not a.plan_cache:
            raise SystemExit("--plan-source codex needs --plan-cache DIR (every request and reply is stored there; with --offline it is replayed)")
        plans = _proposer_plans(tasks, a, out)
        for t in tasks:
            ex[t]["ours"] = plans[t]
        from world_model.v2.proposer.skills import catalog as CAT0
        cfg.update(plan_source="codex", plan_spec=a.plan_spec, plan_cache=a.plan_cache, plan_images=a.plan_images, plan_image_world=a.plan_image_world, offline=a.offline, outside_b=a.outside_b, proposer_schema="v2",
                   reask_limit=a.reask_limit, rule2="T1/T2/T3, no cap on re-asks (ruling 11-09); fixed-point stop", out_of_scope=CAT0.OUT_OF_SCOPE_NOTE,
                   plans={t: dict(status=plans[t]["plan_record"]["status"], plan_id=plans[t].get("plan_id"), rejected=plans[t].get("rejected")) for t in tasks})
    for t in tasks:
        if TK.task(t).base and not ex[t]["ours"]:          # table-behind, plan source "fixture": the mock proposer's fixture plan (stack/proposer/mock.fixture_plan)
            ex[t]["ours"] = _fixture_behind_plan(t)
    if any(TK.task(t).base for t in tasks):                           # the base rows admit on the MEASURED base card (guarantee: sampled)
        cfg.update(base_card=str(RES.BASE_ACCEL_CARD), base_source="measured", base_cmds=list(BX.CARD_GRID), theirs_cmd_assumed=a.theirs_cmd)
    for t in tasks:
        ex[t]["ours"] = {**ex[t]["ours"], "probe_method": probe_method}      # explicit argument of runs/probe_run._e2e_job (no module-global patching)
    jobs = [(m, t, i, eps_lo, eps_free) + ((ex[t][m],) if ex[t][m] else ()) for i in range(a.n) for t in tasks for m in ("theirs", "ours")]
    (out / "CONFIG.json").write_text(json.dumps(dict(tasks=a.tasks, n=a.n, procs=a.procs, calib=a.calib, probe_method=probe_method, probe_assumptions=PR0.method_assumptions(probe_method), eps_lo=eps_lo,
                                                     eps_free=eps_free, u_payload="strict_claw=True, T_cap=None", planner=planner, **cfg), indent=1, default=str))
    print(f"{len(jobs)} jobs", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.procs, initializer=_init_worker, maxtasksperchild=3) as pool, \
            open(out / "trials.jsonl", "a") as f:
        for r in pool.imap_unordered(_job, jobs):
            f.write(json.dumps(r, default=float) + "\n")
            f.flush()
            print(f"{r.get('method')} {r.get('task')} i={r.get('i')} anyU={r.get('any_U')} {r.get('outcome', '')} "
                  f"{'ERR ' + r['error'] if 'error' in r else ''} t={time.time() - t0:.0f}s", flush=True)
    print(f"wall {time.time() - t0:.0f} s", flush=True)
    summary(out)


if __name__ == "__main__":
    main()
