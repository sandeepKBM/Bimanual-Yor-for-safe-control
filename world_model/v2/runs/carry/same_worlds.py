"""runs/carry/same_worlds.py -- AgentChord's compiled plan on fixed seeded worlds, and the summary table of such runs.  SIMULATION ONLY.

Worlds: fixed-base tasks probe._world(task, probe._seed("e2e", task, i)) (uniform on the full prior); table-behind tasks envs/table_behind/worlds.behind_world(task, i).
U = carry.py's U plus the per-claw payload row (strict_claw=True: |Fz| > (3 kg - gripper) g, from the weld constraint wrench, unfiltered, every control step).
  theirs = AgentChord's cached compiled graph (proposer/agentchord_probe/nero/execute.same_world_trial, --agentchord-plan DIR).  Payload feedforward mass = prior mid-contents (ASSUMED).
  ours   = runs/carry/run3_geo on the same world indices: HPP plans per measured world, so ours has its own runner and records.  `summary` reads both methods' lines of a trials.jsonl.
    python -m world_model.v2.runs.carry.same_worlds run --tasks box --n 20 --procs 4 --agentchord-plan DIR --out DIR
    python -m world_model.v2.runs.carry.same_worlds summary --out DIR
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import time

import world_model.v2.core.base_box as BX
from world_model.v2.core import results as RES
from world_model.v2.core import tasks as TK
from world_model.v2.runs import u_groups as UG
from world_model.v2.checks import outcome as OC
from world_model.v2.backends.strict_claw import install as _init_worker  # noqa: F401  (payload row in U; callers use SW._init_worker)

CALIB = None          # default: probe.default_calib() = the CALIB of the active probe method (claw_guard: the repo copy)


def _job(args):
    method, task, i, ex = args
    _init_worker()
    from world_model.v2.backends.carry import probe as P
    from world_model.v2.proposer.agentchord_probe.nero import execute as AX            # execute.same_world_trial hands *_behind tasks to behind.same_world_trial
    if method != "theirs":
        raise ValueError(f"method {method!r}: ours runs in runs/carry/run3_geo (HPP plans per measured world)")
    if TK.task(task).base:
        from world_model.v2.envs.table_behind import worlds as SM
        seed = SM.behind_world(task, i)[0]
        r = AX.same_world_trial(task, i, ex["agentchord_plan"], cmd=ex["theirs_cmd"])
    else:
        seed = P._seed("e2e", task, i)
        r = AX.same_world_trial(task, i, ex["agentchord_plan"])
    r.update(method=method, seed_e2e=seed)
    return r


THEIRS_CMD = 1.0              # ASSUMED: AgentChord's base speed cap = the highest command of the grid (agentchord_probe.nero.behind.CMD; they have no speed reasoning)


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


def main(argv=None):
    import multiprocessing as mp
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summary"])
    ap.add_argument("--tasks", default="box,tray6")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--agentchord-plan", help="dir (or plan.json) of AgentChord's cached compiled graph; with several tasks a mapping \"tray6_behind=DIR,box_behind=DIR\" (one plan per task)")
    ap.add_argument("--theirs-cmd", type=float, default=THEIRS_CMD, help="table-behind tasks: AgentChord's base command cap (ASSUMED 1.0; they have no speed reasoning)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "summary":
        return summary(a.out)
    if not a.agentchord_plan:
        raise SystemExit("run needs --agentchord-plan DIR")
    from world_model.v2.proposer.agentchord_probe.nero import execute as AX
    AX.same_world_trial                                                                # noqa: B018 - existence check, loud before any job starts
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = a.tasks.split(",")
    pm = _plan_map(a.agentchord_plan, tasks)
    cfg = dict(tasks=a.tasks, n=a.n, procs=a.procs, theirs="agentchord", agentchord_plan=pm, theirs_cmd_assumed=a.theirs_cmd, u_payload="strict_claw=True, T_cap=None")
    if any(TK.task(t).base for t in tasks):
        cfg.update(base_card=str(RES.BASE_ACCEL_CARD))
    jobs = [("theirs", t, i, dict(agentchord_plan=pm[t], theirs_cmd=a.theirs_cmd)) for i in range(a.n) for t in tasks]
    (out / "CONFIG.json").write_text(json.dumps(cfg, indent=1, default=str))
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
