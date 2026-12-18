"""runs/carry/run3_geo.py -- Run 3: the geometry-mode loop (geom_loop.run_world_geo) over worlds of a carry task (--task, required).  SIMULATION ONLY.   (G6, 11-20)

  python -m world_model.v2.runs.carry.run3_geo --task <task> --worlds 0-9 --spec mock:geo:ok --noise clean --out <dir> [--resume] [--offline] [--cache DIR] [--noise-seed-base 1000] [--procs N] [--timeout-s S]
  python -m world_model.v2.runs.carry.run3_geo --out <dir> --summarize          # regenerate SUMMARY.md / summary.json from <dir>/worlds/*.json

One LLM call at a time: a live spec (claude: / codex:) runs the worlds sequentially in this process (--procs > 1 is refused).  A mock spec may use --procs N (spawn Pool, maxtasksperchild = 3).
Output: <out>/CONFIG.json, <out>/worlds/w<ii>.json (atomic: .tmp then os.replace), <out>/photos/w<ii>/, <out>/llm_cache/, <out>/SUMMARY.md + summary.json.
--resume skips a world whose w<ii>.json exists and parses (schema run3_geo/1); a leftover .tmp is deleted and the world rerun.

Scoring (truth_in_set, truth feasibility) is computed HERE after the world, never inside the loop (geom_loop does not import it): the set interval of every bound entity field against the true box
(geom_probe.true_box, scoring only), and the truth-backend feasibility class of the world, read from the task's YAML `truth_classes` (box_stand: MEASURED 2026-11-20, /common/users/ss5772/downloads/bimanual/2026-11-20_grasp_alternatives/01_table.md):
default_ok (default grasp reachable) | base_move (needs a pre-grasp base move) | none (a task WITH classes, world in neither list: no feasible grasp under any tried alternative) | unscored (a task with no classes).
Read every outcome against that class: a "none" world cannot deliver on any backend.  The error tables were measured on worlds 0..49: Run 3 on those worlds is IN-SAMPLE.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")                      # CPU rendering for the lab cameras / photos (the owner may set egl)
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

from world_model.v2.core import tasks as TK  # noqa: E402
from world_model.v2.core.results import finish_run_dir  # noqa: E402
from world_model.v2.runs.carry import geom_loop as GL  # noqa: E402

NOISE_SEED_BASE = 1000                      # ASSUMED: Run 3 noise seed = base + world (disjoint from the study seeds 0..3)
CLASS_NAMES = ("default_ok", "base_move", "none", "unscored")


def carry_tasks():
    """the registered carry tasks run3_geo accepts: a YAML task (envs/<task>/task.yaml) of the carry backend (it has a scene)."""
    return tuple(t.name for t in TK.TASKS.values() if t.backend == "carry" and t.scene)


def feasibility_class(i, task):
    """default_ok | base_move | none from the task's YAML truth_classes (MEASURED, see the task file); 'unscored' when the task has none."""
    sets = TK.task(task).truth_class_sets()
    if sets is None:
        return "unscored"
    ok, mv = sets
    return "default_ok" if i in ok else ("base_move" if i in mv else "none")


def parse_worlds(s):
    out = []
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:                       # "a:b" = a, a+1 .. b-1 (half open, python slice; USER 2026-12-09 spelling "--worlds 0:3")
            a, b = part.split(":", 1)
            out += list(range(int(a), int(b)))
        elif "-" in part:
            a, b = part.split("-", 1)
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def is_live(spec):
    return str(spec).split(":")[0] != "mock"


# ------------------------------------------------------------------------------------------------------------------------------ scoring (after the world, outside the loop)
def truth_in_set(rec, world, task=None):
    """-> {"<entity>.<field>": bool | None, "_n_unmatched": int, "_unmatched": [names]} over the fields of every entity that has a set; truth = geom_probe.true_box of the bound sim entity (scoring only).
    yaw compared mod pi/2 folded.  An entity with no sim binding, or whose true box cannot be read, is counted in _n_unmatched / _unmatched and each of its fields is None (unknown, never True)."""
    import numpy as np
    from world_model.v2.perception.carry import geom_probe as GP
    from world_model.v2.runs.carry import box_score as BSC
    tg = ((rec.get("geometry") or {}).get("binding") or {}).get("targets") or {}
    st = (rec.get("geometry") or {}).get("set") or {}
    if not tg or not st:
        return {}
    m, d = BSC._settled(world, task)                                  # the task's own scene (identical to the default for box_stand / box_stand: checked, geom_pos and qpos)
    out = {}
    unmatched = []
    for e in st.get("entities", []):
        sim = tg.get(e["name"])
        tb = None
        if sim is not None:
            try:
                tb = GP.true_box(m, d, sim)
            except Exception:
                tb = None
        if tb is None:
            unmatched.append(e["name"])
            for f, fd in e["fields"].items():
                if fd.get("set"):
                    out[f"{e['name']}.{f}"] = None
            continue
        if "cz" in tb and "sz" in tb:
            tb = dict(tb, top_z=float(tb["cz"]) + float(tb["sz"]) / 2)
        for f, fd in e["fields"].items():
            iv = fd.get("set")
            if not iv:
                continue
            if f not in tb:
                out[f"{e['name']}.{f}"] = None
                continue
            t = float(tb[f])
            lo, hi = float(iv[0]), float(iv[1])
            if f == "yaw":
                t = (t + np.pi / 4) % (np.pi / 2) - np.pi / 4
            out[f"{e['name']}.{f}"] = bool(lo - 1e-9 <= t <= hi + 1e-9)
    out["_n_unmatched"] = len(unmatched)
    out["_unmatched"] = unmatched
    return out


def add_scoring(rec, world):
    tis = {}
    try:
        tis = truth_in_set(rec, world, rec["task"])
    except Exception as ex:
        tis = {"_error": repr(ex)[:200]}
    vals = [v for k, v in tis.items() if not k.startswith("_")]
    n_unknown = sum(1 for v in vals if v is None)                       # None = unknown (entity or field not matched): never counted in the set
    rec["scoring"] = dict(truth_in_set=tis, n_fields=len(vals), n_in_set=sum(1 for v in vals if v is True), n_unknown=n_unknown,
                          n_unmatched=int(tis.get("_n_unmatched", 0)), unmatched=list(tis.get("_unmatched", [])), truth_feasibility_2026_11_20=feasibility_class(int(rec["world"]), rec["task"]),
                          tag="scoring only: never read by the loop; truth = geom_probe.true_box; feasibility = " + ("MEASURED 2026-11-20 grasp alternatives table" if TK.task(rec["task"]).truth_classes else "unscored (the task has no truth classes)"))
    return rec


# ------------------------------------------------------------------------------------------------------------------------------ files
def _write_atomic(path: Path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1, default=str))
    os.replace(tmp, path)


def world_path(out, i):
    return Path(out) / "worlds" / f"w{int(i):02d}.json"


def load_record(path: Path):
    """-> the record dict, or None when the file is missing / unparseable / not this schema."""
    try:
        d = json.loads(Path(path).read_text())
    except Exception:
        return None
    return d if isinstance(d, dict) and d.get("schema") == GL.SCHEMA else None


def _review_note(v):
    return None if v is None else f"DIAGNOSTIC review: base-move sweep clearance {float(v) * 1e3:g} mm"


def done_worlds(out, task=None, spec=None, noise=None, review_base_clearance_m=None, nominal=False, feedback="text", critic_spec=None):
    """-> the worlds --resume skips: a record of this schema whose outcome is not "error" (a crashed world runs again).  With task / spec / noise given, a finished record of
    another task, proposer spec, noise, scene (--nominal or drawn) or review clearance is refused (SystemExit naming the worlds): one --out folder holds one configuration."""
    done, other = set(), []
    for p in (Path(out) / "worlds").glob("w[0-9][0-9]*.json"):
        d = load_record(p)
        if d is None or d.get("outcome") == "error":
            continue
        if task is not None:
            note = _review_note(review_base_clearance_m)
            has = [a for a in d.get("assumptions") or [] if str(a).startswith("DIAGNOSTIC review: base-move sweep clearance")]
            got = (d.get("task"), (d.get("proposer") or {}).get("spec"), (d.get("geometry") or {}).get("noise"), bool(has) and any(str(a).startswith(note) for a in has) if note else not has)
            if got != (task, spec, noise, True):
                other.append(f"{p.name}: task {got[0]}, spec {got[1]}, noise {got[2]}, review clearance {'matches' if got[3] else 'differs'}")
                continue
            if (d.get("feedback", "text"), (d.get("critic") or {}).get("spec")) != (feedback, critic_spec):
                other.append(f"{p.name}: feedback {d.get('feedback', 'text')}, critic {(d.get('critic') or {}).get('spec')}")
                continue
            if bool(d.get("nominal_scene")) != bool(nominal):
                other.append(f"{p.name}: {'fixed' if d.get('nominal_scene') else 'drawn'} scene")
                continue
        done.add(int(p.stem[1:]))
    if other:
        raise SystemExit(f"--resume refused: {out} holds records of another configuration ({len(other)}): " + "; ".join(other[:3]) + "; use a new --out")
    return done


def clean_tmp(out):
    for p in (Path(out) / "worlds").glob("*.json.tmp"):
        p.unlink()


# ------------------------------------------------------------------------------------------------------------------------------ one world (also the Pool worker)
def job(args):
    """args = (task, i, gcfg dict) -> (i, outcome, refused_by, wall_s).  Builds the truth world HERE, runs the loop, scores, writes the record atomically.  Never raises."""
    task, i, gd = args
    t0 = time.time()
    try:
        from world_model.v2.envs.table_behind import worlds as SM
        nominal = bool(gd.get("nominal"))
        g = GL.GeoCfg(**{k: v for k, v in gd.items() if k != "nominal"})
        _, world = SM.behind_world(task, i, nominal=nominal)
        from world_model.v2.proposer import mock as MK
        MK.oracle_scene(nominal)                                   # the scripted proposer aims at the same scene
        rec = GL.run_world_geo(task, i, world, g)
        rec["nominal_scene"] = nominal
        add_scoring(rec, world)
    except Exception as e:
        import traceback
        rec = dict(schema=GL.SCHEMA, task=task, world=int(i), outcome="error", refused_by="error", refusal=dict(code="error", why=repr(e)[:400], phase="job", tb=traceback.format_exc()[-1500:]),
                   requests=dict(plan=dict(max=gd.get("plan_budget"), used=0, log=[]), callback=dict(max=gd.get("callback_budget"), used=0, log=[])), scoring=None, wall_s=round(time.time() - t0, 1))
    _write_atomic(world_path(gd["out_dir"], i), rec)
    return i, rec["outcome"], rec.get("refused_by"), rec.get("wall_s")


# ------------------------------------------------------------------------------------------------------------------------------ summary
def _records(out):
    return [r for r in (load_record(p) for p in sorted((Path(out) / "worlds").glob("w[0-9][0-9]*.json"))) if r is not None]


def summarize(out):
    recs = _records(out)
    rows = []
    for r in recs:
        sc = r.get("scoring") or {}
        rq = r.get("requests") or {}
        rows.append(dict(world=r["world"], outcome=r.get("outcome"), refused_by=r.get("refused_by"), plan_used=(rq.get("plan") or {}).get("used"), plan_max=(rq.get("plan") or {}).get("max"),
                         cb_used=(rq.get("callback") or {}).get("used"), wall_s=r.get("wall_s"), feasibility=sc.get("truth_feasibility_2026_11_20", feasibility_class(r["world"], r["task"])),
                         in_set=f"{sc.get('n_in_set')}/{sc.get('n_fields')}" + (f" ({sc['n_unknown']} unknown)" if sc.get("n_unknown") else "") if sc.get("n_fields") is not None else "-", guarantees=sorted({x.get("guarantee") for x in r.get("rows", []) if x.get("guarantee")}),
                         n_rows=len(r.get("rows", []))))
    by_out = Counter(x["outcome"] for x in rows)
    by_ref = Counter(x["refused_by"] for x in rows if x["refused_by"])
    by_cls = {c: Counter(x["outcome"] for x in rows if x["feasibility"] == c) for c in CLASS_NAMES}
    cfgp = Path(out) / "CONFIG.json"
    cfg = json.loads(cfgp.read_text()) if cfgp.exists() else {}
    doc = dict(n=len(rows), outcomes=dict(by_out), refused_by=dict(by_ref), by_feasibility={c: dict(v) for c, v in by_cls.items()}, rows=rows, config=cfg)
    (Path(out) / "summary.json").write_text(json.dumps(doc, indent=1, default=str))
    L = [f"# Run 3 geometry loop, task {cfg.get('task', '?')}: {Path(out).name}", "",
         f"spec `{cfg.get('spec')}` ({cfg.get('model')}, reasoning {cfg.get('reasoning')}), noise `{cfg.get('noise')}`, {len(rows)} worlds.  Prompt versions {cfg.get('prompt_version')}.",
         "Guarantee type of the admission rows is in each record (`rows[].guarantee`: proof / sampled / refuted / missing).  The error tables are MEASURED on worlds 0..49: this run is IN-SAMPLE.",
         "Examples, not rates, unless n is large.  Read each outcome against its truth-backend feasibility class (a `none` world cannot deliver on any backend).", "",
         "outcomes: " + ", ".join(f"{k} {v}" for k, v in sorted(by_out.items())), "refused_by: " + (", ".join(f"{k} {v}" for k, v in sorted(by_ref.items())) or "-"), "",
         "| class | " + " | ".join(sorted(by_out)) + " |", "|---|" + "---|" * len(by_out)]
    for c in CLASS_NAMES:
        L.append(f"| {c} | " + " | ".join(str(by_cls[c].get(k, 0)) for k in sorted(by_out)) + " |")
    L += ["", "| world | class | outcome | refused_by | plan req | cb req | truth in set | rows | guarantees | wall s |", "|---|---|---|---|---|---|---|---|---|---|"]
    ex = [r["world"] for r in recs if r.get("exact_readings")]
    if ex:
        L[2:2] = ["**TEST-ONLY exact_readings: worlds " + ", ".join(map(str, ex)) + " used the TRUE value of every field as the reading (half-width 0). Not a measurement, not a Run 3 result.**", ""]
    for x in rows:
        L.append(f"| {x['world']} | {x['feasibility']} | {x['outcome']} | {x['refused_by'] or '-'} | {x['plan_used']}/{x['plan_max']} | {x['cb_used']} | {x['in_set']} | {x['n_rows']} | {','.join(x['guarantees']) or '-'} | {x['wall_s']} |")
    (Path(out) / "SUMMARY.md").write_text("\n".join(L) + "\n")
    return doc


def _git_rev():
    """HEAD commit read from the files of the checkout (no git command)."""
    try:
        d = Path(__file__).resolve()
        for p in [d] + list(d.parents):
            g = p / ".git"
            if g.exists():
                if g.is_file():
                    gd = Path(g.read_text().split("gitdir:", 1)[1].strip())
                    gd = gd if gd.is_absolute() else (p / gd).resolve()
                else:
                    gd = g
                head = (gd / "HEAD").read_text().strip()
                if head.startswith("ref:"):
                    ref = head.split(":", 1)[1].strip()
                    for base in (gd, gd.parent.parent):
                        f = base / ref
                        if f.exists():
                            return f.read_text().strip()
                    pk = gd.parent.parent / "packed-refs"
                    if pk.exists():
                        for ln in pk.read_text().splitlines():
                            if ln.endswith(" " + ref):
                                return ln.split()[0]
                    return f"{head}"
                return head
    except Exception as e:
        return f"unknown ({e!r})"[:80]
    return "unknown"


def _feasibility_tag(task):
    sets = TK.task(task).truth_class_sets()
    if sets is None:
        return f"none measured for {task} (every world class 'unscored')"
    c = dict(TK.task(task).truth_classes)
    return f"{c['tag']} {c['src']}: default_ok {len(sets[0])}, base_move {len(sets[1])} worlds"


def write_config(out, a, gcfg_d, worlds):
    from world_model.v2.proposer.pan import llm as LLM
    from world_model.v2.proposer import prompt as PR
    info = LLM.info(a.spec)
    errp = Path(gcfg_d["err_table"]) if gcfg_d.get("err_table") else GL.err_table_path(a.noise, GL.scene_kind(a.task))
    cfg = dict(argv=sys.argv, date=datetime.datetime.now().isoformat(timespec="seconds"), git_rev=_git_rev(), task=a.task, worlds=worlds, nominal_scene=bool(a.nominal), spec=a.spec, model=info["model"], reasoning=info["reasoning"],
               backend=info["backend"], caveats=info["caveats"], prompt_version=f"{PR.PROMPT_VERSION}+{PR.GEO_PROMPT_VERSION}", noise=a.noise, noise_seed_base=a.noise_seed_base,
               noise_seeds={i: a.noise_seed_base + i for i in worlds}, budgets=dict(plan=a.plan_budget, callback=a.callback_budget), offline=bool(a.offline), procs=a.procs,
               err_table=dict(path=str(errp), sha256=GL._sha(errp) if errp.exists() else None, tag="MEASURED worlds 0..49 (in-sample for Run 3)"), assumptions=GL.assumptions_list(),
               review_base_clearance_m=gcfg_d.get("review_base_clearance_m"), planner="hpp (the only carry planner, USER 2026-12-09)", hpp_dir=gcfg_d.get("hpp_dir"),
               feasibility_tag=_feasibility_tag(a.task))
    cfg.update(feedback=gcfg_d.get("feedback") or "text")             # the EFFECTIVE mode of the run (the one GeoCfg gets)
    if cfg["feedback"] != "text":
        if gcfg_d["feedback"] == "critic":
            cfg.update(critic=dict(spec=gcfg_d.get("critic_spec"), budget=gcfg_d.get("critic_budget"), info=LLM.info(gcfg_d["critic_spec"])))
    _write_atomic(Path(out) / "CONFIG.json", cfg)
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--worlds", default="0-9")
    ap.add_argument("--spec", default="mock:geo:ok")
    ap.add_argument("--nominal", action="store_true", help="the fixed scene of the task (no drawn poses); the hidden contents are still those of the world number; recorded as nominal_scene")
    ap.add_argument("--noise", default="clean", choices=GL.NOISES)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--cache", default=None, help="LLM request cache dir (default <out>/llm_cache)")
    ap.add_argument("--noise-seed-base", type=int, default=NOISE_SEED_BASE)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--timeout-s", type=float, default=None, help="per live request")
    ap.add_argument("--plan-budget", type=int, default=8)
    ap.add_argument("--callback-budget", type=int, default=4)
    ap.add_argument("--err-table", default=None)
    ap.add_argument("--hpp-dir", default=None, help="where the HPP problems and their solution cache go (default <out>/hpp; the cache key is the problem content, so a shared dir makes a rerun a cache hit)")
    ap.add_argument("--hpp-timeout-s", type=float, default=None, help="override of the HPP solve timeout per world")
    ap.add_argument("--task", default=None, help="a registered carry task (required, except with --summarize)")
    ap.add_argument("--feedback", default=None, choices=GL.FEEDBACK_MODES,
                    help="what the actor gets after a rejection: text | typed (the failure record) | typed_images (record + failure renders) | critic (record + a second model's advice, needs --critic-spec).  Default: core/config.py (BIMANUAL_FEEDBACK, text)")
    ap.add_argument("--critic-spec", default=None, help="the critic's model spec (proposer/pan/llm.py string or mock:critic:<fixed|whatif|invalid|invented|garbage>); its cache is <cache>_critic.  Default: core/config.py (BIMANUAL_CRITIC_SPEC)")
    ap.add_argument("--critic-budget", type=int, default=None, help="critic requests per world, counted apart from --plan-budget.  Default: core/config.py (USER 2026-12-15: 8)")
    ap.add_argument("--replay-advice", action="store_true", help="evaluation only (--feedback critic): replay each advised edit through the checkers and record the verdict (core/config.py critic_replay); never shown to the actor")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--cause", default="", help="why this run exists; written to README.md")
    ap.add_argument("--no-finish", action="store_true", help=argparse.SUPPRESS)   # screen_worlds finishes the folder itself
    ap.add_argument("--review-base-clearance-m", type=float, default=None,
                    help="DIAGNOSTIC (USER 11-23): base-move sweep clearance in place of CLEARANCE_MIN (5 mm ASSUMED); recorded in CONFIG and every world record")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.summarize:
        summarize(out)
        print(f"summary: {out / 'SUMMARY.md'}", flush=True)
        return 0
    if a.task is None:
        raise SystemExit(f"--task is required (a registered carry task: {', '.join(carry_tasks())})")
    if a.task not in carry_tasks():
        raise SystemExit(f"unknown task {a.task!r}: run3_geo takes a registered carry task ({', '.join(carry_tasks())})")
    from world_model.v2.core.config import config
    cfg = config()                                                 # the one source of the actor-critic settings; a flag overrides it
    a.feedback = a.feedback or cfg.feedback
    a.critic_spec = a.critic_spec or (cfg.critic_spec if a.feedback == "critic" else None)
    a.critic_budget = int(cfg.critic_budget if a.critic_budget is None else a.critic_budget)
    if a.feedback == "critic" and not a.critic_spec:
        raise SystemExit("--feedback critic needs --critic-spec")
    if a.critic_spec and a.feedback != "critic":
        raise SystemExit("--critic-spec is used only with --feedback critic")
    if (is_live(a.spec) or (a.critic_spec and is_live(a.critic_spec))) and a.procs > 1:
        raise SystemExit(f"--procs {a.procs} refused: a live spec ({a.spec}, critic {a.critic_spec}) runs one LLM call at a time (sequential worlds)")
    worlds = parse_worlds(a.worlds)
    out.mkdir(parents=True, exist_ok=True)
    (out / "worlds").mkdir(exist_ok=True)
    clean_tmp(out)
    done = done_worlds(out, a.task, a.spec, a.noise, a.review_base_clearance_m, nominal=a.nominal, feedback=a.feedback, critic_spec=a.critic_spec) if a.resume else set()
    todo = [i for i in worlds if i not in done]
    cache = Path(a.cache) if a.cache else out / "llm_cache"
    cache.mkdir(parents=True, exist_ok=True)
    gd0 = dict(spec=a.spec, cache_dir=str(cache), offline=bool(a.offline), noise=a.noise, plan_budget=a.plan_budget, callback_budget=a.callback_budget, request_timeout_s=a.timeout_s,
               err_table=a.err_table, out_dir=str(out), task=a.task, review_base_clearance_m=a.review_base_clearance_m,
               hpp_dir=a.hpp_dir, hpp_timeout_s=a.hpp_timeout_s)
    gd0.update(feedback=a.feedback)                                # ALWAYS (also "text"): GeoCfg.feedback = None would read config().feedback, so an environment setting could turn a "text" run into another mode
    if a.feedback != "text":
        gd0.update(critic_spec=a.critic_spec, critic_budget=a.critic_budget)
        if a.replay_advice or cfg.critic_replay:
            gd0.update(replay_advice=True)
    write_config(out, a, gd0, worlds)
    jobs = [(a.task, i, dict(gd0, nominal=a.nominal, noise_seed=a.noise_seed_base + i)) for i in todo]
    print(f"run3_geo: {len(worlds)} worlds, {len(done & set(worlds))} done (resume), {len(jobs)} to run; spec {a.spec}, noise {a.noise}, procs {a.procs}", flush=True)
    if a.procs > 1 and len(jobs) > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(a.procs, maxtasksperchild=3) as pool:
            for i, oc, rb, w in pool.imap_unordered(job, jobs):
                print(f"w{i:02d}: {oc} {rb or ''} ({w} s)", flush=True)
    else:
        for j in jobs:
            i, oc, rb, w = job(j)
            print(f"w{i:02d}: {oc} {rb or ''} ({w} s)", flush=True)
    doc = summarize(out)
    print("outcomes: " + json.dumps(doc["outcomes"]) + "  refused_by: " + json.dumps(doc["refused_by"]), flush=True)
    print(f"summary: {out / 'SUMMARY.md'}", flush=True)
    if not a.no_finish:
        finish_run_dir(out, cause=a.cause)
    return 0


if __name__ == "__main__":
    sys.exit(main())
