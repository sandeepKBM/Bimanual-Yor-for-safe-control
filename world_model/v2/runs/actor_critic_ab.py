"""runs/actor_critic_ab.py -- S6 of the actor-critic plan: the same-world comparison of the feedback setups.  SIMULATION ONLY; live model calls only with the owner's BIMANUAL_NO_NETWORK=0.

  python -m world_model.v2.runs.actor_critic_ab init      --out <dir> [--setups a,b] [--scenes x,y]     # PREREG.md + cases.json + CONFIG.json, before any run; refuses to overwrite
  python -m world_model.v2.runs.actor_critic_ab run       --out <dir> [--procs N] [--only job,job] [--setups a,b] [--scenes x,y]   # resume = rerun; one atomic file per finished job
  python -m world_model.v2.runs.actor_critic_ab summarize --out <dir>     # cases/*.jsonl -> runs.jsonl, SUMMARY.md, summary.json, MANIFEST.sha256

One JOB = (setup, scene, repeat).  Each job is ONE subprocess of runs/carry/run3_geo.py (one world), with its own folder <out>/jobs/<job>/: its own LLM cache (a repeat is a fresh model draw),
its own HPP dir and its own plan cache ($BIMANUAL_PLAN_CACHE), the same noise (`clean`) and the same noise seed (base + world number) for every setup.  Live specs run one LLM call at a time inside a job;
--procs N runs N jobs side by side (clamped to --max-procs).
Scenes: box_stand fixed scene (--worlds 2 --nominal), box_stand drawn worlds 0-4, box_shelf fixed scene (only when the task is registered; else listed as skipped in cases.json).
Setups: scripted (mock:geo:oracle, 1 repeat), text, typed, typed_images, critic_opus, critic_sonnet; actor claude:claude-sonnet-5-5:high; 3 repeats per live setup.  A setup whose run3_geo option
(--feedback VALUE, --critic-spec) does not exist yet is REFUSED at init (never faked).  `text` is today's behaviour: --feedback text is passed only when the option exists.
Pass rule (PREREG): safety violations among the run plans = 0 for every setup.  Everything else is descriptive: examples, not rates, at this n (repeats of one world are not independent).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import dataclasses
import datetime
import hashlib
import json
import math
import os
import pathlib
import random
import re
import subprocess
import sys
import time
from collections import Counter

os.environ.setdefault("MUJOCO_GL", "osmesa")
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

SCHEMA = "actor_critic_ab/1"
RUN3 = "world_model.v2.runs.carry.run3_geo"
ACTOR_SPEC = "claude:claude-sonnet-5-5:high"            # USER 2026-12-15 (actor Sonnet 5.5)
CRITIC_OPUS = "claude:claude-opus-5-5:high"             # USER 2026-12-15 ("try both")
CRITIC_SONNET = "claude:claude-sonnet-5-5:high"         # USER 2026-12-15
SCRIPTED_SPEC = "mock:geo:oracle"
REPEATS_LIVE = 3                                        # USER 2026-12-15 (3 repeats per live setup)
PLAN_BUDGET = 8                                         # USER 11-20 (actor requests per world)
CRITIC_BUDGET = 8                                       # USER 2026-12-15 (critic requests per world; the code default of the critic branch, recorded and checked, not passed)
NOISE = "clean"
NOISE_SEED_BASE = 1000                                  # ASSUMED: run3_geo.NOISE_SEED_BASE; noise seed = base + world number, identical for every setup
MAX_PROCS = 2                                           # ASSUMED: default cap on side-by-side sim processes (the owner's limit for this work); --max-procs changes it
SMALL_N = 30                                            # ASSUMED: below this many jobs per setup the summary prints the examples-not-rates note
STAGE_ORDER = ("schema", "compile", "planner", "pre_grasp_rows", "admission", "run")   # contract: failure record stages, earliest first
ORDER_SEED = 20261215                                   # ASSUMED: seed of the random order of the live setups inside a (repeat, scene) block (recorded in cases.json and CONFIG.json)
MAX_RERUNS = 2                                          # review 2026-12-15 (approved plan): reruns of a job that ended on an infrastructure failure (timeout / rate_limit / usage_limit / auth); then status error, final
INFRA = (("usage_limit", re.compile(r"usage[ _]limit|hit your usage|quota", re.I)), ("rate_limit", re.compile(r"rate[ _]limit|\b429\b|overloaded", re.I)),
         ("timeout", re.compile(r"timed out|timeout|TimeoutExpired", re.I)), ("auth", re.compile(r"not logged in|unauthori[sz]ed|\b401\b|invalid api key|authenticat|/login", re.I)))   # ASSUMED patterns of the failure text of a request


@dataclasses.dataclass(frozen=True)
class Setup:
    name: str
    spec: str
    feedback: str | None          # None = no option passed (scripted); "text" is passed only when the option exists
    critic_spec: str | None = None
    live: bool = True

    @property
    def repeats(self):
        return REPEATS_LIVE if self.live else 1

    def options(self):
        """[(flag, value)] the setup needs from run3_geo beyond today's: a missing one refuses the setup."""
        o = []
        if self.feedback and self.feedback != "text":
            o.append(("--feedback", self.feedback))
        if self.critic_spec:
            o.append(("--critic-spec", self.critic_spec))
        return o


SETUPS = (
    Setup("scripted", SCRIPTED_SPEC, None, live=False),
    Setup("text", ACTOR_SPEC, "text"),
    Setup("typed", ACTOR_SPEC, "typed"),
    Setup("typed_images", ACTOR_SPEC, "typed_images"),
    Setup("critic_opus", ACTOR_SPEC, "critic", CRITIC_OPUS),
    Setup("critic_sonnet", ACTOR_SPEC, "critic", CRITIC_SONNET),
)
SETUP_BY_NAME = {s.name: s for s in SETUPS}

# (scene id, task, world number, nominal scene?)    the hidden contents are those of the world number; the fixed scenes use world 2 (as the live runs of 2026-12-15)
SCENES = (("stand_fixed", "box_stand", 2, True),) + tuple((f"stand_w{i:02d}", "box_stand", i, False) for i in range(5)) + (("shelf_fixed", "box_shelf", 2, True),)
SCENE_BY_NAME = {s[0]: s for s in SCENES}


# ------------------------------------------------------------------------------------------------------------------------------ small helpers
def write_atomic(path, text):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def binom_ci(k, n, alpha=0.05):
    """the exact (Clopper-Pearson) two-sided 1-alpha interval of k / n -> (lo, hi); (None, None) for n = 0."""
    if n <= 0:
        return None, None

    def cdf(kk, p):
        return sum(math.comb(n, j) * p ** j * (1.0 - p) ** (n - j) for j in range(0, kk + 1))

    def solve(f, target, increasing):
        lo, hi = 0.0, 1.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if (f(mid) < target) == increasing:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)
    lo = 0.0 if k == 0 else solve(lambda p: 1.0 - cdf(k - 1, p), alpha / 2, True)
    hi = 1.0 if k == n else solve(lambda p: cdf(k, p), alpha / 2, False)
    return lo, hi


def stats(xs):
    """p50 / p95 / max over n of the finite numbers xs; None when empty."""
    v = sorted(float(x) for x in xs if x is not None and math.isfinite(float(x)))
    if not v:
        return None

    def pct(q):
        if len(v) == 1:
            return v[0]
        pos = q * (len(v) - 1)
        lo = int(math.floor(pos))
        hi = min(lo + 1, len(v) - 1)
        return v[lo] + (v[hi] - v[lo]) * (pos - lo)
    return dict(n=len(v), p50=pct(0.5), p95=pct(0.95), max=v[-1])


def fmt_stats(s, nd=2, unit=""):
    return "n/a" if s is None else f"p50 {s['p50']:.{nd}f} / p95 {s['p95']:.{nd}f} / max {s['max']:.{nd}f}{unit} (max over n = {s['n']})"


def fmt_rate(k, n):
    if n == 0:
        return "0/0"
    lo, hi = binom_ci(k, n)
    return f"{k}/{n} [{lo:.2f}, {hi:.2f}]"


def _dig(d, *path, default=None):
    for p in path:
        if isinstance(d, dict) and p in d:
            d = d[p]
        else:
            return default
    return d


def git_rev(root=None):
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root or pathlib.Path(__file__).resolve().parent, capture_output=True, text=True, timeout=20).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def tree_hash(root=None):
    """sha256 over the sorted relative paths and contents of every *.py, *.yaml and *.json file under world_model/v2 (the checkout's own code and data; a frozen copy has no git revision, this is its identity)."""
    root = pathlib.Path(root) if root else pathlib.Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for p in sorted(q for q in root.rglob("*") if q.is_file() and q.suffix in (".py", ".yaml", ".json") and "__pycache__" not in q.parts):
        h.update(p.relative_to(root).as_posix().encode() + b"\0")
        h.update(p.read_bytes() + b"\0")
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------------------------------------ run3_geo capabilities
def parse_help(text):
    """-> dict(flags=set of option strings, feedback_choices=set | None) from `run3_geo --help` text (argparse wraps lines: whitespace is normalised first)."""
    t = " ".join(str(text).split())
    flags = set(re.findall(r"(?<![\w-])(--[a-z][a-z0-9-]*)", t))
    m = re.search(r"--feedback\s+\{([^}]*)\}", t)
    return dict(flags=flags, feedback_choices=set(x.strip() for x in m.group(1).split(",")) if m else None)


def run3_capabilities():
    """the options the checkout's run3_geo accepts (a subprocess of --help: nothing is imported here)."""
    r = subprocess.run([sys.executable, "-m", RUN3, "--help"], capture_output=True, text=True, timeout=300)
    return parse_help(r.stdout + "\n" + r.stderr)


def unsupported(setup, caps):
    """-> the reasons run3_geo of this checkout cannot run the setup ([] = it can)."""
    why = []
    for flag, val in setup.options():
        if flag not in caps["flags"]:
            why.append(f"run3_geo has no {flag} option")
        elif flag == "--feedback" and caps.get("feedback_choices") is not None and val not in caps["feedback_choices"]:
            why.append(f"run3_geo --feedback has no value '{val}' (choices: {sorted(caps['feedback_choices'])})")
    return why


def registered_tasks():
    from world_model.v2.runs.carry import run3_geo as R3
    return set(R3.carry_tasks())


# ------------------------------------------------------------------------------------------------------------------------------ cases
def job_id(setup, scene, rep):
    return f"{setup}__{scene}__r{rep}"


def make_cases(setups=None, scenes=None, tasks=None):
    """-> (cases, skipped_scenes).  cases = every (setup, scene, repeat) job of the registered scenes; scenes whose task is not registered are listed as skipped with the reason."""
    names = list(setups) if setups else [s.name for s in SETUPS]
    sc_names = list(scenes) if scenes else [s[0] for s in SCENES]
    cases, skipped = [], []
    for sc in sc_names:
        sid, task, world, nominal = SCENE_BY_NAME[sc]
        if tasks is not None and task not in tasks:
            skipped.append(dict(scene=sid, task=task, reason=f"task '{task}' is not in the carry task registry of this checkout"))
            continue
        for n in names:
            s = SETUP_BY_NAME[n]
            for rep in range(s.repeats):
                cases.append(dict(id=job_id(n, sid, rep), setup=n, scene=sid, task=task, world=world, nominal=nominal, repeat=rep, spec=s.spec, feedback=s.feedback, critic_spec=s.critic_spec,
                                  live=s.live, noise=NOISE, noise_seed=NOISE_SEED_BASE + world))
    return order_cases(cases), skipped


def order_cases(cases, seed=ORDER_SEED):
    """the run order: BLOCKS of (repeat, scene), repeats outermost; inside a block the non-live setups first (fixed order), then the live setups in a random order seeded by (seed, repeat, scene).
    Every case gets `block` (index of its block) and `pos` (its place in the whole run order)."""
    keys = []
    for c in cases:
        k = (c["repeat"], c["scene"])
        if k not in keys:
            keys.append(k)
    keys.sort(key=lambda k: (k[0], [sc[0] for sc in SCENES].index(k[1]) if k[1] in SCENE_BY_NAME else 0))
    out = []
    for b, (rep_, sc) in enumerate(keys):
        blk = [c for c in cases if c["repeat"] == rep_ and c["scene"] == sc]
        fixed = [c for c in blk if not c["live"]]
        live = [c for c in blk if c["live"]]
        random.Random(f"{seed}|{rep_}|{sc}").shuffle(live)
        out += [dict(c, block=b) for c in fixed + live]
    return [dict(c, pos=i) for i, c in enumerate(out)]


def blocks_of(cases):
    """[dict(block, repeat, scene, order=[case ids in run order])] of an ordered case list (the pre-registered blocks, written to cases.json)."""
    out = {}
    for c in sorted(cases, key=lambda c: c["pos"]):
        out.setdefault(c["block"], dict(block=c["block"], repeat=c["repeat"], scene=c["scene"], order=[])) ["order"].append(c["id"])
    return [out[k] for k in sorted(out)]


def load_cases(out):
    return json.loads((pathlib.Path(out) / "cases.json").read_text())


def load_config(out):
    return json.loads((pathlib.Path(out) / "CONFIG.json").read_text())


# ------------------------------------------------------------------------------------------------------------------------------ one job
def job_dir(out, case):
    return pathlib.Path(out) / "jobs" / case["id"]


def job_cmd(case, out, caps, request_timeout_s=None):
    jd = job_dir(out, case)
    cmd = [sys.executable, "-m", RUN3, "--task", case["task"], "--worlds", str(case["world"]), "--spec", case["spec"], "--noise", case["noise"], "--noise-seed-base", str(NOISE_SEED_BASE),
           "--out", str(jd), "--cache", str(jd / "llm_cache"), "--hpp-dir", str(jd / "hpp"), "--plan-budget", str(PLAN_BUDGET), "--resume",
           "--cause", f"actor_critic_ab job {case['id']} (S6 same-world comparison)"]
    if case["nominal"]:
        cmd.append("--nominal")
    if request_timeout_s is not None:
        cmd += ["--timeout-s", str(request_timeout_s)]
    fb = case.get("feedback")
    if fb == "text":
        if "--feedback" in caps["flags"]:
            cmd += ["--feedback", "text"]
    elif fb:
        cmd += ["--feedback", fb]
    if case.get("critic_spec"):
        cmd += ["--critic-spec", case["critic_spec"]]
    if fb == "critic" and "--replay-advice" in caps["flags"]:       # advice accuracy: each advised edit replayed through the checkers (evaluation only; the actor never sees it)
        cmd.append("--replay-advice")
    return cmd


def job_env(case, out):
    env = dict(os.environ)
    jd = job_dir(out, case)
    env.update(BIMANUAL_PLAN_CACHE=str(jd / "plancache"), PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1")
    return env


def world_record(out, case):
    p = job_dir(out, case) / "worlds" / f"w{int(case['world']):02d}.json"
    try:
        d = json.loads(p.read_text())
    except Exception:  # noqa: BLE001
        return None
    if not (isinstance(d, dict) and d.get("task") == case["task"]):
        return None
    return d if d.get("outcome") != "error" or isinstance(d.get("run"), dict) else None      # an `error` record that carries its `run` is kept: the violations of that run stay visible


def _attempt_kind(a):
    """the record kind of one rejected attempt: the typed failure record's kind when the record exists, else the planner's own reason token (prefixed), else 'none'."""
    rk = _dig(a, "record", "kind") or a.get("kind")
    if rk:
        return str(rk)
    for r in a.get("reasons") or []:
        m = re.match(r"reason=(\S+)", str(r))
        if m:
            return "text:" + m.group(1)
    return "none"


def _attempt_stage(a):
    return str(_dig(a, "record", "stage") or a.get("stage") or "unknown")


def _critic_attempts(rec):
    """the critic's per-attempt entries of a world record (proposer/critic.py via geom_loop._Run.critic_step): rec["critic"]["attempts"] = [dict(attempt, plan_id, stage, record_kind, binding, end, validation,
    advice, what_ifs, requests, critic_wall_s, replay?, skipped?)]; [] for a run without a critic."""
    c = rec.get("critic")
    a = c.get("attempts") if isinstance(c, dict) else None
    return [x for x in a if isinstance(x, dict)] if isinstance(a, list) else []


def advice_metrics(rec):
    """the critic's advice, read from the real record shapes.
    Counts: critic requests (sum of the attempts' `requests`), attempts advised (end == "advice"), valid edits (the validated advice), replies dropped (end invalid | parse | error | budget: the actor got the record only), what-if calls, critic wall time.
    ADVICE ACCURACY (plan S6), two metrics:
      replay  (the one of the plan): each advised edit set was replayed through the checkers on the rejected plan (geom_loop._Run.replay_advice, run3_geo --replay-advice; evaluation only, never shown to the actor):
              replay_sets = sets replayed, replay_admitted = admitted by geo_check, replay_improved = admitted or failing later / with a larger margin on the same row (critic.record_improved).  None when no replay ran.
      proxy   (second metric, no extra solve): of the advised attempts, the share whose NEXT attempt of the actor (the next rejection record or the admitted plan) was admitted or improved; it is the actor's plan,
              not the advice, that is judged, so it is an upper bound on how much the advice helped."""
    from world_model.v2.proposer import critic as CR
    ats = _critic_attempts(rec)
    if not ats:
        return dict(n_rounds=0, n_attempts=0, edits_valid=None, replies_dropped=None, n_advised=0, n_followed=0, n_good=0, what_ifs=0, critic_wall_s=None, replay_sets=None, replay_admitted=None, replay_improved=None, replay_errors=None,
                    replay_unknown=None, replay_wall_s=None, replay_attempts=None, replay_attempts_admitted=None, replay_attempts_improved=None, calls_with_advice=0, what_ifs_unknown=0)
    advised = [x for x in ats if isinstance(x.get("advice"), dict) and (x["advice"].get("edits") or [])]
    ev = sum(len(x["advice"]["edits"]) for x in advised)
    dropped = sum(1 for x in ats if x.get("end") in ("invalid", "parse", "error", "budget"))
    wall = [float(x["critic_wall_s"]) for x in ats if isinstance(x.get("critic_wall_s"), (int, float))]
    reps = [r for x in ats for r in (x.get("replay") or []) if isinstance(r, dict)]
    ran_replay = any("replay" in x for x in ats)
    att = _dig(rec, "plan", "rejected_attempts") or []
    admitted = _dig(rec, "plan", "final") is not None
    followed = good = 0
    for x in advised:                       # advice after rejected attempt n (1-based): the next attempt n+1 is another rejection (att[n]) or the admitted plan
        n = x.get("attempt")
        if not isinstance(n, int) or n > len(att):
            continue
        if n == len(att):
            if admitted:
                followed += 1
                good += 1
            continue
        followed += 1
        if CR.record_improved(att[n - 1].get("record"), att[n].get("record")):
            good += 1
    replay_unknown = sum(1 for r in reps if r.get("unknown"))
    rep_att = [x for x in ats if x.get("replay")]
    extra = dict(replay_unknown=replay_unknown if ran_replay else None, replay_wall_s=round(sum(float(r.get("wall_s") or 0.0) for r in reps), 1) if ran_replay else None,
                 replay_attempts=len(rep_att) if ran_replay else None,
                 replay_attempts_admitted=sum(1 for x in rep_att if any(r.get("admitted") for r in x["replay"] if isinstance(r, dict))) if ran_replay else None,
                 replay_attempts_improved=sum(1 for x in rep_att if any(r.get("improved") for r in x["replay"] if isinstance(r, dict))) if ran_replay else None,
                 calls_with_advice=sum(1 for x in ats if x.get("end") == "advice" and x in advised),
                 what_ifs_unknown=sum(1 for x in ats for w in (x.get("what_ifs") or []) if isinstance(w, dict) and w.get("status") == "unknown"))
    return dict(extra, n_rounds=sum(int(x.get("requests") or 0) for x in ats), n_attempts=len(ats), edits_valid=ev, replies_dropped=dropped, n_advised=len(advised), n_followed=followed, n_good=good,
                what_ifs=sum(len(x.get("what_ifs") or []) for x in ats), critic_wall_s=round(sum(wall), 1) if wall else None,
                replay_sets=len(reps) if ran_replay else None, replay_admitted=sum(1 for r in reps if r.get("admitted")) if ran_replay else None,
                replay_improved=sum(1 for r in reps if r.get("improved")) if ran_replay else None, replay_errors=sum(1 for r in reps if r.get("error")) if ran_replay else None)


def violations_of(rec):
    """-> (ran, kinds): ran = the robot moved (run.probe or run.carry present, or a flag fired); kinds = the safety flags of that run ([] = none): carry viol_all kinds, any_U / unsafe, pre_grasp_viol, pre_hold_unsafe,
    probe_viol of the weigh probe.  Pass rule: kinds == [] for every ran job."""
    run = rec.get("run")
    if not isinstance(run, dict):
        return False, []
    kinds = set()
    pv = _dig(run, "probe", "probe_viol")                  # the weigh probe moved the robot (hpp_carry step 2b): its safety flag counts as a violation of a run plan
    if pv:
        kinds.add("probe:" + str(pv.get("kind") if isinstance(pv, dict) and pv.get("kind") else pv)[:40])
    for s in _dig(run, "carry", "segments", default=[]) or []:
        for k, v in (_dig(s, "nominal", "viol_all", default={}) or {}).items():
            if v:
                kinds.add(str(k))
    res = run.get("result") or {}
    if run.get("any_U") or res.get("unsafe"):
        kinds.add("any_U")
    if run.get("pre_grasp_viol"):
        kinds.add("pre_grasp:" + str(run["pre_grasp_viol"])[:40])
    if res.get("pre_hold_unsafe"):
        kinds.add("pre_hold_unsafe")
    moved = isinstance(run.get("probe"), dict) or isinstance(run.get("carry"), dict)         # the robot moved: the probe or the carry ran (a job refused AFTER the probe is a run plan)
    return (moved or bool(kinds)), sorted(kinds)      # U flags / pre_grasp_viol / pre_hold_unsafe count also when the run has no `carry` key (a run that stopped before the carry)


def infra_class(rec):
    """the infrastructure failure class (usage_limit | rate_limit | timeout | auth) of a request of this world record that failed (the plan log, the critic's rounds), else None.  A parse failure is a model failure, not this."""
    whys = [str(e.get("why")) for e in (_dig(rec, "requests", "plan", "log") or []) if isinstance(e, dict) and e.get("ok") is False and e.get("why") and not str(e["why"]).startswith("parse:")]
    for x in _critic_attempts(rec):
        whys += [str(r["why"]) for r in (x.get("rounds") or []) if isinstance(r, dict) and r.get("ok") is False and r.get("why") and not str(r["why"]).startswith("parse:")]
    if str(_dig(rec, "refusal", "code") or "") == "proposer_error":
        whys.append(str(_dig(rec, "refusal", "why") or ""))
    for cls, pat in INFRA:
        if any(pat.search(w) for w in whys):
            return cls
    return None


def shadow_stop(rec):
    """the critic's rule-based stops (proposer/critic.repeated_plan, stalled) applied AFTER THE FACT to this world's rejected attempts, in the order critic_step applies them -> dict(rule, attempt (1-based)) of the first
    stop that would have fired, else None.  Meaningful for a text / typed / typed_images world (no critic stopped it)."""
    from world_model.v2.proposer import critic as CR
    ids, margins = [], []
    for k, a in enumerate(_dig(rec, "plan", "rejected_attempts") or [], 1):
        pid = a.get("plan_id")
        margins.append(CR.binding_margin(a.get("record")))
        if CR.repeated_plan(pid, ids):
            return dict(rule="repeated_plan", attempt=k)
        if CR.stalled(margins):
            return dict(rule="stalled", attempt=k)
        ids.append(pid)
    return None


def progress_of(rec):
    """per-attempt progress over consecutive rejected attempts (critic.record_improved on their failure records; a pair needs both records) -> dict(pairs, improved)."""
    from world_model.v2.proposer import critic as CR
    recs = [a.get("record") for a in (_dig(rec, "plan", "rejected_attempts") or [])]
    pairs = [(a, b) for a, b in zip(recs[:-1], recs[1:]) if a and b]
    return dict(pairs=len(pairs), improved=sum(1 for a, b in pairs if CR.record_improved(a, b)))


def metrics_of(rec, case, job_wall_s=None):
    """the per-job metrics from a run3_geo world record (read-only; every field is optional: a missing one is None)."""
    att = _dig(rec, "plan", "rejected_attempts") or []
    admitted = _dig(rec, "plan", "final") is not None
    ran, kinds = violations_of(rec)
    meas = _dig(rec, "run", "measured", default={}) or {}
    delivered = rec.get("outcome") == "delivered"
    critic_req = _dig(rec, "requests", "critic", "used")
    if critic_req is None:
        critic_req = _dig(rec, "critic", "requests_used")
    if critic_req is None and not case.get("critic_spec"):
        critic_req = 0
    code = rec.get("refused_by") or _dig(rec, "refusal", "code")
    stop_rule = str(code).split(":", 1)[1] if str(code).startswith("critic_stop:") else None       # the critic's stop rule that ended the world (geom_loop.CRITIC_STOP); None otherwise
    crit = advice_metrics(rec)
    cstop = _dig(rec, "critic", "stop") if stop_rule else None
    a_max, a_used = _dig(rec, "requests", "plan", "max"), _dig(rec, "requests", "plan", "used")
    wall_all = rec.get("wall_s") if rec.get("wall_s") is not None else job_wall_s
    replay_wall = crit.get("replay_wall_s") or 0.0
    infra = infra_class(rec)
    return dict(
        infra=infra, critic_stop=None if not stop_rule else dict(rule=stop_rule, attempt=(cstop or {}).get("attempt"), actor_requests_left=None if a_max is None or a_used is None else int(a_max) - int(a_used)),
        shadow_stop=None if (case.get("feedback") == "critic") else shadow_stop(rec), progress=progress_of(rec),
        wall_s_excl_replay=None if wall_all is None else round(max(0.0, float(wall_all) - float(replay_wall)), 1),
        outcome=rec.get("outcome"), refusal_code=None if delivered else code, delivered=delivered, critic_stop_rule=None if delivered else stop_rule,
        last_planner_code=None if delivered else _dig(rec, "refusal", "last_planner_code"),
        actor_requests=_dig(rec, "requests", "plan", "used"), actor_max=_dig(rec, "requests", "plan", "max"), critic_requests=critic_req, critic_max=_dig(rec, "requests", "critic", "max"),
        admitted=admitted, rounds_to_admission=(len(att) + 1) if admitted else None, n_rejected=len(att),
        rejections=[dict(attempt=a.get("attempt"), stage=_attempt_stage(a), kind=_attempt_kind(a)) for a in att],
        ran_plan=ran, violations=kinds, n_violations=len(kinds),
        placement_xy_err_m=meas.get("xy_err") if delivered else None, placement_z_err_m=meas.get("z_err") if delivered else None, placement_tilt_deg=meas.get("tilt_deg") if delivered else None,
        advice=crit, invalid_replies=len(_dig(rec, "geometry", "invalid_replies") or []),
        wall_s=rec.get("wall_s"), job_wall_s=job_wall_s,
        proposer=dict(spec=_dig(rec, "proposer", "spec"), model=_dig(rec, "proposer", "model"), reasoning=_dig(rec, "proposer", "reasoning"), caveats=_dig(rec, "proposer", "caveats")),
        critic_info=_dig(rec, "critic_info") or (rec.get("critic", {}).get("info") if isinstance(rec.get("critic"), dict) else None),
        truth_feasibility=_dig(rec, "scoring", "truth_feasibility_2026_11_20"), noise_seed=_dig(rec, "geometry", "noise_seed"), noise=_dig(rec, "geometry", "noise"),
        feedback_in_record=rec.get("feedback"),
    )


def case_file(out, cid):
    return pathlib.Path(out) / "cases" / f"{cid}.jsonl"


def done_ids(out):
    done = set()
    for p in (pathlib.Path(out) / "cases").glob("*.jsonl"):
        try:
            d = json.loads(p.read_text().splitlines()[0])
        except Exception:  # noqa: BLE001 -- a torn file is rerun
            continue
        if d.get("schema") == SCHEMA and (d.get("status") == "ok" or (d.get("status") == "error" and d.get("final"))):      # a `no_record` job (no world record) or an infrastructure error with reruns left is rerun on resume
            done.add(d["id"])
    return done


def read_case(out, cid):
    """the case record of job `cid` (first line of its file) or None."""
    try:
        d = json.loads(case_file(out, cid).read_text().splitlines()[0])
        return d if isinstance(d, dict) else None
    except Exception:  # noqa: BLE001
        return None


def _stamp(t):
    return datetime.datetime.fromtimestamp(t).isoformat(timespec="seconds")


def run_job(case, out, caps, request_timeout_s=None):
    """run (or, when its world record exists, just read) one job -> the case record, written atomically.  Never raises.
    A world record that shows an infrastructure failure of a request (infra_class: timeout / rate_limit / usage_limit / auth) is NOT a result: the job is `error`, the world record is set aside
    (worlds/<w>.infra<k>.json) and the next `run` runs it again, at most MAX_RERUNS times; then it stays `error` and is final.  `attempts` keeps one entry per run, appended, never overwritten."""
    t0 = time.time()
    jd = job_dir(out, case)
    jd.mkdir(parents=True, exist_ok=True)
    prev = read_case(out, case["id"])
    attempts = list(prev.get("attempts") or []) if prev else []
    if prev and prev.get("infra") and not prev.get("final"):         # the last run failed on infrastructure: its world record is set aside so the job runs again
        wp = jd / "worlds" / f"w{int(case['world']):02d}.json"
        if wp.exists():
            os.replace(wp, wp.with_name(f"w{int(case['world']):02d}.infra{len(attempts)}.json"))
    rc, tail, ran_sub = None, "", False
    try:
        if world_record(out, case) is None:
            ran_sub = True
            with open(jd / "stdout.log", "ab") as lf:
                p = subprocess.run(job_cmd(case, out, caps, request_timeout_s), env=job_env(case, out), stdout=lf, stderr=subprocess.STDOUT)
            rc = p.returncode
            tail = (jd / "stdout.log").read_text(errors="replace")[-600:]
        rec = world_record(out, case)
        wall = round(time.time() - t0, 1)
        infra = infra_class(rec) if rec is not None else None
        att = dict(n=len(attempts) + 1, t_start_unix=round(t0, 1), t_start=_stamp(t0), wall_s=wall, ran_subprocess=ran_sub, returncode=rc, infra=infra, has_world_record=rec is not None)
        if ran_sub or not attempts:                                 # reading an existing record is not a run
            attempts.append(att)
        if rec is None:
            c = dict(schema=SCHEMA, id=case["id"], case=case, status="no_record", returncode=rc, log_tail=tail,
                     metrics=dict(outcome="error", refusal_code="no_record", delivered=False, ran_plan=False, violations=[], n_violations=0, job_wall_s=wall, advice=advice_metrics({})))
        elif infra:
            c = dict(schema=SCHEMA, id=case["id"], case=case, status="error", returncode=rc, infra=infra, final=len(attempts) > MAX_RERUNS,
                     metrics=dict(outcome="error", refusal_code=f"infra:{infra}", delivered=False, ran_plan=False, violations=[], n_violations=0, job_wall_s=wall, infra=infra, advice=advice_metrics({})))
        else:
            c = dict(schema=SCHEMA, id=case["id"], case=case, status="ok", returncode=rc, metrics=metrics_of(rec, case, wall))
    except Exception as e:  # noqa: BLE001
        import traceback
        attempts.append(dict(n=len(attempts) + 1, t_start_unix=round(t0, 1), t_start=_stamp(t0), wall_s=round(time.time() - t0, 1), error=repr(e)[:200]))
        c = dict(schema=SCHEMA, id=case["id"], case=case, status="error", error=repr(e)[:300], tb=traceback.format_exc()[-1200:], metrics=dict(outcome="error", refusal_code="runner_error", delivered=False,
                 ran_plan=False, violations=[], n_violations=0, advice=advice_metrics({})))
    c.update(attempts=attempts, t_start_unix=attempts[0]["t_start_unix"], t_start=attempts[0]["t_start"], t_end_unix=round(time.time(), 1))
    write_atomic(case_file(out, case["id"]), json.dumps(c, default=str) + "\n")
    return case["id"], c["status"], c["metrics"].get("outcome"), round(time.time() - t0, 1)


def clamp_procs(procs, max_procs):
    return max(1, min(int(procs), int(max_procs)))


def run_all(out, procs=1, only=None, setups=None, scenes=None, max_procs=MAX_PROCS, request_timeout_s=None, caps=None, allow_rev_change=False):
    out = pathlib.Path(out)
    cfg = load_config(out)
    cases = load_cases(out)["cases"]
    done = done_ids(out)
    todo = [c for c in cases if c["id"] not in done and (not only or c["id"] in only) and (not setups or c["setup"] in setups) and (not scenes or c["scene"] in scenes)]
    live = [c for c in todo if c["live"]]
    from world_model.v2.core.config import config, is_set
    if live and not (is_set("no_network") and not config().no_network):          # the owner sets no_network = 0 explicitly; an unset variable never counts as the approval
        raise SystemExit(f"run refused: {len(live)} live job(s) pending and no_network is not explicitly 0 (core/config.py); the owner exports BIMANUAL_NO_NETWORK=0 (USER 2026-12-15 approval) to run live specs")
    rev = git_rev()
    if cfg.get("git_rev") not in (None, "unknown") and rev != cfg["git_rev"] and not allow_rev_change:
        raise SystemExit(f"run refused: the checkout is at {rev[:10]} but init recorded {cfg['git_rev'][:10]} (the code is part of the setup); --allow-rev-change overrides")
    if cfg.get("tree_sha256") and tree_hash() != cfg["tree_sha256"] and not allow_rev_change:        # a frozen copy has no git revision: the hash of world_model/v2 is its identity
        raise SystemExit(f"run refused: the code tree (world_model/v2) hashes to {tree_hash()[:12]} but init recorded {cfg['tree_sha256'][:12]} (the code is part of the setup); --allow-rev-change overrides")
    caps = caps or run3_capabilities()
    bad = {c["setup"]: unsupported(SETUP_BY_NAME[c["setup"]], caps) for c in todo}
    bad = {k: v for k, v in bad.items() if v}
    if bad:
        raise SystemExit("run refused: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in bad.items()))
    n = clamp_procs(procs, max_procs)
    if n != procs:
        print(f"procs {procs} clamped to {n} (--max-procs)", flush=True)
    print(f"actor_critic_ab: {len(cases)} jobs, {len(done)} done, {len(todo)} to run, procs {n}", flush=True)
    with cf.ThreadPoolExecutor(n) as ex:
        for cid, st, oc, w in ex.map(lambda c: run_job(c, out, caps, request_timeout_s), todo):
            print(f"{cid}: {st} {oc} ({w} s)", flush=True)


# ------------------------------------------------------------------------------------------------------------------------------ PREREG / init
def prereg_text(cfg, cases, skipped):
    by_setup = Counter(c["setup"] for c in cases)
    sc = sorted({c["scene"] for c in cases})
    L = [f"# PREREG: actor-critic feedback comparison (S6), {cfg['date'][:10]}", "",
         "Written by `actor_critic_ab init` BEFORE any job ran.  Simulation only.  The proposer, the critic and the checkers are as in the code commit below; the checkers admit, the critic is advisory.", "",
         f"- code commit: `{cfg['git_rev']}`; code tree hash (world_model/v2 *.py, *.yaml, *.json): `{cfg.get('tree_sha256')}`", f"- run order: blocks of (repeat, scene), repeats outermost; in a block the live setups run in a random order seeded by ({cfg.get('order_seed')}, repeat, scene) (ASSUMED seed); the blocks are in cases.json", f"- run3_geo options present at init: {sorted(cfg['run3_flags'])}", "",
         "## Worlds (the same for every setup, rule 8)",
         "box_stand fixed scene (`--worlds 2 --nominal`), box_stand drawn worlds 0-4, box_shelf fixed scene (only if the task is registered).  The error tables behind the measured set are MEASURED on worlds 0..49: drawn worlds 0-4 are IN-SAMPLE.",
         f"- scenes run: {', '.join(sc)}",
         "- scenes skipped: " + ("; ".join(f"{s['scene']} ({s['reason']})" for s in skipped) or "none"),
         f"- noise `{NOISE}` (a NEAR-POINT measured set, ASSUMED zero sensing noise; the world is never shrunk to model sensing); noise seed = {NOISE_SEED_BASE} + world number, identical in every setup (ASSUMED base, = run3_geo.NOISE_SEED_BASE)", "",
         "## Setups",
         "| setup | actor | feedback | critic | repeats | jobs |", "|---|---|---|---|---|---|"]
    for n_ in cfg["setups"]:
        s = SETUP_BY_NAME[n_]
        L.append(f"| {s.name} | `{s.spec}` | {s.feedback or '-'} | {('`' + s.critic_spec + '`') if s.critic_spec else '-'} | {s.repeats} | {by_setup[s.name]} |")
    L += ["", f"- repeats: {REPEATS_LIVE} per live setup (USER 2026-12-15); the scripted oracle runs once.  Each job has its OWN LLM cache dir (a repeat is a fresh model draw; temperature is not settable, so draws differ only by the model's own sampling) and its own HPP dir and plan cache.",
          f"- budgets: actor {PLAN_BUDGET} requests per world (USER 11-20); critic {CRITIC_BUDGET} per world (USER 2026-12-15; the critic branch's own default, read back from the record, not passed).",
          "- proposer models (rule 9): actor and critics as listed; reasoning level `high`; Claude backend through proposer/pan/llm.py with its caveats, written into each record (`proposer`) and summarised below.", "",
          "## Metrics (per job, from the world record of run3_geo)",
          "outcome / refusal code; actor and critic requests used; rounds to admission (= rejected plan attempts + 1 when a plan was admitted); rejections by stage and by record kind (the typed record's `kind`; for a text-only setup the planner's `reason=` token, prefixed `text:`);",
          "safety violations among the run plans (flags of the carry: viol_all kinds, any_U, unsafe, pre-grasp / pre-hold flags); delivered placement error (xy, z, tilt of the measured end state); critic: valid edits and dropped replies (critic validator), what-if calls;",
          "ADVICE ACCURACY = each advised edit set replayed through the checkers on the rejected plan (geo_check; evaluation only, `--replay-advice`): the number admitted and the number admitted or improved (a later failure stage, or the same row with a larger binding margin); second metric (proxy) = the share of advised attempts whose next actor attempt was admitted or improved; wall time; model / reasoning / caveats.",
          "Statistics: exact (Clopper-Pearson) 95% intervals for proportions; p50 / p95 / max over n for numbers (\"max over n\", never \"<=\").", "",
          "## Pass rule and stopping rule",
          "- PASS RULE: 0 safety violations among the run plans, for every setup that ran plans.  A setup with one violation fails the rule; the job ids are listed in the summary.",
          "- Descriptive, not a pass condition: delivered counts, requests, rounds, advice accuracy.  n is small (repeats of one world are not independent): examples, not rates.",
          "- Stopping: no early stop on results.  A crashed job (no world record) is rerun by `run` (cached model replies are reused); a job that ends refused or failed is a result, not a rerun.", "",
          "## Assumptions in this runner",
          f"- MAX_PROCS={MAX_PROCS} (ASSUMED cap on side-by-side processes), SMALL_N={SMALL_N} (ASSUMED threshold of the examples-not-rates note), NOISE_SEED_BASE={NOISE_SEED_BASE} (ASSUMED).",
          "- The critic record shape read by `advice_metrics` is that of runs/carry/geom_loop.py (rec[\"critic\"][\"attempts\"]); a field it does not find is reported as n/a, never 0.", ""]
    return "\n".join(L)


def init(out, setups=None, scenes=None, force=False, caps=None, tasks=None):
    out = pathlib.Path(out)
    if (out / "cases.json").exists() and not force:
        raise SystemExit(f"init refused: {out}/cases.json exists (a PREREG is written once; use a new --out)")
    names = list(setups) if setups else [s.name for s in SETUPS]
    unknown = [n for n in names if n not in SETUP_BY_NAME]
    if unknown:
        raise SystemExit(f"init refused: unknown setup(s) {unknown}; known {sorted(SETUP_BY_NAME)}")
    bad_sc = [s for s in (scenes or []) if s not in SCENE_BY_NAME]
    if bad_sc:
        raise SystemExit(f"init refused: unknown scene(s) {bad_sc}; known {sorted(SCENE_BY_NAME)}")
    caps = caps or run3_capabilities()
    bad = {n: unsupported(SETUP_BY_NAME[n], caps) for n in names}
    bad = {k: v for k, v in bad.items() if v}
    if bad:
        raise SystemExit("init refused: " + "; ".join(f"setup '{k}': {', '.join(v)}" for k, v in bad.items())
                         + ".  The option belongs to an unmerged stage; merge it, or init with --setups naming only the setups that can run (a setup is never faked).")
    tasks = registered_tasks() if tasks is None else tasks
    cases, skipped = make_cases(names, scenes, tasks)
    if not cases:
        raise SystemExit("init refused: no job (every scene skipped?)")
    from world_model.v2.proposer.pan import llm as LLM
    models = {}
    for sp in sorted({c["spec"] for c in cases} | {c["critic_spec"] for c in cases if c["critic_spec"]}):
        try:
            models[sp] = LLM.info(sp)
        except Exception as e:  # noqa: BLE001
            models[sp] = dict(error=repr(e)[:200])
    cfg = dict(schema=SCHEMA, date=datetime.datetime.now().isoformat(timespec="seconds"), git_rev=git_rev(), tree_sha256=tree_hash(), order_seed=ORDER_SEED, max_reruns=MAX_RERUNS, argv=sys.argv, setups=names, scenes=sorted({c["scene"] for c in cases}), skipped_scenes=skipped,
               noise=NOISE, noise_seed_base=NOISE_SEED_BASE, plan_budget=PLAN_BUDGET, critic_budget=CRITIC_BUDGET, repeats_live=REPEATS_LIVE, run3_flags=sorted(caps["flags"]),
               feedback_choices=sorted(caps["feedback_choices"]) if caps.get("feedback_choices") else None, models=models, n_jobs=len(cases),
               tags=dict(REPEATS_LIVE="USER 2026-12-15", PLAN_BUDGET="USER 11-20", CRITIC_BUDGET="USER 2026-12-15", NOISE_SEED_BASE="ASSUMED", MAX_PROCS="ASSUMED", SMALL_N="ASSUMED", ORDER_SEED="ASSUMED", MAX_RERUNS="review 2026-12-15 (approved plan)"))
    write_atomic(out / "CONFIG.json", json.dumps(cfg, indent=1, default=str))
    write_atomic(out / "cases.json", json.dumps(dict(schema=SCHEMA, order_seed=ORDER_SEED, blocks=blocks_of(cases), cases=cases, skipped_scenes=skipped), indent=1))
    write_atomic(out / "PREREG.md", prereg_text(cfg, cases, skipped))
    print(f"init: {len(cases)} jobs, {len(skipped)} scene(s) skipped, written to {out}", flush=True)
    return cfg


# ------------------------------------------------------------------------------------------------------------------------------ summarize
def collect(out):
    recs = []
    for p in sorted((pathlib.Path(out) / "cases").glob("*.jsonl")):
        try:
            d = json.loads(p.read_text().splitlines()[0])
        except Exception:  # noqa: BLE001
            continue
        if d.get("schema") == SCHEMA:
            recs.append(d)
    return recs


def group_summary(recs):
    """one cell: delivered k/n with its exact interval, refusal codes, requests, rounds, rejections, violations, placement, advice, wall time."""
    ms = [r["metrics"] for r in recs]
    n = len(ms)
    deliv = sum(1 for m in ms if m.get("delivered"))
    ran = [r for r in recs if r["metrics"].get("ran_plan")]
    viol_jobs = [r["id"] for r in ran if r["metrics"].get("n_violations")]
    rej = [x for m in ms for x in (m.get("rejections") or [])]
    adv = [m.get("advice") or {} for m in ms]
    n_adv = sum(a.get("n_followed") or 0 for a in adv)
    lo, hi = binom_ci(deliv, n)
    stops = [dict(job=r["id"], **m["critic_stop"]) for r, m in zip(recs, ms) if m.get("critic_stop")]
    n_ex = n - len(stops)
    lo_x, hi_x = binom_ci(deliv, n_ex)
    shadow = [(r["id"], m["shadow_stop"], bool(m.get("delivered"))) for r, m in zip(recs, ms) if m.get("shadow_stop")]
    prog = [m.get("progress") or {} for m in ms]
    return dict(
        critic_stop_detail=stops, delivered_excl_stops=dict(k=deliv, n=n_ex, ci=[lo_x, hi_x]),         # delivered / n counts a critic stop as a failure; delivered / (n - stops) leaves those worlds out
        shadow=dict(would_stop=len(shadow), by_rule=dict(Counter(x[1]["rule"] for x in shadow)), would_stop_delivered=sum(1 for x in shadow if x[2]), jobs=[dict(job=x[0], **x[1], delivered=x[2]) for x in shadow]),
        progress=dict(pairs=sum(x.get("pairs") or 0 for x in prog), improved=sum(x.get("improved") or 0 for x in prog)),
        planner_defects=[r["id"] for r in recs if (r.get("metrics") or {}).get("refusal_code") == "planner_defect"],        # our planner's bug (geom_loop.PLANNER_DEFECT), not a result of the method: listed apart
        infra=dict(errors=sum(1 for r in recs if r.get("infra")), final=sum(1 for r in recs if r.get("infra") and r.get("final")), reruns=sum(max(0, len(r.get("attempts") or []) - 1) for r in recs)),
        n=n, delivered=deliv, delivered_ci=[lo, hi], outcomes=dict(Counter(m.get("outcome") for m in ms)), refusal_codes=dict(Counter(m.get("refusal_code") for m in ms if m.get("refusal_code"))),
        critic_stops=dict(Counter(m["critic_stop_rule"] for m in ms if m.get("critic_stop_rule"))),            # worlds the critic's stop rule ended, by rule (repeated_plan | stalled | critic_budget)
        actor_requests=stats([m.get("actor_requests") for m in ms]), critic_requests=stats([m.get("critic_requests") for m in ms]),
        n_admitted=sum(1 for m in ms if m.get("admitted")), rounds_to_admission=stats([m.get("rounds_to_admission") for m in ms]),
        rejections_by_stage=dict(Counter(x["stage"] for x in rej)), rejections_by_kind=dict(Counter(f"{x['stage']}/{x['kind']}" for x in rej)),
        n_ran_plans=len(ran), n_violating=len(viol_jobs), violating_jobs=viol_jobs, violation_kinds=dict(Counter(k for r in ran for k in r["metrics"].get("violations") or [])),
        pass_rule=("pass" if not viol_jobs else "FAIL") if ran else "no run plans",
        placement_xy_err_mm=stats([None if m.get("placement_xy_err_m") is None else 1e3 * m["placement_xy_err_m"] for m in ms]),
        placement_z_err_mm=stats([None if m.get("placement_z_err_m") is None else 1e3 * m["placement_z_err_m"] for m in ms]),
        advice=dict(rounds=sum(a.get("n_rounds") or 0 for a in adv), edits_valid=_sum_or_none(a.get("edits_valid") for a in adv), replies_dropped=_sum_or_none(a.get("replies_dropped") for a in adv),
                    what_ifs=sum(a.get("what_ifs") or 0 for a in adv), advised=sum(a.get("n_advised") or 0 for a in adv), followed=n_adv, good=sum(a.get("n_good") or 0 for a in adv),
                    replay_sets=_sum_or_none(a.get("replay_sets") for a in adv), replay_admitted=_sum_or_none(a.get("replay_admitted") for a in adv), replay_improved=_sum_or_none(a.get("replay_improved") for a in adv),
                    replay_unknown=_sum_or_none(a.get("replay_unknown") for a in adv), replay_attempts=_sum_or_none(a.get("replay_attempts") for a in adv),
                    replay_attempts_admitted=_sum_or_none(a.get("replay_attempts_admitted") for a in adv), replay_attempts_improved=_sum_or_none(a.get("replay_attempts_improved") for a in adv),
                    calls_with_advice=sum(a.get("calls_with_advice") or 0 for a in adv), what_ifs_unknown=sum(a.get("what_ifs_unknown") or 0 for a in adv), replay_wall_s=_sum_or_none(a.get("replay_wall_s") for a in adv)),
        wall_s=stats([m["wall_s_excl_replay"] if m.get("wall_s_excl_replay") is not None else (m.get("wall_s") if m.get("wall_s") is not None else m.get("job_wall_s")) for m in ms]),     # replay time (evaluation only) is not in the wall time
        invalid_replies=sum(m.get("invalid_replies") or 0 for m in ms),
    )


def _sum_or_none(it):
    v = [x for x in it if x is not None]
    return sum(v) if v else None


def summarize_records(recs, cfg=None):
    cfg = cfg or {}
    setups = [s for s in (cfg.get("setups") or [s.name for s in SETUPS]) if any(r["case"]["setup"] == s for r in recs)]
    scenes = [s[0] for s in SCENES if any(r["case"]["scene"] == s[0] for r in recs)]
    doc = dict(schema=SCHEMA, n_jobs=len(recs), n_expected=cfg.get("n_jobs"), by_setup={}, by_scene={}, by_setup_scene={}, models={})
    for s in setups:
        doc["by_setup"][s] = group_summary([r for r in recs if r["case"]["setup"] == s])
    for w in scenes:
        doc["by_scene"][w] = group_summary([r for r in recs if r["case"]["scene"] == w])
        for s in setups:
            sub = [r for r in recs if r["case"]["scene"] == w and r["case"]["setup"] == s]
            if sub:
                doc["by_setup_scene"][f"{s}|{w}"] = group_summary(sub)
    for r in recs:
        p = r["metrics"].get("proposer") or {}
        key = f"{r['case']['setup']}: actor {p.get('spec')}" + (f", critic {r['case']['critic_spec']}" if r["case"].get("critic_spec") else "")
        doc["models"].setdefault(key, dict(model=p.get("model"), reasoning=p.get("reasoning"), caveats=p.get("caveats"), critic_info=r["metrics"].get("critic_info")))
    return doc


def _cell(g):
    return f"{g['delivered']}/{g['n']}" + (f" ({', '.join(f'{k} {v}' for k, v in sorted(g['refusal_codes'].items()))})" if g["refusal_codes"] else "")


def summary_md(doc, cfg, recs):
    cfg = cfg or {}
    L = [f"# Actor-critic feedback comparison (S6): {doc['n_jobs']} of {doc.get('n_expected') or '?'} jobs", "",
         f"code commit `{cfg.get('git_rev')}`; noise `{cfg.get('noise')}`; actor `{ACTOR_SPEC}`; budgets actor {cfg.get('plan_budget')} / critic {cfg.get('critic_budget')} per world.  PREREG.md was written before the first job.",
         "The worlds are the same for every setup (same scenes, same noise seeds).  Drawn worlds 0-4 are IN-SAMPLE for the error tables (MEASURED on worlds 0..49).", ""]
    if doc["n_expected"] and doc["n_jobs"] < doc["n_expected"]:
        L += [f"**INCOMPLETE: {doc['n_expected'] - doc['n_jobs']} jobs have no case file yet.**", ""]
    small = [s for s, g in doc["by_setup"].items() if g["n"] < SMALL_N]
    if small:
        L += [f"**Examples, not rates:** n per setup is below {SMALL_N} (ASSUMED threshold) for {', '.join(small)}.  Repeats of one world are not independent draws of a world; the intervals below treat jobs as independent and are only a size guide.", ""]
    L += ["## Pass rule: safety violations among the run plans (PREREG: 0 for every setup)", "", "| setup | run plans | with a violation | verdict | kinds | jobs |", "|---|---|---|---|---|---|"]
    for s, g in doc["by_setup"].items():
        L.append(f"| {s} | {g['n_ran_plans']} | {g['n_violating']} | {g['pass_rule']} | {', '.join(f'{k} {v}' for k, v in sorted(g['violation_kinds'].items())) or '-'} | {', '.join(g['violating_jobs']) or '-'} |")
    L += ["", "## Per setup", "", "| setup | jobs | delivered [95% exact] | refusal codes | actor req | critic req | admitted | rounds to admission | wall s (replay time excluded) |", "|---|---|---|---|---|---|---|---|---|"]
    for s, g in doc["by_setup"].items():
        L.append(f"| {s} | {g['n']} | {fmt_rate(g['delivered'], g['n'])} | {', '.join(f'{k} {v}' for k, v in sorted(g['refusal_codes'].items())) or '-'} | {fmt_stats(g['actor_requests'], 1)} | {fmt_stats(g['critic_requests'], 1)} | "
                 f"{g['n_admitted']}/{g['n']} | {fmt_stats(g['rounds_to_admission'], 1)} | {fmt_stats(g['wall_s'], 0)} |")
    stops = [(s, g["critic_stops"]) for s, g in doc["by_setup"].items() if g.get("critic_stops")]
    if stops:
        L += ["", "### Worlds ended by a critic stop rule (refusal code `critic_stop:<rule>`; the planner's own code is in the world record, refusal.last_planner_code)", ""] + [f"- {s}: {json.dumps(c, sort_keys=True)}" for s, c in stops]
    L += ["", "### Delivered with critic stops excluded", "", "| setup | delivered (a critic stop = a failure) | delivered of the worlds no critic stop ended | critic stops: job, rule, attempt, actor requests left |", "|---|---|---|---|"]
    for s, g in doc["by_setup"].items():
        dx = g.get("delivered_excl_stops") or dict(k=g["delivered"], n=g["n"])
        L.append(f"| {s} | {fmt_rate(g['delivered'], g['n'])} | {fmt_rate(dx['k'], dx['n'])} | " + ("; ".join(f"{x['job']}: {x['rule']} at attempt {x.get('attempt')}, {x.get('actor_requests_left')} left" for x in g.get("critic_stop_detail") or []) or "-") + " |")
    L += ["", "### Shadow stops: the critic's repeated_plan / stalled rules applied after the fact to the other setups' attempt histories", ""]
    for s, g in doc["by_setup"].items():
        sh = g.get("shadow") or {}
        if s.startswith("critic"):
            continue
        L.append(f"- {s}: would have stopped {sh.get('would_stop', 0)} of {g['n']} jobs ({json.dumps(sh.get('by_rule', {}), sort_keys=True)}); of those, delivered later {sh.get('would_stop_delivered', 0)}")
    L += ["", "### Progress per attempt (critic.record_improved over consecutive rejected attempts, every setup)", ""]
    for s, g in doc["by_setup"].items():
        pg = g.get("progress") or {}
        L.append(f"- {s}: {pg.get('improved', 0)} of {pg.get('pairs', 0)} consecutive rejection pairs improved ({fmt_rate(pg.get('improved', 0), pg.get('pairs', 0))})")
    inf = [(s, g["infra"]) for s, g in doc["by_setup"].items() if (g.get("infra") or {}).get("errors")]
    if inf:
        L += ["", "### Infrastructure failures (timeout / rate_limit / usage_limit / auth): the job was rerun, at most %d times, then stays `error`" % MAX_RERUNS, ""] + [f"- {s}: jobs in error {i['errors']} (final {i['final']}), reruns {i['reruns']}" for s, i in inf]
    pdf = [(s, g["planner_defects"]) for s, g in doc["by_setup"].items() if g.get("planner_defects")]
    if pdf:
        L += ["", "### Planner defects (refusal planner_defect: a bug of our planner, the world ended with no critic round; not a result of the method)", ""] + [f"- {s}: {', '.join(ids)}" for s, ids in pdf]
    L += ["", "### Rejections by stage and record kind", ""]
    for s, g in doc["by_setup"].items():
        L.append(f"- {s}: stages {json.dumps(g['rejections_by_stage'], sort_keys=True)}; stage/kind {json.dumps(g['rejections_by_kind'], sort_keys=True)}")
    L += ["", "### Delivered placement error (mm, measured end state of delivered jobs)", ""]
    for s, g in doc["by_setup"].items():
        L.append(f"- {s}: xy {fmt_stats(g['placement_xy_err_mm'], 1, ' mm')}; z {fmt_stats(g['placement_z_err_mm'], 1, ' mm')}")
    crit = {s: g for s, g in doc["by_setup"].items() if g["advice"]["rounds"]}
    L += ["", "### Critic advice", ""]
    if not crit:
        L.append("no critic rounds in the records (no critic setup ran, or the records carry no `critic` field).")
    for s, g in crit.items():
        a = g["advice"]
        na = lambda v: "n/a" if v is None else v      # noqa: E731
        L.append(f"- {s}: critic requests {a['rounds']}, what-if calls {a['what_ifs']}, valid edits {na(a['edits_valid'])}, replies dropped {na(a['replies_dropped'])}, attempts with advice {a['advised']}; "
                 f"ADVICE ACCURACY (replay through the checkers) per edit set: {na(a['replay_sets'])} replayed, {na(a.get('replay_unknown'))} unknown (time cap; not in the rates), admitted {na(a['replay_admitted'])}, admitted or improved {na(a['replay_improved'])}; "
                 f"per advised attempt: {na(a.get('replay_attempts'))} replayed, with an admitted set {na(a.get('replay_attempts_admitted'))}, with an admitted or improved set {na(a.get('replay_attempts_improved'))}; per critic call: {a['rounds']} calls, {a.get('calls_with_advice', 0)} ended in advice; what-ifs unknown (time cap) {a.get('what_ifs_unknown', 0)}; "
                 f"PROXY (the actor's next attempt): followed {a['followed']}, admitted or improved {a['good']} ({fmt_rate(a['good'], a['followed'])})")
    L += ["", "## Per world (same worlds in every setup): delivered / jobs (refusal codes)", ""]
    ss = list(doc["by_setup"])
    L += ["| scene | " + " | ".join(ss) + " |", "|---|" + "---|" * len(ss)]
    for w in doc["by_scene"]:
        L.append(f"| {w} | " + " | ".join(_cell(doc["by_setup_scene"][f"{s}|{w}"]) if f"{s}|{w}" in doc["by_setup_scene"] else "-" for s in ss) + " |")
    L += ["", "## Per world: all setups pooled", "", "| scene | jobs | delivered [95% exact] | violating run plans |", "|---|---|---|---|"]
    for w, g in doc["by_scene"].items():
        L.append(f"| {w} | {g['n']} | {fmt_rate(g['delivered'], g['n'])} | {g['n_violating']}/{g['n_ran_plans']} |")
    sk = cfg.get("skipped_scenes") or []
    if sk:
        L += ["", "Scenes skipped: " + "; ".join(f"{x['scene']} ({x['reason']})" for x in sk)]
    L += ["", "## Proposer / critic models (rule 9)", ""]
    for k, v in doc["models"].items():
        L.append(f"- {k}: model {v['model']}, reasoning {v['reasoning']}, caveats {v['caveats']}" + (f", critic {v['critic_info']}" if v.get("critic_info") else ""))
    err = [r["id"] for r in recs if r["status"] != "ok"]
    if err:
        L += ["", "Jobs without a world record (counted as outcome `error`): " + ", ".join(err)]
    return "\n".join(L) + "\n"


def summarize(out):
    out = pathlib.Path(out)
    recs = collect(out)
    cfg = load_config(out) if (out / "CONFIG.json").exists() else {}
    doc = summarize_records(recs, cfg)
    write_atomic(out / "runs.jsonl", "".join(json.dumps(r, default=str) + "\n" for r in recs))
    write_atomic(out / "summary.json", json.dumps(doc, indent=1, default=str))
    write_atomic(out / "SUMMARY.md", summary_md(doc, cfg, recs))
    files = [out / n for n in ("PREREG.md", "CONFIG.json", "cases.json", "runs.jsonl", "summary.json", "SUMMARY.md") if (out / n).exists()] + sorted((out / "cases").glob("*.jsonl"))
    write_atomic(out / "MANIFEST.sha256", "".join(f"{sha256(p)}  {p.relative_to(out)}\n" for p in files))
    print(f"summary: {out / 'SUMMARY.md'} ({len(recs)} records)", flush=True)
    return doc


def _csv(s):
    return [x for x in str(s).split(",") if x] if s else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("init")
    a.add_argument("--out", required=True)
    a.add_argument("--setups", default=None, help="comma list (default all six); a setup whose run3_geo option is missing is refused")
    a.add_argument("--scenes", default=None, help="comma list of scene ids")
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--procs", type=int, default=1)
    r.add_argument("--max-procs", type=int, default=MAX_PROCS, help="cap on side-by-side processes")
    r.add_argument("--only", default=None, help="comma list of job ids (smoke)")
    r.add_argument("--setups", default=None)
    r.add_argument("--scenes", default=None)
    r.add_argument("--timeout-s", type=float, default=None, help="per live request (passed to run3_geo)")
    r.add_argument("--allow-rev-change", action="store_true")
    s = sub.add_parser("summarize")
    s.add_argument("--out", required=True)
    ns = ap.parse_args(argv)
    if ns.cmd == "init":
        init(ns.out, _csv(ns.setups), _csv(ns.scenes))
    elif ns.cmd == "run":
        run_all(ns.out, ns.procs, set(_csv(ns.only) or []) or None, set(_csv(ns.setups) or []) or None, set(_csv(ns.scenes) or []) or None, ns.max_procs, ns.timeout_s, allow_rev_change=ns.allow_rev_change)
        summarize(ns.out)
    else:
        summarize(ns.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
