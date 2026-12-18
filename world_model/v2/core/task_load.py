"""core/task_load.py -- load the per-task YAML files into `TaskDef`s.  PURE: yaml + core types; no physics, no import of envs Python.  SIMULATION ONLY.

A task lives in `world_model/v2/envs/<task>/task.yaml`; `world_model/v2/envs/carry_defaults.yaml` is an abstract parent (not a task).  `extends: <parent>` names
another task or `carry_defaults`; the child is deep-merged over the parent (dict keys: child overrides, recursively; lists and scalars: the child's value replaces
the parent's, lists do NOT concatenate).  The task name is the folder name (no `name` key).

STRICT: an unknown key, a missing tag / src on a bound, a wrong type, a missing parent or an `extends` cycle raises ValueError naming the file and key.
Dict key order of the YAML is kept (pair lists are lists of one-key mappings; a nested mapping becomes a tuple of pairs in file order).

Pair-list fields (list of one-key mappings -> tuple of pairs):
  goal_terms, U, R, R_v2, reader : `- quantity: {ub|lb|lo+hi: x, tag, src, unit?, strict?}`  -> (quantity, Lim)
  variant_priors                 : `- variant: {lo, hi, tag, src, unit?}`                     -> (variant, Bound)
  moves                          : `- segment: [dx, dy, dz]`
  routes                         : `- name: [[kind, arg], ...]`
  world_kw                       : `- field: value` (a list -> tuple, a mapping -> tuple of pairs)
Task-set fields (step 3.2): grasp (bool), fixed_of (task name | null), seed_id (int | null), sets (list of set names: proposer, rule1, grasp_search).  They INHERIT
like every scalar / list, so a child that must not share its parent's value sets it (null / []).
Other: prior = one Bound mapping; geom_tags = list of {fact, tag, src}; shape = {type: Rect, lx, ly} | {type: Disc, r}.
"""
from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import yaml

from world_model.v2.core.task_types import Disc, Lim, Rect, TaskDef
from world_model.v2.core.types import Bound

ENVS_DIR = Path(__file__).resolve().parents[1] / "envs"     # read at call time (tests patch it)
DEFAULTS = "carry_defaults"

_FIELDS = {f.name for f in dataclasses.fields(TaskDef)} - {"name"}
_STR = {"kind", "backend", "world_ref", "spec_ref", "start_support", "goal_support", "goal_frame", "base", "obj", "note"}
_STRLIST = {"rows", "phenomena", "segments", "planners", "sets"}
_LIM_PAIRS = {"goal_terms", "U", "R", "R_v2", "reader"}
_PROMPT_STR = {"object_name", "grasp", "instruction"}
_PROMPT_KEYS = _PROMPT_STR | {"goal_text", "support_aliases", "base_block"}
_ALIAS_ROLES = ("start_support", "goal_support")
_BOUND_KEYS = {"ub", "lb", "lo", "hi", "tag", "src", "unit", "strict"}


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _fail(path, key, msg):
    raise ValueError(f"{path}: key {key!r}: {msg}")


def _merge(parent, child):
    out = dict(parent)
    for k, v in child.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _read(path):
    try:
        d = yaml.safe_load(Path(path).read_text())
    except yaml.YAMLError as e:
        raise ValueError(f"{path}: invalid YAML: {e}") from None
    if d is None:
        d = {}
    if not isinstance(d, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return d


def _bound(path, key, d, lim):
    if not isinstance(d, dict):
        _fail(path, key, "a bound is a mapping")
    for k in d:
        if k not in _BOUND_KEYS:
            _fail(path, f"{key}.{k}", "unknown bound key")
    for k in ("tag", "src"):
        if not isinstance(d.get(k), str) or not d[k]:
            _fail(path, key, f"bound without a {k} (every bound carries tag and src)")
    unit = d.get("unit", "")
    if not isinstance(unit, str):
        _fail(path, f"{key}.unit", "must be a string")
    if ("ub" in d) + ("lb" in d) + (("lo" in d or "hi" in d)) > 1:
        _fail(path, key, "use exactly one of ub / lb / (lo + hi)")
    if "ub" in d:
        lo, hi = -math.inf, d["ub"]
    elif "lb" in d:
        lo, hi = d["lb"], math.inf
    elif "lo" in d and "hi" in d:
        lo, hi = d["lo"], d["hi"]
    else:
        _fail(path, key, "bound needs ub, lb or lo + hi")
    for v in (lo, hi):
        if not _is_num(v):
            _fail(path, key, f"bound value {v!r} is not a number")
    strict = d.get("strict", False)
    if not isinstance(strict, bool):
        _fail(path, f"{key}.strict", "must be true / false")
    if lim:
        return Lim(float(lo), float(hi), d["tag"], d["src"], unit, strict)
    if "strict" in d or "ub" in d or "lb" in d:
        _fail(path, key, "a plain Bound uses lo + hi and has no strict")
    return Bound(float(lo), float(hi), d["tag"], d["src"], unit)


def _pairs(path, key, v):
    """list of one-key mappings -> [(name, value)]"""
    if not isinstance(v, list):
        _fail(path, key, "must be a list of one-key mappings")
    out = []
    for it in v:
        if not isinstance(it, dict) or len(it) != 1:
            _fail(path, key, f"item {it!r} must be a one-key mapping")
        (k, x), = it.items()
        out.append((str(k), x))
    return out


def _free(v):
    if isinstance(v, dict):
        return tuple((k, _free(x)) for k, x in v.items())
    if isinstance(v, list):
        return tuple(_free(x) for x in v)
    return v


def _numlist(path, key, v, n):
    if not isinstance(v, list) or len(v) != n or not all(_is_num(x) for x in v):
        _fail(path, key, f"must be a list of {n} numbers")
    return tuple(v)


def _nested_pairs(path, key, v):
    """list of one-key mappings whose values are strings or (recursively) such lists -> tuple of (name, str | tuple of pairs)"""
    out = []
    for q, x in _pairs(path, key, v):
        out.append((q, _nested_pairs(path, f"{key}.{q}", x) if isinstance(x, list) else _str_val(path, f"{key}.{q}", x)))
    return tuple(out)


def _str_val(path, key, x):
    if not isinstance(x, str) or not x:
        _fail(path, key, "must be a non-empty string")
    return x


def _prompt(path, v):
    """prompt: {object_name, grasp, instruction : str;  goal_text: {text, src};  support_aliases: [- <canonical support name>: start_support | goal_support];  base_block: nested list of one-key mappings}
    goal_text carries its own src (who approved the wording).  Text templates use str.format fields (proposer/prompt.py lists them)."""
    if not isinstance(v, dict):
        _fail(path, "prompt", "must be a mapping")
    out = []
    for k, x in v.items():
        if k not in _PROMPT_KEYS:
            _fail(path, f"prompt.{k}", f"unknown key (have {sorted(_PROMPT_KEYS)})")
        if k in _PROMPT_STR:
            out.append((k, _str_val(path, f"prompt.{k}", x)))
        elif k == "goal_text":
            if not isinstance(x, dict) or set(x) != {"text", "src"}:
                _fail(path, "prompt.goal_text", "must be {text, src} (every wording carries its src)")
            out.append((k, (("text", _str_val(path, "prompt.goal_text.text", x["text"])), ("src", _str_val(path, "prompt.goal_text.src", x["src"])))))
        elif k == "support_aliases":
            al = tuple((q, _str_val(path, f"prompt.support_aliases.{q}", r)) for q, r in _pairs(path, "prompt.support_aliases", x))
            if any(r not in _ALIAS_ROLES for _, r in al):
                _fail(path, "prompt.support_aliases", f"a role is one of {_ALIAS_ROLES}")
            out.append((k, al))
        else:
            out.append((k, _nested_pairs(path, "prompt.base_block", x)))
    return tuple(out)


SUPPORT_TYPES = ("counter", "mirror_counter")    # the parametric support types the scene builders know (code); an arrangement of them is YAML only
_FLAT_TYPES = SUPPORT_TYPES[:2]                                    # a flat top: the furniture models (`asset`) stand for these
_SCENE_KEYS = {"supports", "draws", "groups"}
_SUPPORT_PLAIN = {"name", "type", "geom", "goal", "of", "levels", "world_flag", "asset"}          # non-parameter keys of a support; every other key is a parameter {v, tag, src, unit?}


def _scene(path, v):
    """`scene:` -> (("supports", (support-as-pairs, ...)), ("draws", ((name, Bound), ...)), ("groups", ((group, (name, ...)), ...))), each part only when present.
    supports: list of mappings {name, type (SUPPORT_TYPES), geom, goal?, of?, levels?, <param>: {v, tag, src, unit?}, ...}; draws: list of one-key mappings
    `name: {lo, hi, tag, src, unit?}` in the order the random numbers are drawn; groups: mapping group -> list of draw names."""
    if not isinstance(v, dict):
        _fail(path, "scene", "must be a mapping")
    for k in v:
        if k not in _SCENE_KEYS:
            _fail(path, f"scene.{k}", "unknown key (have supports, draws, groups)")
    out = []
    if "supports" in v:
        sup = v["supports"]
        if not isinstance(sup, list):
            _fail(path, "scene.supports", "must be a list of mappings")
        names = []
        for s in sup:
            if not isinstance(s, dict) or not all(isinstance(s.get(k), str) and s[k] for k in ("name", "type", "geom")):
                _fail(path, "scene.supports", f"item {s!r} must be a mapping with name, type, geom (strings)")
            if s["type"] not in SUPPORT_TYPES:
                _fail(path, f"scene.supports.{s['name']}.type", f"unknown type {s['type']!r}; have {SUPPORT_TYPES}")
            if s["name"] in names:
                _fail(path, "scene.supports", f"duplicate support name {s['name']!r}")
            names.append(s["name"])
            if "goal" in s and not isinstance(s["goal"], bool):
                _fail(path, f"scene.supports.{s['name']}.goal", "must be true / false")
            if "asset" in s and not (isinstance(s["asset"], str) and s["asset"] and s["type"] in _FLAT_TYPES):
                _fail(path, f"scene.supports.{s['name']}.asset", "must be a furniture model name on a counter / mirror_counter support")
            if "levels" in s and (not isinstance(s["levels"], int) or isinstance(s["levels"], bool) or s["levels"] < 2):
                _fail(path, f"scene.supports.{s['name']}.levels", "must be an integer >= 2")
            for k, x in s.items():
                if k in _SUPPORT_PLAIN:
                    continue
                if not isinstance(x, dict) or set(x) - {"v", "tag", "src", "unit"} or "v" not in x or not all(isinstance(x.get(t), str) and x[t] for t in ("tag", "src")):
                    _fail(path, f"scene.supports.{s['name']}.{k}", "a parameter is {v, tag, src, unit?} (tag and src strings, none empty)")
                if x["v"] is not None and not _is_num(x["v"]):
                    _fail(path, f"scene.supports.{s['name']}.{k}", "v must be a number or null")
        out.append(("supports", tuple(_free(s) for s in sup)))
    if "draws" in v:
        out.append(("draws", tuple((q, _bound(path, f"scene.draws.{q}", b, False)) for q, b in _pairs(path, "scene.draws", v["draws"]))))
    if "groups" in v:
        g = v["groups"]
        if not isinstance(g, dict) or not all(isinstance(n, list) and all(isinstance(x, str) for x in n) for n in g.values()):
            _fail(path, "scene.groups", "must be a mapping group -> list of draw names")
        out.append(("groups", tuple((k, tuple(n)) for k, n in g.items())))
    return tuple(out)


_TAGS = ("MEASURED", "MODEL", "ASSUMED")


def _tag_src(path, key, v):
    for t in ("tag", "src"):
        if not isinstance(v.get(t), str) or not v[t]:
            _fail(path, key, f"needs a {t} (every number carries tag and src)")
    if v["tag"] not in _TAGS and not v["tag"].startswith("USER"):
        _fail(path, f"{key}.tag", f"must be one of {_TAGS} or start with USER")
    return (("tag", v["tag"]), ("src", v["src"]))


def _truth_classes(path, v):
    """truth_classes: {default_ok: [world, ...], base_move: [world, ...], tag, src}  (null = none).  The two lists are disjoint."""
    if v is None:
        return ()
    if not isinstance(v, dict) or set(v) != {"default_ok", "base_move", "tag", "src"}:
        _fail(path, "truth_classes", "must be {default_ok, base_move, tag, src} or null")
    out = []
    for k in ("default_ok", "base_move"):
        x = v[k]
        if not isinstance(x, list) or not all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in x):
            _fail(path, f"truth_classes.{k}", "must be a list of world indices (integers >= 0)")
        out.append((k, tuple(x)))
    if set(v["default_ok"]) & set(v["base_move"]):
        _fail(path, "truth_classes", "a world is in both default_ok and base_move")
    return tuple(out) + _tag_src(path, "truth_classes", v)


def _mock(path, v):
    """mock: {fixture_dir?: str (path under world_model/v2) | null = the default proposer/fixtures/geo_boxes_<task>, oracle_premove?: {tag, src, table: {world: [dx, dy, dyaw]}} | null}  (null = none)."""
    if v is None:
        return ()
    if not isinstance(v, dict) or set(v) - {"fixture_dir", "oracle_premove"}:
        _fail(path, "mock", "must be a mapping with keys fixture_dir, oracle_premove")
    out = []
    if v.get("fixture_dir") is not None:
        out.append(("fixture_dir", _str_val(path, "mock.fixture_dir", v["fixture_dir"])))
    pm = v.get("oracle_premove")
    if pm is not None:
        if not isinstance(pm, dict) or set(pm) != {"tag", "src", "table"}:
            _fail(path, "mock.oracle_premove", "must be {tag, src, table} or null")
        tb = pm["table"]
        if not isinstance(tb, dict) or not all(isinstance(w, int) and not isinstance(w, bool) and w >= 0 for w in tb):
            _fail(path, "mock.oracle_premove.table", "must be a mapping world index -> [dx, dy, dyaw]")
        rows = tuple((w, _numlist(path, f"mock.oracle_premove.table.{w}", x, 3)) for w, x in tb.items())
        out.append(("oracle_premove", _tag_src(path, "mock.oracle_premove", pm) + (("table", rows),)))
    return tuple(out)


def _convert(path, name, d):
    kw = {"name": name}
    for k, v in d.items():
        if k not in _FIELDS:
            _fail(path, k, "unknown key")
        if k in _STR:
            if not isinstance(v, str):
                _fail(path, k, "must be a string")
            kw[k] = v
        elif k == "n_cups":
            if not isinstance(v, int) or isinstance(v, bool):
                _fail(path, k, "must be an integer")
            kw[k] = v
        elif k in ("lift_extra_m", "empty_mass"):
            if v is not None and not _is_num(v):
                _fail(path, k, "must be a number or null")
            kw[k] = v
        elif k == "seed_id":
            if v is not None and (not isinstance(v, int) or isinstance(v, bool)):
                _fail(path, k, "must be an integer or null")
            kw[k] = v
        elif k == "fixed_of":
            if v is not None and not isinstance(v, str):
                _fail(path, k, "must be a task name or null")
            kw[k] = v
        elif k in ("r_includes_U", "grasp"):
            if not isinstance(v, bool):
                _fail(path, k, "must be true / false")
            kw[k] = v
        elif k in ("goal_dxy", "empty_com"):
            kw[k] = None if v is None else _numlist(path, k, v, 2 if k == "goal_dxy" else 3)
        elif k == "shape":
            if v is None:
                kw[k] = None
                continue
            if not isinstance(v, dict) or v.get("type") not in ("Rect", "Disc"):
                _fail(path, k, "must be {type: Rect, lx, ly} or {type: Disc, r}")
            fl = ("lx", "ly") if v["type"] == "Rect" else ("r",)
            if set(v) != {"type", *fl} or not all(_is_num(v[f]) for f in fl):
                _fail(path, k, f"{v['type']} needs exactly the numbers {fl}")
            kw[k] = Rect(v["lx"], v["ly"]) if v["type"] == "Rect" else Disc(v["r"])
        elif k in _STRLIST:
            if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                _fail(path, k, "must be a list of strings")
            if k == "planners":
                from world_model.v2.core import registry as RG
                for x in v:
                    if x in RG.RETIRED_PLANNERS:
                        _fail(path, k, RG.retired_message(x))
                    if x not in RG.RUN_PLANNERS:
                        _fail(path, k, f"unknown planner {x!r}; the runnable planners are {RG.RUN_PLANNERS}")
            kw[k] = tuple(v)
        elif k in _LIM_PAIRS:
            kw[k] = tuple((q, _bound(path, f"{k}.{q}", b, True)) for q, b in _pairs(path, k, v))
        elif k == "prior":
            kw[k] = None if v is None else _bound(path, k, v, False)
        elif k == "variant_priors":
            kw[k] = tuple((q, _bound(path, f"{k}.{q}", b, False)) for q, b in _pairs(path, k, v))
        elif k == "geom_tags":
            if not isinstance(v, list):
                _fail(path, k, "must be a list of {fact, tag, src}")
            for it in v:
                if not isinstance(it, dict) or set(it) != {"fact", "tag", "src"} or not all(isinstance(x, str) and x for x in it.values()):
                    _fail(path, k, f"item {it!r} must be {{fact, tag, src}} (strings, none empty)")
            kw[k] = tuple((it["fact"], it["tag"], it["src"]) for it in v)
        elif k == "moves":
            kw[k] = tuple((q, _numlist(path, f"{k}.{q}", x, 3)) for q, x in _pairs(path, k, v))
        elif k == "routes":
            out = []
            for q, segs in _pairs(path, k, v):
                if not isinstance(segs, list) or not all(isinstance(s, list) and len(s) == 2 and isinstance(s[0], str) and _is_num(s[1]) for s in segs):
                    _fail(path, f"{k}.{q}", "must be a list of [kind, number]")
                out.append((q, tuple((s[0], s[1]) for s in segs)))
            kw[k] = tuple(out)
        elif k == "prompt":
            kw[k] = _prompt(path, v)

        elif k == "scene":
            kw[k] = _scene(path, v)
        elif k == "truth_classes":
            kw[k] = _truth_classes(path, v)
        elif k == "mock":
            kw[k] = _mock(path, v)
        elif k == "world_kw":
            kw[k] = tuple((q, _free(x)) for q, x in _pairs(path, k, v))
        else:                                                    # pragma: no cover (every field is handled above)
            _fail(path, k, "no loader rule")
    return TaskDef(**kw)


def load_plain_scene(envs_dir=None) -> tuple:
    """the `scene:` of envs/table_behind/plain_scene.yaml in TaskDef.scene form: the swerve scene of a world with no furniture (not a task)."""
    path = (Path(envs_dir) if envs_dir is not None else Path(ENVS_DIR)) / "table_behind" / "plain_scene.yaml"
    return _scene(path, _read(path)["scene"])


def load_tasks(envs_dir=None) -> dict:
    """{task name: TaskDef} for every `<envs_dir>/*/task.yaml`, sorted by name.  envs_dir None = ENVS_DIR (the package's envs folder)."""
    root = Path(envs_dir) if envs_dir is not None else Path(ENVS_DIR)
    files = {p.parent.name: p for p in sorted(root.glob("*/task.yaml"))}
    dpath = root / f"{DEFAULTS}.yaml"
    if dpath.exists():
        files[DEFAULTS] = dpath
    raw = {n: _read(p) for n, p in files.items()}
    cache = {}

    def resolve(n, stack):
        if n in cache:
            return cache[n]
        if n in stack:
            raise ValueError(f"{files[n]}: key 'extends': cycle {' -> '.join(stack + [n])}")
        d = dict(raw[n])
        parent = d.pop("extends", None)
        if parent is None:
            out = d
        else:
            if not isinstance(parent, str):
                _fail(files[n], "extends", "must be a task name")
            if parent not in raw:
                _fail(files[n], "extends", f"parent {parent!r} not found (have {sorted(raw)})")
            out = _merge(resolve(parent, stack + [n]), d)
        cache[n] = out
        return out

    tasks = {}
    for n in sorted(raw):
        merged = resolve(n, [])
        if n == DEFAULTS:                                        # abstract: checked for keys and types only
            _convert(files[n], n, {"kind": "x", "backend": "x", **merged})
            continue
        try:
            tasks[n] = _convert(files[n], n, merged)
        except TypeError as e:                                   # a required field (kind, backend) is missing after the merge
            raise ValueError(f"{files[n]}: {e}") from None
    return tasks
