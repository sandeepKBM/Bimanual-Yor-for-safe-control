"""Static import-rule checker for world_model/v2 (ast only; nothing is imported or executed).

Usage (run from the worktree root):
  python -m world_model.v2.stack.tests.depcheck --summary
  python -m world_model.v2.stack.tests.depcheck --write-exceptions
"""
from __future__ import annotations

import ast
import re
import json
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

V2 = Path(__file__).resolve().parents[2]            # .../world_model/v2
ROOT = V2.parents[1]                                # worktree root
PKG = "world_model.v2"
EXCEPTIONS_FILE = Path(__file__).with_name("dependency_exceptions.json")
SKIP_DIRS = {"tests", "results", "archive", "__pycache__", "scratch", "tmp", "golden", "plan_cache", "web"}
DEFAULT_REASON = "pre-unification 11-09; remove in switch step"

# ---------------------------------------------------------------- rules (data)
STACK_PURE_PARTS = {"types", "tasks", "goal", "state", "outcome", "registry", "checks", "theta"}   # theta: K1 belief sets (11-16), pure
STACK_ENGINE_PARTS = {"planners", "kin", "proposer", "eval", "executor", "producers", "skills"}
# the only nero modules stack_engine may import (robot / scene model); exact module or its submodules
ROBOT_MODEL = {
    "world_model.v2.robots.nero_arm.config",
    "world_model.v2.backends.democ.scene",
    "world_model.v2.backends.scenes.contents",
    "world_model.v2.backends.carry.envelope",
    "world_model.v2.robots.nero_arm.nyu_gripper",
    "world_model.v2.robots.nero_arm.chain_kin",
}
# LLM backend modules: stack may reach at most ONE (rule single_llm_backend; today two -> exceptions)
LLM_BACKENDS = {"world_model.v2.proposer.house.lang.backend", "world_model.v2.proposer.pan.llm"}
FORBIDDEN_FOR_ENGINE = {"nero_base", "nero_contents", "nero_pan", "agentchord_nero", "agentchord_coffee",
                        "house", "vlm", "flmpc", "teleop", "adapters"}
FORBIDDEN_FOR_NERO_CONTENTS = {"agentchord_nero", "agentchord_coffee", "flmpc", "teleop"}
FORBIDDEN_FOR_ADAPTERS = {"flmpc", "teleop"}
TRANSITIVE_TARGETS = {"flmpc", "teleop"}
# agentchord_nero -> nero_contents modules that are allowed: {imported module: reason}
ALLOW_AGENTCHORD_NERO_TO_CONTENTS: dict[str, str] = {}
PROBE_MODULE_FILE = "backends/carry/probe.py"        # the only file that may assign PROBE_METHOD

RULES = {
    "stack_pure_no_outside": "stack_pure (types,tasks,goal,state,outcome,registry,checks,theta) imports only stack_pure",
    "stack_engine_no_episode": "stack_engine may import stack_pure + ROBOT_MODEL only; no episode/controller/checker/probe, agentchord, house, vlm, flmpc, teleop, adapters",
    "single_llm_backend": "stack may reach at most one LLM backend module",
    "adapters_no_flmpc_teleop": "adapters (adapters/**, stack/universes) must not import flmpc/teleop (direct)",
    "adapters_transitive": "adapters must not reach flmpc/teleop transitively",
    "nero_contents_no_forbidden": "nero/contents must not import agentchord_*, flmpc (except the basic tracker entry flmpc.basic), teleop (direct)",
    "nero_contents_transitive": "nero/contents must not reach flmpc/teleop through other modules (flmpc.basic, the basic tracker skill, is the only allowed flmpc entry)",
    "agentchord_nero_no_contents": "agentchord_probe/nero must not import nero/contents internals (ALLOW table)",
    "probe_method_single_writer": "only nero/contents/probe.py may assign PROBE_METHOD",
    "layer_order": "new top folders (layout_rules.json layers) import only same-or-lower layers; unmapped legacy trees are violations",
}

# ---- layer_order (USER 11-22 restructure plan): layers come from the shared layout rules
LAYOUT_RULES_FILE = V2 / "tests" / "fast" / "layout_rules.json"
LAYERS: list[list[str]] = json.loads(LAYOUT_RULES_FILE.read_text())["layers"]
LAYER_INDEX = {folder: i for i, group in enumerate(LAYERS) for folder in group}
NEW_TOP = set(LAYER_INDEX)
# legacy module-path prefix (below world_model.v2) -> new folder; owner proposal 11-22, pending user review
LEGACY_LAYER = {
    **{p: "robots" for p in (
        "nero.config", "nero.ik", "nero.gripper", "nero.nyu_gripper", "nero.urdf_fk", "nero.clearance", "nero.gjk_numba",
        "nero.proxy", "nero.nullspace", "nero.weldcontact", "nero.base.swerve", "nero.base.drive", "nero.base.monitors",
        "stack.kin")},
    **{p: "controllers" for p in ("flmpc", "qp_safety")},
    **{p: "checks" for p in ("stack.checks", "stack.types", "stack.goal", "stack.state", "stack.outcome", "stack.registry", "house.tamp.people_pred",
                             "stack.theta")},
    **{p: "backends" for p in ("adapters", "nero.adapters", "nero.fl_log", "nero.contents.carry", "house.tamp.world")},     # carry: the carry sim episode (placement survey)
    **{p: "envs" for p in ("nero.contents", "nero.pan", "nero.democ", "nero.base.scene", "nero.base.geom_prior",
                           "stack.tasks", "stack.universes")},
    "stack": "planners",                  # all other stack modules (longest prefix wins)
    **{p: "runs" for p in (
        "eval", "nero.results", "nero.base.smoke", "nero.base.end_error_card", "nero.coffee_run", "nero.hold_test",
        "nero.intrusion_test", "nero.verify_arm", "nero.build_variant", "nero.urdf_to_mjcf", "nero.arm_track_card")},
}


LEGACY_MODULES: dict[str, str] = json.loads((V2 / "tests" / "fast" / "legacy_layers.json").read_text())["modules"]


def layer_of(mod: str):
    """Layer index of a world_model.v2 module, or None (unmapped legacy tree).  An old module's planned layer
    (tests/fast/legacy_layers.json) comes before the LEGACY_LAYER prefixes."""
    rel = mod[len(PKG) + 1:]
    parts = rel.split(".")
    if parts[0] in NEW_TOP:
        return LAYER_INDEX[parts[0]]
    if rel in LEGACY_MODULES:
        return LAYER_INDEX[LEGACY_MODULES[rel]]
    best = None
    for pre, folder in LEGACY_LAYER.items():
        if (rel == pre or rel.startswith(pre + ".")) and (best is None or len(pre) > len(best[0])):
            best = (pre, folder)
    return LAYER_INDEX[best[1]] if best else None


def in_tree(mod: str) -> bool:
    """the module exists below world_model/v2.  An import of archived code (removed from the tree, guarded by
    try/except ImportError) is no dependency, so the layer rule skips it.  Edge.dst is always a module path."""
    global _KNOWN
    if _KNOWN is None:
        _KNOWN = known_modules()
    return mod in _KNOWN


_KNOWN = None


def in_robot_model(mod: str) -> bool:
    return any(mod == m or mod.startswith(m + ".") for m in ROBOT_MODEL)


# ---------------------------------------------------------------- buckets
MOVED_PREFIX = {                                     # new-layout path -> old path, for the bucket rules above
    ("controllers", "flmpc"): ("flmpc",),
    ("controllers", "qp_safety"): ("qp_safety",),
    ("robots", "nero_arm"): ("nero",),
    ("robots", "yor_base"): ("nero", "base"),
    ("core", "state"): ("stack", "state"),
    ("core", "registry"): ("stack", "registry"),
    ("core", "types"): ("stack", "types"),
    ("core", "base_box"): ("stack", "types"),        # the base command box: a physics-free value type (math + dataclasses only)
    ("core", "geometry"): ("stack", "geometry"),
    ("core", "interval"): ("stack", "theta"),
    ("core", "object_state"): ("house", "ocs", "state"),
    ("core", "ir"): ("tray_rep", "sets", "ir"),
    ("core", "zono"): ("tray_rep", "sets", "zono"),
    ("core", "task_types"): ("stack", "tasks"),
    ("core", "task_load"): ("stack", "tasks"),       # the YAML loader of the task table: yaml + core types only
    ("checks", "outcome"): ("stack", "outcome"),
    ("checks", "theta"): ("stack", "theta"),
    ("checks", "levelset"): ("stack", "levelset"),
    ("checks",): ("stack", "checks"),
    ("planners", "z3plan"): ("stack", "z3plan"),
    ("planners",): ("stack", "planners"),
    ("executor", "executor"): ("stack", "executor"),
    ("runs", "intrusion_test"): ("nero", "intrusion_test"),
    ("runs", "variant_checks"): ("nero", "variant_checks"),
    ("runs", "verify_arm"): ("nero", "verify_arm"),
    ("runs", "arm_track_card"): ("nero", "arm_track_card"),
    ("runs", "nullspace"): ("nero", "nullspace"),
    ("runs", "end_error_card"): ("nero", "base", "end_error_card"),
    ("runs", "u_groups"): ("stack", "u_groups"),
    ("envs", "table_behind", "base_episode"): ("nero", "base", "smoke"),
    ("envs", "table_behind", "worlds"): ("nero", "base", "smoke"),
    ("runs", "base_smoke"): ("nero", "base", "smoke"),
    ("core", "worlds", "pan"): ("nero", "pan", "scene"),
    ("core", "worlds", "contents"): ("nero", "contents", "scenes"),
    ("core", "worlds", "objects"): ("nero", "contents", "objects"),
    ("core", "worlds", "base_scene"): ("nero", "base", "scene"),
    ("backends", "scenes", "pan"): ("nero", "pan", "scene"),
    ("backends", "scenes", "contents"): ("nero", "contents", "scenes"),
    ("backends", "scenes", "base_scene"): ("nero", "base", "scene"),
    ("backends", "base_route"): ("stack", "planners", "base_route"),
}


OLD_TREES = {"adapters", "agentchord_probe", "bead_rep", "constraints", "data", "eval", "flmpc", "house", "latent_hj", "nero",
             "perception_zono", "qp_safety", "stack", "testbeds", "tray_rep", "vlm", "wm_audit"}


NERO_SUBTREES = {"pan", "democ", "contents", "base"}


_SHIM_RX = re.compile(r'(?:importlib\.import_module|alias_package\(__name__,)\s*\(?"world_model\.v2\.([\w.]+)"')
_SHIM_MAP = None


def shim_map() -> dict[tuple[str, ...], tuple[str, ...]]:
    """new path parts -> old path parts, read from the shims move.py leaves at old paths (a whole-file redirect).  When two
    shims point at one module (a module moved twice), the old place outside the new top folders wins."""
    global _SHIM_MAP
    if _SHIM_MAP is None:
        _SHIM_MAP = {}
        for f in iter_files():
            t = f.read_text(errors="replace")
            if len(t) > 600 or "Moved to" not in t:
                continue
            m = _SHIM_RX.search(t)
            if not m:
                continue
            old = tuple(module_of(f)[len(PKG) + 1:].split("."))
            new = tuple(m.group(1).split("."))
            if new not in _SHIM_MAP or (_SHIM_MAP[new][0] in NEW_TOP and old[0] not in NEW_TOP):
                _SHIM_MAP[new] = old
    return _SHIM_MAP


def old_place(p: tuple[str, ...], depth: int = 0) -> tuple[str, ...]:
    """the path parts a moved module had before the move.  An explicit MOVED_PREFIX entry of two or more parts wins; then a
    batch move <layer>/<old tree>/... or runs/data/<old tree>/... (USER 2026-11-23: one subfolder per old tree inside each
    layer folder; <layer>/pan, /democ, ... came from nero/<sub>/); then the one-part MOVED_PREFIX entries (checks/ = stack/checks)."""
    sm = shim_map()
    for k in range(len(p), 0, -1):
        if p[:k] in sm:
            q = sm[p[:k]] + p[k:]
            return old_place(q, depth + 1) if q[0] in NEW_TOP and depth < 5 else q     # moved twice: follow the chain
    for new, old in MOVED_PREFIX.items():
        if len(new) > 1 and p[:len(new)] == new:
            return old + p[len(new):]
    if len(p) > 1 and p[0] in NEW_TOP:
        q = p[1:]
        if len(q) > 1 and q[0] == "data" and q[1] in OLD_TREES:
            q = q[1:]
        if len(q) > 1 and q[0] in OLD_TREES:
            return q
        if len(q) > 1 and q[0] in NERO_SUBTREES:
            return ("nero",) + q
    for new, old in MOVED_PREFIX.items():
        if len(new) == 1 and p[:1] == new:
            return old + p[1:]
    return p


def bucket_of_parts(p: tuple[str, ...]) -> str:
    """p = path parts below world_model/v2 with no .py suffix (package __init__ dropped).  A moved module keeps the bucket
    (and so the rules) of its old place."""
    if not p:
        return "other"
    p = old_place(p)
    top = p[0]
    if top == "adapters":
        return "adapters"
    if top == "stack":
        if len(p) > 1 and p[1] == "universes":
            return "adapters"
        if len(p) == 1 or p[1] in STACK_PURE_PARTS:
            return "stack_pure"
        return "stack_engine"           # planners, kin, proposer, eval, executor, producers, skills, anything new
    if top == "nero":
        if len(p) > 1 and p[1] == "contents":
            return "nero_contents"
        if len(p) > 1 and p[1] == "pan":
            return "nero_pan"
        return "nero_base"
    if top == "agentchord_probe":
        if len(p) > 1 and p[1] == "nero":
            return "agentchord_nero"
        if len(p) > 1 and p[1] == "coffee_tray":
            return "agentchord_coffee"
        return "other"
    if top == "flmpc":
        # USER 11-09: the BASIC tracker (flmpc/basic.py, flmpc_basic skill) is the ONLY flmpc entry research code may reach; the full FL-MPC
        # (mpc_fl, qp, _sc, ...) stays for teleop / cup demo / latent_hj / house only.  The walk below does not look inside the entry point.
        return "flmpc_basic" if (len(p) > 1 and p[1] == "basic") else "flmpc"
    if top == "house":
        return "teleop" if (len(p) > 1 and p[1] == "teleop") else "house"
    if top == "vlm":
        return "vlm"
    if any(x.startswith("teleop") for x in p):
        return "teleop"
    return "other"


def bucket_of_module(mod: str) -> str:
    if mod == PKG:
        return "other"
    if mod.startswith(PKG + "."):
        return bucket_of_parts(tuple(mod[len(PKG) + 1:].split(".")))
    if mod.split(".")[-1] == "mpc_fl":          # legacy alias of flmpc (experiments/ab_smooth_vs_bangbang)
        return "flmpc"
    return "external"


# ---------------------------------------------------------------- walking
def iter_files():
    for f in sorted(V2.rglob("*.py")):
        rel = f.relative_to(V2)
        if any(part in SKIP_DIRS for part in rel.parts[:-1]):
            continue
        yield f


def module_of(f: Path) -> str:
    parts = list(f.relative_to(ROOT).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def known_modules() -> set[str]:
    return {module_of(f) for f in iter_files()}


class Edge:
    __slots__ = ("file", "line", "src", "dst", "dst_bucket", "src_bucket")

    def __init__(self, file, line, src, dst):
        self.file, self.line, self.src, self.dst = file, line, src, dst
        self.src_bucket, self.dst_bucket = bucket_of_module(src), bucket_of_module(dst)


def collect():
    """Return (edges, probe_method_writes). Every import incl. function-level and relative."""
    mods = known_modules()
    edges: list[Edge] = []
    writes: list[tuple[str, int]] = []
    for f in iter_files():
        rel = str(f.relative_to(V2))
        src = module_of(f)
        is_pkg = f.name == "__init__.py"
        pkg_parts = src.split(".") if is_pkg else src.split(".")[:-1]
        try:
            tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                for a in n.names:
                    edges.append(Edge(rel, n.lineno, src, a.name))
            elif isinstance(n, ast.ImportFrom):
                if n.level:
                    base = pkg_parts[: len(pkg_parts) - (n.level - 1)]
                    mod = ".".join(base + ([n.module] if n.module else []))
                else:
                    mod = n.module or ""
                for a in n.names:
                    sub = f"{mod}.{a.name}"
                    edges.append(Edge(rel, n.lineno, src, sub if sub in mods else mod))
            elif isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                for t in targets:
                    for x in ast.walk(t):
                        if isinstance(x, ast.Attribute) and x.attr == "PROBE_METHOD":
                            writes.append((rel, n.lineno))
    edges = [e for e in edges if e.dst_bucket != "external"]
    return edges, writes


# ---------------------------------------------------------------- violations
def violations() -> list[dict]:
    edges, writes = collect()
    out: list[dict] = []

    def add(rule, e, detail=""):
        out.append({"rule": rule, "file": e.file, "line": e.line, "imported": e.dst, "detail": detail})

    for e in edges:
        sb, db = e.src_bucket, e.dst_bucket
        is_llm = e.dst in LLM_BACKENDS or (e.dst.startswith(PKG + ".") and ".".join((PKG,) + old_place(tuple(e.dst[len(PKG) + 1:].split(".")))) in LLM_BACKENDS)
        if sb in ("stack_pure", "stack_engine") and is_llm:
            add("single_llm_backend", e, f"{sb} -> {e.dst}")
        elif sb == "stack_pure" and db != "stack_pure":
            add("stack_pure_no_outside", e, f"{sb} -> {db}")
        elif sb == "stack_engine":
            if db in FORBIDDEN_FOR_ENGINE and not in_robot_model(e.dst):
                add("stack_engine_no_episode", e, f"{sb} -> {db}")
        if sb == "adapters" and db in FORBIDDEN_FOR_ADAPTERS:
            add("adapters_no_flmpc_teleop", e, f"{sb} -> {db}")
        if sb == "nero_contents" and db in FORBIDDEN_FOR_NERO_CONTENTS:
            add("nero_contents_no_forbidden", e, f"{sb} -> {db}")
        if sb == "agentchord_nero" and db == "nero_contents" and e.dst not in ALLOW_AGENTCHORD_NERO_TO_CONTENTS:
            add("agentchord_nero_no_contents", e, f"{sb} -> {db}")
        if e.file.split("/")[0] in NEW_TOP and e.dst.startswith(PKG + ".") and in_tree(e.dst):
            li, di = LAYER_INDEX[e.file.split("/")[0]], layer_of(e.dst)
            if di is None:
                add("layer_order", e, "unmapped legacy tree")
            elif di > li:
                add("layer_order", e, f"layer {li} imports higher layer {di}")

    # transitive: <bucket> -> (module outside it) -> ... -> flmpc/teleop
    graph: dict[str, list[Edge]] = defaultdict(list)
    for e in edges:
        graph[e.src].append(e)
    seen = set()
    for src_bucket, rule, direct_forbidden in (
            ("nero_contents", "nero_contents_transitive", FORBIDDEN_FOR_NERO_CONTENTS),
            ("adapters", "adapters_transitive", FORBIDDEN_FOR_ADAPTERS)):
        for e in edges:
            if e.src_bucket != src_bucket or e.dst_bucket in {src_bucket} | direct_forbidden:
                continue
            prev = {e.dst: None}
            q = deque([e.dst])
            hit = None
            while q and hit is None:
                m = q.popleft()
                if bucket_of_module(m) == "flmpc_basic":      # the allowed entry point: do not look inside it
                    continue
                for e2 in graph.get(m, ()):
                    if e2.dst_bucket in TRANSITIVE_TARGETS:
                        hit = (m, e2)
                        break
                    if e2.dst not in prev:
                        prev[e2.dst] = m
                        q.append(e2.dst)
            if hit:
                chain, m = [], hit[0]
                while m is not None:
                    chain.append(m)
                    m = prev[m]
                chain = chain[::-1] + [hit[1].dst]
                k = (rule, e.file, e.dst)
                if k not in seen:
                    seen.add(k)
                    add(rule, e, " -> ".join(c.replace(PKG + ".", "") for c in chain))

    for rel, line in writes:
        if rel != PROBE_MODULE_FILE:
            out.append({"rule": "probe_method_single_writer", "file": rel, "line": line,
                        "imported": "PROBE_METHOD", "detail": "assignment to *.PROBE_METHOD"})
    return out


def key(v) -> tuple[str, str, str]:
    return (v["rule"], v["file"], v["imported"])


def dedup(vs: list[dict]) -> list[dict]:
    seen, res = set(), []
    for v in vs:
        if key(v) not in seen:
            seen.add(key(v))
            res.append(v)
    return res


def load_exceptions() -> list[dict]:
    if not EXCEPTIONS_FILE.exists():
        return []
    return json.loads(EXCEPTIONS_FILE.read_text())


def write_exceptions() -> int:
    old = {(x["rule"], x["importer"], x["imported"]): x["reason"] for x in load_exceptions()}
    ents = [{"rule": v["rule"], "importer": v["file"], "imported": v["imported"],
             "reason": old.get(key(v), "two LLM backends; unify later" if v["rule"] == "single_llm_backend" else DEFAULT_REASON)} for v in dedup(violations())]
    ents.sort(key=lambda x: (x["rule"], x["importer"], x["imported"]))
    EXCEPTIONS_FILE.write_text(json.dumps(ents, indent=1) + "\n")
    return len(ents)


def summary() -> str:
    vs = dedup(violations())
    c = Counter(v["rule"] for v in vs)
    lines = [f"{'rule':34s} count", "-" * 42]
    lines += [f"{r:34s} {c.get(r, 0)}" for r in RULES]
    lines.append(f"{'TOTAL':34s} {len(vs)}")
    return "\n".join(lines)


if __name__ == "__main__":
    if "--write-exceptions" in sys.argv:
        print(f"wrote {write_exceptions()} exceptions -> {EXCEPTIONS_FILE}")
    elif "--list" in sys.argv:
        for v in dedup(violations()):
            print(f"{v['rule']}  {v['file']}:{v['line']} -> {v['imported']}  [{v['detail']}]")
    else:
        print(summary())
