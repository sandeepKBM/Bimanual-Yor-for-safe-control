"""adapters/geom_bind.py -- bind the proposer's 2D boxes to the sim's entities.  SIMULATION ONLY.   (G4, 11-20; design G1 sec 3.3)

The proposer's geometry reply names entities and gives, per entity and per room photo, a 2D box [u0, v0, u1, v1] in photo pixels.  The probes measure SIM entities
(geom_probe.ENTITY_NAMES).  This module decides which model entity a sim entity IS, from the pixels only:

  * per photo, per sim entity with >= MIN_VIS_PX visible pixels: the model boxes that hold >= BIND_FRAC of those pixels qualify; the smallest box (area) wins, preferring boxes that hold
    >= FULL_FRAC of them (G4 refinement, see FULL_FRAC);
  * across photos the sim entity's winning model entity must be the same one (else refusal "ambiguous");
  * a model entity that wins sim entities of more than one rigid ASSEMBLY is refused ("split"): the model must re-ask with one entity per object (USER 11-20: no auto-split).
    USER 11-22 (option c): one model entity may cover several sim parts of ONE assembly (e.g. the stacked lower-board boxes of the bookcase); it then binds to all of them
    (Binding.members; Binding.targets keeps one representative sim entity per model entity).  Assembly = see assembly_ids / static_family;
  * a role entity (carried / goal_support / start_support) must bind >= 1 sim entity; the carried one exactly CARRIED (the sim entity of the carried object), and CARRIED is bound only by the carried one;
  * a visible sim entity (>= MIN_VIS_PX in some photo) that no box claims: refusal "uncovered".  The re-ask shows the photo label and the segment's pixel box ONLY
    (USER 11-20); no sim name, no metre.
The binder gives no 3-D number to the model.  The refusal's `evidence` text and `items` carry the model's own entity names, photo labels and integer pixels only.
`report` (internal; never put into a prompt) lists the sim names behind each decision.

SEGMENTATION = privileged sim segmentation of the TRUE scene (ASSUMED stand-in for the robot's own segmenter).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from world_model.v2.core.worlds import base_scene as _BSC
from world_model.v2.perception.carry import geom_probe as _GP

BIND_FRAC = 0.6   # ASSUMED: a sim entity binds to a model box when >= 60 % of its visible pixels in that photo lie inside the box
FULL_FRAC = 0.9   # ASSUMED (G4 deviation from the 11-20 design "smallest qualifying box wins", raised to the owner): a box holding >= 90 % of the entity's visible pixels is "full"; when any full box exists the smallest FULL box wins, else the smallest qualifying box (>= BIND_FRAC).  Why: a support mostly hidden behind the object it carries (box_bookcase w04 room_front: counter 78 % inside the crate's box) would otherwise go to the smaller crate box
MIN_VIS_PX = 200  # ASSUMED: a sim entity with fewer visible pixels in every photo is "not seen" (not an uncovered-collidable refusal); at the 2208x1242 room photos
CARRIED = _BSC.CARRIED
SUPPORT_FIRST = tuple(_BSC.GOAL_GEOMS.values())   # MODEL: representative sim entity of a multi-part model entity = the first of these it owns (the goal-support geom of the scene: for a shelf_unit the board whose top is the counter top, backends/scenes/base_scene.py _add_bookcase), else the first by name
ROLE_NAMES = ("carried", "goal_support", "start_support")
SCENE_GEOM = {"pan_table": "pan_table_top"}   # sim entity -> scene geom name (geom_world.entity_geom); other entities keep their name
REFUSAL_PRIORITY = ("invalid_boxes", "ambiguous", "split", "role_entity", "uncovered")


_FAMILY = _BSC.static_families()


def static_family(name):
    """assembly key of a STATIC sim entity (all are geoms of the MuJoCo world body, so the body tree alone cannot tell them apart): the boards of a shelf_unit support are one object (the scene builder
    makes them one piece of furniture, pairwise touching: core/worlds/base_scene.static_families); every other static entity (counter, counter 2, their tables, pan_table) is a separate scene
    object, though they touch.  MODEL (scene builders); tests check it against the compiled model."""
    return _FAMILY.get(name, name)


def assembly_ids(m, geom_ent=None):
    """-> {sim entity: assembly id} from the COMPILED model.  Entity on a body with its own DOF chain (crate = body obj, free joint): id 'body:<weld root name>' (geoms on bodies rigidly connected
    through no joint share the MuJoCo weld root, body_weldid).  Entity on the world body (weld root 0): static_family.  An entity whose geoms sit on different weld roots is its own id (never merged).  MODEL."""
    geom_ent = geom_ent if geom_ent is not None else sim_geom_map(m)
    roots = {}
    for g, n in geom_ent.items():
        roots.setdefault(n, set()).add(int(m.body_weldid[m.geom_bodyid[g]]))
    out = {}
    for n, rs in roots.items():
        if len(rs) != 1:
            out[n] = f"multi:{n}"
        else:
            r = next(iter(rs))
            out[n] = f"static:{static_family(n)}" if r == 0 else f"body:{m.body(r).name}"
    return out


@dataclass
class Binding:
    entity_geom: dict = field(default_factory=dict)   # model entity -> scene geom name (non-carried bound entities); for GeomWorld(entity_geom=...)
    targets: dict = field(default_factory=dict)       # model entity -> sim entity name (geom_probe.ENTITY_NAMES); for geom_probe_run mapping
    members: dict = field(default_factory=dict)       # model entity -> ALL sim entities it covers (one assembly; USER 11-22); targets[n] is one of them
    report: dict = field(default_factory=dict)        # internal (sim names, pixel counts); never shown to the model
    refusal: "dict | None" = None                      # None = bound; else dict(kind, kinds, items, evidence): items/evidence are model-safe


def segmentation_views(m, d, world, size=None):
    """-> [dict(label, gimg)] for the four room cameras: see nero.contents.geom_probe.segmentation_views."""
    return _GP.segmentation_views(m, d, world, size=size)


def sim_geom_map(m, task=None):
    """-> {geom_id: sim entity name} over the sim entity names present in the model: geom_probe.entity_names(task) (the task's scene; None = every scene's)."""
    GP = _GP
    out = {}
    for n in GP.entity_names(task):
        try:
            ids = GP.entity_geoms(m, n)
        except ValueError:
            continue
        for g in ids:
            out[int(g)] = n
    return out


def _parse_reply(reply, labels):
    """-> (entities [dict(name, roles, boxes {label: (u0, v0, u1, v1)})], None) or (None, message)."""
    import json
    if isinstance(reply, str):
        try:
            reply = json.loads(reply)
        except ValueError as e:
            return None, f"reply is not JSON: {e}"
    if not isinstance(reply, dict) or not isinstance(reply.get("entities"), list):
        return None, "reply must be an object with an 'entities' list"
    ents = []
    for i, ed in enumerate(reply["entities"]):
        if not isinstance(ed, dict) or not isinstance(ed.get("name"), str) or not ed["name"]:
            return None, f"entities[{i}]: missing name"
        name = ed["name"]
        roles = ed.get("roles") or []
        if not isinstance(roles, list):
            return None, f"entity {name!r}: roles must be a list"
        raw = ed.get("boxes") or {}
        if not isinstance(raw, dict):
            return None, f"entity {name!r}: boxes must be an object {{photo: [u0, v0, u1, v1]}}"
        boxes = {}
        for lb, b in raw.items():
            if lb not in labels:
                return None, f"entity {name!r}: unknown photo {lb!r}; have {list(labels)}"
            try:
                u0, v0, u1, v1 = (float(x) for x in b)
                if len(b) != 4:
                    raise TypeError
            except (TypeError, ValueError):
                return None, f"entity {name!r} photo {lb!r}: box must be [u0, v0, u1, v1] numbers"
            if not all(math.isfinite(x) for x in (u0, v0, u1, v1)) or u1 <= u0 or v1 <= v0:
                return None, f"entity {name!r} photo {lb!r}: box needs finite u0 < u1 and v0 < v1"
            boxes[lb] = (u0, v0, u1, v1)
        if any(e["name"] == name for e in ents):
            return None, f"entity name {name!r} appears twice"
        ents.append(dict(name=name, roles=[str(r) for r in roles], boxes=boxes))
    return ents, None


def _pixels(views, geom_ent):
    """-> {label: {sim entity: (ys, xs)}} of the pixels each sim entity covers (no entity key when it covers none)."""
    top = max(geom_ent) + 2 if geom_ent else 2
    names = sorted(set(geom_ent.values()))
    lut = np.full(top, -1, np.int16)
    for g, n in geom_ent.items():
        lut[g + 1] = names.index(n)
    out = {}
    for v in views:
        g = np.asarray(v["gimg"])
        idx = lut[np.clip(g + 1, 0, top - 1)]
        idx = np.where(g >= 0, idx, -1)
        per = {}
        for k, n in enumerate(names):
            ys, xs = np.nonzero(idx == k)
            if len(ys):
                per[n] = (ys, xs)
        out[v["label"]] = per
    return out


def _pbox(ys, xs):
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def bind_from_views(reply, views, geom_ent, assembly=None):
    """the binding rule on given segmentation views (geom_ent = {geom id: sim entity}).  -> Binding.  No simulation needed.
    assembly = {sim entity: assembly id} (assembly_ids(m)); None = static_family / own name (same answer for the scene entities)."""
    labels = [v["label"] for v in views]
    ents, bad = _parse_reply(reply, labels)
    if bad:
        return _refuse(Binding(), [dict(kind="invalid_boxes", message=bad)])
    pix = _pixels(views, geom_ent)
    sims = sorted(set(geom_ent.values()))
    area = {(e["name"], lb): (b[2] - b[0]) * (b[3] - b[1]) for e in ents for lb, b in e["boxes"].items()}
    won = {s: {} for s in sims}                 # sim -> {photo: model name}
    vis = {s: {} for s in sims}                 # sim -> {photo: n pixels}
    amb_tie = {s: [] for s in sims}
    for lb in labels:
        for s in sims:
            if s not in pix[lb]:
                continue
            ys, xs = pix[lb][s]
            vis[s][lb] = int(len(ys))
            if len(ys) < MIN_VIS_PX:
                continue
            cand = []
            for e in ents:
                b = e["boxes"].get(lb)
                if b is None:
                    continue
                inside = ((xs + 0.5 >= b[0]) & (xs + 0.5 <= b[2]) & (ys + 0.5 >= b[1]) & (ys + 0.5 <= b[3])).mean()
                if inside >= BIND_FRAC:
                    cand.append((area[(e["name"], lb)], e["name"], float(inside)))
            if cand:
                full = [c for c in cand if c[2] >= FULL_FRAC]
                cand = sorted(full or cand)
                won[s][lb] = cand[0][1]
                tie = sorted({n for a, n, _ in cand if a == cand[0][0]})
                if len(tie) > 1:
                    amb_tie[s].append(dict(photo=lb, entities=tie))
    items = []
    bound = {}                                   # sim -> model name
    for s in sims:
        names = sorted(set(won[s].values()))
        if len(names) > 1 or amb_tie[s]:
            items.append(dict(kind="ambiguous", entities=sorted(set(names) | {n for t in amb_tie[s] for n in t["entities"]}),
                              photos=sorted(set(won[s]) | {t["photo"] for t in amb_tie[s]})))
        elif names:
            bound[s] = names[0]
    parts = {}
    for s, n in bound.items():
        parts.setdefault(n, []).append(s)
    asm = dict(assembly) if assembly is not None else {s: f"static:{static_family(s)}" for s in sims}
    for n in sorted(parts):
        n_asm = len({asm.get(s, s) for s in parts[n]})
        if n_asm > 1:                                  # USER 11-22: several parts of ONE assembly are fine; different assemblies = split
            items.append(dict(kind="split", entity=n, n_objects=n_asm))
    role_of = {e["name"]: [r for r in e["roles"] if r in ROLE_NAMES] for e in ents}
    for e in ents:
        n = e["name"]
        ss = sorted(s for s, mn in bound.items() if mn == n)
        for r in role_of[n]:
            if r == "carried":
                if ss != [CARRIED]:
                    items.append(dict(kind="role_entity", entity=n, role=r, why="the carried entity must be exactly one object, the crate" if ss else "no box of this entity covers an object"))
            elif not ss:
                items.append(dict(kind="role_entity", entity=n, role=r, why="no box of this entity covers an object"))
    for s, n in bound.items():
        if s == CARRIED and "carried" not in role_of[n]:
            items.append(dict(kind="role_entity", entity=n, role="carried", why="this entity covers the crate but does not have the role carried"))
    for s in sims:
        if vis[s] and max(vis[s].values()) >= MIN_VIS_PX and s not in bound and not won[s] and not amb_tie[s]:
            lb = max(vis[s], key=lambda k: vis[s][k])
            items.append(dict(kind="uncovered", photo=lb, box=_pbox(*pix[lb][s])))
    report = dict(visible_px=vis, won=won, bound=dict(bound), min_vis_px=MIN_VIS_PX, bind_frac=BIND_FRAC, segmentation="privileged sim segmentation (ASSUMED stand-in)")
    b = Binding(report=report)
    if items:
        return _refuse(b, items)
    for n, ss in parts.items():
        rep = next((x for x in SUPPORT_FIRST if x in ss), ss[0])
        b.members[n] = sorted(ss)
        b.targets[n] = rep
        if rep != CARRIED:
            b.entity_geom[n] = SCENE_GEOM.get(rep, rep)
    return b


def expand_parts(b, gs):
    """USER 11-22: give every extra sim part of a multi-part model entity its own geometry-set entity, so each part gets its own readings and interval exactly as if bound alone.
    The model entity n keeps its name, roles and the representative part (targets[n]); each other part s gets a copy of n's priors under the opaque label 'n#k' (no sim name; no role),
    with targets / members / entity_geom of its own.  Mutates gs and b; -> {n: [labels]}.  Fail-closed rules are those of a single entity (no reading -> compose(strict) GeometryMissing)."""
    import copy
    added = {}
    for n in sorted(b.members):
        extra = [x for x in b.members[n] if x != b.targets[n]]
        for k, x in enumerate(extra, 2):
            lb = f"{n}#{k}"
            if lb in gs.entities:
                raise ValueError(f"entity label {lb!r} already exists")
            e = copy.deepcopy(gs.entities[n])
            e.name, e.roles = lb, set()
            gs.entities[lb] = e
            b.targets[lb], b.members[lb], b.entity_geom[lb] = x, [x], SCENE_GEOM.get(x, x)
            added.setdefault(n, []).append(lb)
    b.report["parts"] = added
    return added


def exact_bind(b, names, assembly=None):
    """True when the binding is EXACT for the fixture entities `names` (each named like its sim entity): every entity binds exactly its own sim entity, OR (USER 11-22) it binds all the sim parts of the one
    assembly that its own sim entity belongs to (members[n] == the true parts, per `assembly` or static_family)."""
    if b.refusal is not None or set(b.targets) != set(names):
        return False
    sims = {s for ss in b.members.values() for s in ss}
    asm = dict(assembly) if assembly is not None else {s: f"static:{static_family(s)}" for s in sims}
    for n, ss in b.members.items():
        if ss == [n]:
            continue
        true_parts = sorted(s for s in sims if asm[s] == asm.get(n))
        if n not in ss or sorted(ss) != true_parts:
            return False
    return True


def _refuse(b, items):
    kinds = [k for k in REFUSAL_PRIORITY if any(i["kind"] == k for i in items)]
    lines = []
    for i in items:
        k = i["kind"]
        if k == "invalid_boxes":
            lines.append(f"the boxes could not be read: {i['message']}")
        elif k == "ambiguous":
            lines.append(f"one object is covered by the boxes of {i['entities']} (photos {i['photos']}); give each object one box per photo that shows it, boxes of different entities must not share an object")
        elif k == "split":
            lines.append(f"entity {i['entity']!r} covers {i['n_objects']} separate objects; give one entity per object (one box each)")
        elif k == "role_entity":
            lines.append(f"entity {i['entity']!r} (role {i['role']}): {i['why']}")
        elif k == "uncovered":
            lines.append(f"an object in photo {i['photo']} at pixel box {i['box']} [u0, v0, u1, v1] is covered by no entity box; add an entity with boxes for it")
    b.refusal = dict(kind=kinds[0], kinds=kinds, items=items, evidence="\n".join(lines))
    b.entity_geom, b.targets, b.members = {}, {}, {}
    return b


def bind_entities(reply, m, d, world, size=None, task=None):
    """bind the reply's entity boxes to the sim entities of the TRUE scene (m, d): renders the four room segmentation views at `size` (default 2208x1242) -> Binding.  task: the task whose scene
    names the sim entities (None = every scene's)."""
    gm = sim_geom_map(m, task)
    return bind_from_views(reply, segmentation_views(m, d, world, size=size), gm, assembly=assembly_ids(m, gm))
