"""nero/contents/box_score.py -- step 10 (K1 design, Part 1): score a model's FIRST geometry reply (priors + 2D boxes) against the scene truth.  SIMULATION ONLY, offline scoring.

What it does
  * truth_boxes(world)  the 5 scored elements of box_bookcase as 3D boxes (geom_probe.true_box, for scoring only) and the visible-pixel 2D box of each in the four room4 photos.
  * score(reply, truth) PURE: parse (last JSON object), status ok | invalid | refusal, match the reply's entities to the elements, per-element IoU3d / containment / errors /
                        IoU2d, summary.  `score` = mean 3D IoU of the midpoint boxes over the 5 elements (missing = 0).  Priors are the proposer's guesses (ASSUMED by definition);
                        the checker never uses them.
  * run(...)            per world: render the room4 photos, ONE request per model (system = prompt.geo_system(), user = prompt.geo_first_prompt(task)), score, append a row.
  * table(rows, out)    table.md + summary.json.

Owner recipe (the live calls are the owner's; this module never makes one unless `run` is given a live spec and BIMANUAL_NO_NETWORK is not 1)
  offline smoke      BIMANUAL_NO_NETWORK=1 PYTHONPATH=. python -m world_model.v2.runs.carry.box_score run --worlds 0 --specs fake --out DIR
  live (20 calls)    PYTHONPATH=. python -m world_model.v2.runs.carry.box_score run --worlds 0-9 --out DIR
                     (default specs: claude:claude-sonnet-5-5:high, then the Codex spec of nero/pan/llm.py; strictly sequential; one request per model per world; resume skips done
                      (world, spec) pairs, retries error / cache_miss / missing_photo rows)
  replay check       BIMANUAL_NO_NETWORK=1 PYTHONPATH=. python -m world_model.v2.runs.carry.box_score run --worlds 0-9 --out DIR --offline   -> table.md identical byte for byte
  table only         python -m world_model.v2.runs.carry.box_score table --out DIR
Output: DIR/rows.jsonl, table.md, summary.json, llm_cache/ (CachedVLM records), photos/ (--photo-dir; keep them: the cache key hashes the PNG bytes, the row stores each sha256).

Bounds: every number below is tagged ASSUMED or MODEL (AGENTS.md bounds rule).  Guarantee type of the whole thing: `sampled`, n worlds, one request per model per world; examples, not rates.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

from world_model.v2.core import geometry as GM
from world_model.v2.proposer import geo_schema as GSC
from world_model.v2.proposer import propose as PP
from world_model.v2.proposer import prompt as PR
from world_model.v2.proposer import schema as SCH

FIELDS = GM.FIELDS                      # cx cy cz sx sy sz yaw
SONNET = "claude:claude-sonnet-5-5:high"   # decisions 11-20: the run proposer
CODEX = "codex:gpt-5.6-sol:high"           # = nero/pan/llm.DEFAULT (read lazily in default_specs()); step-10 comparison only
WORLDS = tuple(range(10))               # ASSUMED protocol (D10-5): box_bookcase varied worlds 0-9
TASK = "box_bookcase"
PHOTOS = ("room_front", "room_left", "room_back", "room_right")

MATCH_GATE_M = 0.30   # ASSUMED (D10-4): a reply entity with 3D IoU 0 is matched to an element only if its centre is within this distance
GROUP_GATE_M = 0.10   # ASSUMED (D10-4): a reply entity belongs to a group element (bookcase) when its centre is inside the element's truth box grown by this
VIS_MIN_PX = 200      # ASSUMED (D10-4): an element is visible in a photo when >= this many segmentation pixels (= geom_probe.MIN_POINTS)
TOL = 1e-9            # containment tolerance on the interval ends [same units as the field]
_BIG = 1e6            # cost of a forbidden pair in the assignment

_BOOK_BOARDS = ("bookcase_back", "bookcase_side_left", "bookcase_side_right", "bookcase_l1_base", "bookcase_l1_floor", "bookcase_mid", "bookcase_top", "bookcase_plinth")

# ASSUMED scoring choice (D10-1).  parts = what the 2D truth covers (visible pixels of these geoms); alternates = the 3D truth boxes a reply may legitimately mean
# (a box, or a union of scene entities).  Part / alternate names are geom_probe entity names (+ "pan_table_legs" = the four legs).
ELEMENTS = (
    dict(name="crate", kind="object", role="carried", group=False, parts=("crate",), alternates=(("crate",),)),
    dict(name="counter", kind="support", role="start_support", group=False, parts=("counter",), alternates=(("counter",),)),
    dict(name="goal_support", kind="support", role="goal_support", group=False, parts=("bookcase_l1_floor",),
         alternates=(("bookcase_l1_floor",), ("bookcase_l1_floor", "bookcase_plinth"))),
    dict(name="table", kind="support", role=None, group=False, parts=("pan_table",), alternates=(("pan_table",), ("pan_table", "pan_table_legs"))),
    dict(name="bookcase", kind="obstacle", role=None, group=True, parts=_BOOK_BOARDS, alternates=(_BOOK_BOARDS,)),
)
_BY_NAME = {e["name"]: e for e in ELEMENTS}
ANCHORS = {"carried": "crate", "goal_support": "goal_support"}    # reply role -> element


# ---------------------------------------------------------------------------------------------------------------------------------- geometry (numpy only; shapely is not in the env)
def _rect(cx, cy, sx, sy, yaw):
    """-> (4, 2) corners, counter-clockwise, of the xy rectangle (full sizes sx, sy) rotated by yaw about its centre."""
    c, s = math.cos(yaw), math.sin(yaw)
    loc = np.array([[sx / 2, sy / 2], [-sx / 2, sy / 2], [-sx / 2, -sy / 2], [sx / 2, -sy / 2]])
    R = np.array([[c, -s], [s, c]])
    return loc @ R.T + np.array([cx, cy])


def _area(poly):
    p = np.asarray(poly, float)
    if len(p) < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def _clip(subject, clip):
    """Sutherland-Hodgman: the part of the convex polygon `subject` inside the convex counter-clockwise polygon `clip`."""
    out = [tuple(p) for p in np.asarray(subject, float)]
    cl = np.asarray(clip, float)
    for i in range(len(cl)):
        if not out:
            return np.zeros((0, 2))
        a, b = cl[i], cl[(i + 1) % len(cl)]
        inp, out = out, []

        def side(p):
            return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])

        for j in range(len(inp)):
            p, q = np.array(inp[j]), np.array(inp[(j + 1) % len(inp)])
            sp, sq = side(p), side(q)
            if sp >= 0:
                out.append(tuple(p))
            if (sp >= 0) != (sq >= 0):
                t = sp / (sp - sq)
                out.append(tuple(p + t * (q - p)))
    return np.array(out) if out else np.zeros((0, 2))


def iou3d(a, b):
    """IoU of two upright yawed boxes (dicts with FIELDS): xy polygon intersection area x z overlap / union volume."""
    pa = _rect(a["cx"], a["cy"], a["sx"], a["sy"], a["yaw"])
    pb = _rect(b["cx"], b["cy"], b["sx"], b["sy"], b["yaw"])
    inter_xy = _area(_clip(pa, pb)) if len(pa) and len(pb) else 0.0
    zo = min(a["cz"] + a["sz"] / 2, b["cz"] + b["sz"] / 2) - max(a["cz"] - a["sz"] / 2, b["cz"] - b["sz"] / 2)
    inter = inter_xy * max(zo, 0.0)
    va, vb = a["sx"] * a["sy"] * a["sz"], b["sx"] * b["sy"] * b["sz"]
    u = va + vb - inter
    return float(inter / u) if u > 0 else 0.0


def iou2d(a, b):
    """IoU of two axis-aligned pixel boxes [u0, v0, u1, v1]."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / u) if u > 0 else 0.0


def _mid_box(priors):
    """midpoints of the 7 prior intervals; None when any field is missing."""
    if not all(f in priors for f in FIELDS):
        return None
    return {f: 0.5 * (float(priors[f][0]) + float(priors[f][1])) for f in FIELDS}


def _turn(tb, k):
    """the truth box seen as the same rectangle turned by k * 90 deg: yaw + k pi/2, sx and sy swapped for odd k."""
    b = dict(tb)
    b["yaw"] = tb["yaw"] + k * math.pi / 2
    if k % 2:
        b["sx"], b["sy"] = tb["sy"], tb["sx"]
    return b


def _align(priors, tb):
    """-> (k, aligned truth box): k in -2..2 such that tb.yaw + k pi/2 lies in the yaw prior (the one nearest the prior midpoint when several, the k nearest the midpoint when none).
    No yaw prior: k = 0."""
    if "yaw" not in priors:
        return 0, dict(tb)
    lo, hi = float(priors["yaw"][0]), float(priors["yaw"][1])
    mid = 0.5 * (lo + hi)
    ks = sorted(range(-2, 3), key=lambda k: abs(tb["yaw"] + k * math.pi / 2 - mid))
    inside = [k for k in ks if lo - TOL <= tb["yaw"] + k * math.pi / 2 <= hi + TOL]
    k = (inside or ks)[0]
    return k, _turn(tb, k)


def _wrap90(a):
    return (a + math.pi / 4) % (math.pi / 2) - math.pi / 4


def _frame(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, s], [-s, c]])        # world xy -> box frame


def _union_of_boxes(boxes, yaw):
    """one upright box (FIELDS, yaw = `yaw`) enclosing the given boxes: corners in the frame rotated by yaw, AABB there, back to world."""
    R = _frame(yaw)
    pts, zlo, zhi = [], [], []
    for b in boxes:
        for p in _rect(b["cx"], b["cy"], b["sx"], b["sy"], b["yaw"]):
            pts.append(R @ p)
        zlo.append(b["cz"] - b["sz"] / 2)
        zhi.append(b["cz"] + b["sz"] / 2)
    P = np.array(pts)
    lo, hi = P.min(0), P.max(0)
    c = R.T @ (0.5 * (lo + hi))
    return dict(cx=float(c[0]), cy=float(c[1]), cz=float(0.5 * (min(zlo) + max(zhi))), sx=float(hi[0] - lo[0]), sy=float(hi[1] - lo[1]), sz=float(max(zhi) - min(zlo)), yaw=float(yaw))


def _dist(a, b):
    return float(math.sqrt(sum((a[k] - b[k]) ** 2 for k in ("cx", "cy", "cz"))))


# ---------------------------------------------------------------------------------------------------------------------------------- reply -> entities
def _entities(obj):
    """the reply's entities in reply order: dict(name, kind, roles, priors {field: [lo, hi]}, mid, boxes).  Call only after GM.parse_priors accepted obj (priors are then valid)."""
    out = []
    for ed in obj["entities"]:
        pri = {k: [float(v[0]), float(v[1])] for k, v in (ed.get("priors") or {}).items() if k in FIELDS}
        roles = ed.get("roles") or []
        out.append(dict(name=ed["name"], kind=ed.get("kind"), roles=[r for r in roles if isinstance(r, str)], priors=pri, mid=_mid_box(pri), boxes=ed.get("boxes")))
    return out


def _valid_box2d(b):
    return (isinstance(b, (list, tuple)) and len(b) == 4 and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in b)
            and b[0] < b[2] and b[1] < b[3])


def _boxes_of(ent, photos):
    """-> ({label: [u0, v0, u1, v1]} the valid ones, [error strings])."""
    raw, errs, ok = ent.get("boxes"), [], {}
    if raw is None or raw == {}:
        return ok, errs
    if not isinstance(raw, dict):
        return ok, [f"{ent['name']}: boxes is not an object"]
    for lab, b in raw.items():
        if lab not in photos:
            errs.append(f"{ent['name']}: unknown photo label {lab!r}")
        elif not _valid_box2d(b):
            errs.append(f"{ent['name']}.{lab}: malformed box {b!r}")
        else:
            ok[lab] = [float(x) for x in b]
    return ok, errs


# ---------------------------------------------------------------------------------------------------------------------------------- matching
def _best_alt(mid, el):
    """-> (alternate index, iou3d, centre distance) of the best truth alternate for a midpoint box (max IoU, then min distance)."""
    best = None
    for i, tb in enumerate(el["alternates"]):
        key = (-iou3d(mid, tb), _dist(mid, tb))
        if best is None or key < best[0]:
            best = (key, i)
    return best[1], -best[0][0], best[0][1]


def _in_grown(mid, tb, grow):
    """True when the centre of `mid` is inside the truth box grown by `grow` (in the truth yaw frame)."""
    d = _frame(tb["yaw"]) @ np.array([mid["cx"] - tb["cx"], mid["cy"] - tb["cy"]])
    return bool(abs(d[0]) <= tb["sx"] / 2 + grow and abs(d[1]) <= tb["sy"] / 2 + grow and abs(mid["cz"] - tb["cz"]) <= tb["sz"] / 2 + grow)


def _match(ents, truth):
    """-> dict(assigned {element: entity index}, anchored {element: bool}, role_dup {role: [names]}, members [entity index], extras [names]).  Deterministic."""
    from scipy.optimize import linear_sum_assignment
    els = truth["elements"]
    assigned, anchored, role_dup = {}, {}, {}
    used = set()
    for role, en in ANCHORS.items():
        idx = [i for i, e in enumerate(ents) if role in e["roles"]]
        if len(idx) > 1:
            role_dup[role] = [ents[i]["name"] for i in idx]
        if idx:
            assigned[en] = idx[0]
            anchored[en] = True
            used.add(idx[0])
    carried = assigned.get("crate") if anchored.get("crate") else None
    # group elements: every non-carried entity whose midpoint centre is inside the element's truth box grown by GROUP_GATE_M
    members = {}
    for name, el in els.items():
        if el["group"]:
            members[name] = [i for i, e in enumerate(ents) if i != carried and e["mid"] is not None and _in_grown(e["mid"], el["alternates"][0], GROUP_GATE_M)]
    member_idx = {i for v in members.values() for i in v}
    todo = [n for n, el in els.items() if not el["group"] and n not in assigned]
    pool = [i for i, e in enumerate(ents) if i not in used and e["mid"] is not None]
    if todo and pool:
        cost = np.full((len(todo), len(pool)), _BIG)
        for r, n in enumerate(todo):
            for c, i in enumerate(pool):
                if i in member_idx and n != "goal_support":
                    continue
                _, io, ds = _best_alt(ents[i]["mid"], els[n])
                if io == 0.0 and ds > MATCH_GATE_M:
                    continue
                cost[r, c] = (1.0 - io) + ds / 10.0
        for r, c in zip(*linear_sum_assignment(cost)):
            if cost[r, c] < _BIG / 2:
                assigned[todo[r]] = pool[c]
                anchored[todo[r]] = False
                used.add(pool[c])
    extras = [e["name"] for i, e in enumerate(ents) if i not in used and i not in member_idx]
    return dict(assigned=assigned, anchored=anchored, role_dup=role_dup, members=members, extras=extras)


# ---------------------------------------------------------------------------------------------------------------------------------- per-element scoring
def _missing_element(el_t, photos):
    return dict(matched=None, role_ok=False, alternate=None, iou3d=0.0, iou_xy=0.0, contained={f: False for f in FIELDS}, n_contained=0, width=None, centre_err_m=None,
                centre_err_xy_m=None, size_err_m=None, yaw_err_deg=None, incomplete=[], iou2d={p: (0.0 if el_t["box2d"].get(p) else None) for p in photos}, missing_view=[], box_errors=[],
                missing=True)


def _score2d(el_t, boxes_by_label, photos):
    """-> (iou2d {photo: float | None}, missing_view [photos], pairs [(reply box | None, truth box)]).  None = truth not visible in that photo (not counted)."""
    out, mv, pairs = {}, [], []
    for p in photos:
        t = el_t["box2d"].get(p)
        if not t:
            out[p] = None
            continue
        r = boxes_by_label.get(p)
        if r is None:
            out[p] = 0.0
            mv.append(p)
        else:
            out[p] = iou2d(r, t)
        pairs.append((r, t))
    return out, mv, pairs


def _score_one(el_t, ent, photos):
    mid = ent["mid"]
    boxes, berrs = _boxes_of(ent, photos)
    i2, mv, pairs = _score2d(el_t, boxes, photos)
    res = dict(matched=ent["name"], role_ok=None, alternate=None, iou3d=0.0, iou_xy=0.0, contained={f: False for f in FIELDS}, n_contained=0, width=None, centre_err_m=None,
               centre_err_xy_m=None, size_err_m=None, yaw_err_deg=None, incomplete=[f for f in FIELDS if f not in ent["priors"]], iou2d=i2, missing_view=mv, box_errors=berrs,
               missing=False, pairs=pairs)
    pri = ent["priors"]
    res["width"] = {f: float(pri[f][1] - pri[f][0]) for f in FIELDS if f in pri}
    if mid is None:
        return res
    ai, io, _ = _best_alt(mid, el_t)
    tb = el_t["alternates"][ai]
    k, tal = _align(pri, tb)
    flat_m, flat_t = dict(mid, cz=0.0, sz=1.0), dict(tb, cz=0.0, sz=1.0)
    res.update(alternate=ai, iou3d=io, iou_xy=iou3d(flat_m, flat_t),
               contained={f: bool(pri[f][0] - TOL <= tal[f] <= pri[f][1] + TOL) for f in FIELDS},
               centre_err_m=_dist(mid, tb), centre_err_xy_m=float(math.hypot(mid["cx"] - tb["cx"], mid["cy"] - tb["cy"])),
               size_err_m={f: float(abs(mid[f] - tal[f])) for f in ("sx", "sy", "sz")}, yaw_err_deg=float(abs(math.degrees(_wrap90(mid["yaw"] - tb["yaw"])))))
    res["n_contained"] = sum(res["contained"].values())
    return res


def _score_group(el_t, ents, idxs, photos):
    tb = el_t["alternates"][0]
    mids = [ents[i]["mid"] for i in idxs]
    ub = _union_of_boxes(mids, tb["yaw"])
    by_label, berrs = {}, []
    for i in idxs:
        b, e = _boxes_of(ents[i], photos)
        berrs += e
        for lab, box in b.items():
            cur = by_label.get(lab)
            by_label[lab] = box if cur is None else [min(cur[0], box[0]), min(cur[1], box[1]), max(cur[2], box[2]), max(cur[3], box[3])]
    i2, mv, pairs = _score2d(el_t, by_label, photos)
    return dict(matched=None, members=[ents[i]["name"] for i in idxs], role_ok=None, alternate=0, iou3d=iou3d(ub, tb), iou_xy=iou3d(dict(ub, cz=0.0, sz=1.0), dict(tb, cz=0.0, sz=1.0)),
                contained=None, n_contained=0, width=None, centre_err_m=_dist(ub, tb), centre_err_xy_m=float(math.hypot(ub["cx"] - tb["cx"], ub["cy"] - tb["cy"])),
                size_err_m={f: float(abs(ub[f] - tb[f])) for f in ("sx", "sy", "sz")}, yaw_err_deg=0.0, incomplete=[], iou2d=i2, missing_view=mv, box_errors=berrs, missing=False,
                pairs=pairs, union_box=ub)


def _fit_scale(pairs):
    """least-squares s minimising |s * reply - truth| over the corners of all (reply, truth) pairs with a reply box; None when there are none."""
    num = den = 0.0
    for r, t in pairs:
        if r is not None:
            num += sum(a * b for a, b in zip(r, t))
            den += sum(a * a for a in r)
    return float(num / den) if den > 0 else None


def _median(v):
    v = [x for x in v if x is not None]
    return float(np.median(v)) if v else None


def _summary(elements, truth, match=None):
    """summary S of one reply (see the module docstring); `elements` = {name: element result}."""
    photos = truth["photos"]
    one = [n for n, e in truth["elements"].items() if not e["group"]]
    sc = float(np.mean([elements[n]["iou3d"] for n in truth["elements"]]))
    cont = sum(elements[n]["n_contained"] for n in one) / (len(FIELDS) * len(one))
    i2 = [v for e in elements.values() for v in e["iou2d"].values() if v is not None]
    pairs = [p for e in elements.values() for p in e.get("pairs", [])]
    s = _fit_scale(pairs)
    at_fit = None
    if s is not None and pairs:
        at_fit = float(np.mean([iou2d([x * s for x in r], t) if r is not None else 0.0 for r, t in pairs]))
    matched = [e for e in elements.values() if not e["missing"] and e["centre_err_m"] is not None]
    ce = [e["centre_err_m"] for e in matched]
    se = [max(e["size_err_m"].values()) for e in matched]
    wm = {f: _median([elements[n]["width"][f] for n in one if elements[n].get("width") and f in elements[n]["width"]]) for f in FIELDS}
    roles = {}
    if match is not None:
        for role, en in ANCHORS.items():
            roles[role] = bool(match["anchored"].get(en) and role not in match["role_dup"])
    return dict(score=sc, contain_frac=float(cont), width_median=wm, iou2d_mean=float(np.mean(i2)) if i2 else None, n_pairs_2d=len(i2),
                n_missing_view=sum(len(e["missing_view"]) for e in elements.values()), n_box_errors=sum(len(e["box_errors"]) for e in elements.values()),
                centre_err_m=dict(median=_median(ce), max=max(ce) if ce else None), size_err_m=dict(median=_median(se), max=max(se) if se else None),
                n_missing=sum(1 for e in elements.values() if e["missing"]), n_extras=len(match["extras"]) if match else 0, role_ok=roles,
                scale_fit=s, iou2d_mean_at_fit=at_fit)


def _score_entities(ents, truth):
    """-> (elements, extras, summary, match) for a list of reply entities."""
    photos = truth["photos"]
    m = _match(ents, truth)
    elements = {}
    for name, el_t in truth["elements"].items():
        if el_t["group"]:
            mem = m["members"].get(name) or []
            elements[name] = _score_group(el_t, ents, mem, photos) if mem else _missing_element(el_t, photos)
        elif name in m["assigned"]:
            e = _score_one(el_t, ents[m["assigned"][name]], photos)
            e["role_ok"] = bool(m["anchored"][name]) if name in ("crate", "goal_support") else None
            if name in ("crate", "goal_support"):
                role = "carried" if name == "crate" else "goal_support"
                if role in m["role_dup"]:
                    e["role_dup"] = m["role_dup"][role]
            elements[name] = e
        else:
            elements[name] = _missing_element(el_t, photos)
    return elements, m["extras"], _summary(elements, truth, m), m


def _all_missing(truth):
    els = {n: _missing_element(e, truth["photos"]) for n, e in truth["elements"].items()}
    fake = dict(anchored={}, role_dup={}, extras=[])
    return els, [], _summary(els, truth, fake)


def _clean(x):
    """JSON-able copy: drops the internal 'pairs' lists, numpy scalars to python."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items() if k != "pairs"}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def score(reply, truth):
    """reply: raw text | dict | None; truth: the JSON-able dict of truth_boxes (tests build it by hand).
    -> dict(status, reason, elements, extras, summary, parse=dict(valid_geo, priors_only), summary_priors_only).
    status: "ok" | "invalid" | "refusal" (run adds "error", "cache_miss", "missing_photo").  Headline of a non-ok reply = all 5 elements missing (score 0)."""
    def finish(status, reason, obj=None, valid=False, priors=False, ents=None):
        if status == "ok":
            els, extras, summ, _ = _score_entities(ents, truth)
            return dict(status=status, reason=reason, elements=_clean(els), extras=extras, summary=_clean(summ), parse=dict(valid_geo=True, priors_only=True), summary_priors_only=None)
        els, extras, summ = _all_missing(truth)
        po = None
        if ents is not None:
            po = _clean(_score_entities(ents, truth)[2])
        return dict(status=status, reason=reason, elements=_clean(els), extras=extras, summary=_clean(summ), parse=dict(valid_geo=False, priors_only=bool(priors)), summary_priors_only=po)

    if reply is None or (isinstance(reply, str) and not reply.strip()):
        return finish("refusal", "empty reply")
    if isinstance(reply, dict):
        obj = reply
    elif isinstance(reply, str):
        try:
            obj = SCH.parse_reply(reply)
        except SCH.PlanRejected:
            return finish("invalid", "no JSON object in the reply")
    else:
        return finish("invalid", f"reply is {type(reply).__name__}, not text or an object")
    ents_raw = obj.get("entities") if isinstance(obj, dict) else None
    if not obj or (isinstance(ents_raw, list) and not ents_raw):
        return finish("refusal", "no entities in the reply")
    try:
        GSC.validate_geo_reply(obj)
        valid, why = True, "ok"
    except (ValueError, TypeError, KeyError, AttributeError) as e:
        valid, why = False, str(e)
    try:
        GM.parse_priors(obj)
        ents = _entities(obj)
    except (ValueError, TypeError, KeyError, AttributeError):
        ents = None
    if valid:
        return finish("ok", "ok", ents=ents)
    return finish("invalid", why, priors=ents is not None, ents=ents)


# ---------------------------------------------------------------------------------------------------------------------------------- truth (MuJoCo; the only physics in this module)
def _settled(world, task=None):
    """(m, d) exactly as plan_images.render_world builds the state the photos show: BS.build_spec (of the task's scene and base when `task` is given), compile, SC.settle(SETTLE_S), mj_forward."""
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    import mujoco
    from world_model.v2.backends.scenes import base_scene as BS
    from world_model.v2.perception.carry import plan_images as PI
    from world_model.v2.backends.scenes import contents as SC
    m = BS.build_spec(world, **({} if task is None else BS.build_kw(task))).compile()
    d = mujoco.MjData(m)
    SC.settle(m, d, PI.SETTLE_S)
    mujoco.mj_forward(m, d)
    return m, d


def _part_gids(m, part):
    """geom ids of a part name: a geom_probe entity, or 'pan_table_legs' = the pan_table_leg* geoms."""
    from world_model.v2.perception.carry import geom_probe as GP
    if part == "pan_table_legs":
        ids = [g for g in range(m.ngeom) if (m.geom(g).name or "").startswith("pan_table_leg")]
        if not ids:
            raise ValueError("no pan_table_leg geoms in the model")
        return sorted(ids)
    return GP.entity_geoms(m, part)


def _union_box(m, d, gids, yaw):
    """one upright box (FIELDS) around the given geoms (corners of every box geom, in the frame rotated by yaw), yaw folded as geom_probe._fold.  MODEL: non-box geoms enter by
    their axis-aligned half extents |R| @ geom_size (exact for boxes in the frame only when upright)."""
    import mujoco
    from world_model.v2.perception.carry import geom_probe as GP
    boxes = []
    for g in gids:
        R = d.geom_xmat[g].reshape(3, 3)
        sz = np.array(m.geom_size[g], float)
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
            sz = np.array([sz[0], sz[0], sz[1] if m.geom_type[g] in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE) else sz[0]])
            R = np.eye(3)
        pts = np.array([d.geom_xpos[g] + R @ (sz * (2 * np.array(s) - 1)) for s in np.ndindex(2, 2, 2)])
        Fr = _frame(yaw)
        xy = pts[:, :2] @ Fr.T
        boxes.append((xy.min(0), xy.max(0), pts[:, 2].min(), pts[:, 2].max()))
    lo = np.array([min(b[0][0] for b in boxes), min(b[0][1] for b in boxes)])
    hi = np.array([max(b[1][0] for b in boxes), max(b[1][1] for b in boxes)])
    zl, zh = min(b[2] for b in boxes), max(b[3] for b in boxes)
    c = _frame(yaw).T @ (0.5 * (lo + hi))
    return GP._fold(c[0], c[1], 0.5 * (zl + zh), hi[0] - lo[0], hi[1] - lo[1], zh - zl, yaw)


def _seg_boxes(m, d, world, size):
    """-> {label: {element: ([u0, v0, u1, v1], n_px) | None}}: the visible-pixel bbox of each element's `parts` in each room4 camera (one segmentation render per camera).
    Occlusion and image clipping included; None when fewer than VIS_MIN_PX pixels."""
    import mujoco
    from world_model.v2.perception.carry import plan_images as PI
    w, h = size
    m.vis.global_.offwidth, m.vis.global_.offheight = max(w, m.vis.global_.offwidth), max(h, m.vis.global_.offheight)
    m.vis.global_.fovy = PI.ROOM_FOVY_DEG
    m.vis.quality.offsamples = 0
    gids = {e["name"]: sorted({g for p in e["parts"] for g in _part_gids(m, p)}) for e in ELEMENTS}
    out = {}
    r = mujoco.Renderer(m, h, w)
    try:
        r.enable_segmentation_rendering()
        for c in PI.room4_cameras(m, d, world):
            r.update_scene(d, camera=PI._look_free_camera(c["pos"], c["look_at"]))
            seg = r.render()
            gimg = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
            row = {}
            for name, ids in gids.items():
                mask = np.isin(gimg, ids)
                n = int(mask.sum())
                if n >= VIS_MIN_PX:
                    vs, us = np.nonzero(mask)
                    row[name] = ([int(us.min()), int(vs.min()), int(us.max()) + 1, int(vs.max()) + 1], n)
                else:
                    row[name] = None
            out[c["label"]] = row
    finally:
        r.close()
    return out


def truth_boxes(world, task=TASK, size=None):
    """-> JSON-able dict(task, size, photos, elements={name: dict(kind, role, group, alternates=[box7, ...], box2d={label: box | None}, n_px={label: int}, src)}, tag).
    The 3D boxes are geom_probe.true_box / unions of its geoms (MODEL: the sim scene, for scoring only); the 2D boxes are visible-pixel bboxes (not amodal)."""
    from world_model.v2.perception.carry import geom_probe as GP
    from world_model.v2.perception.carry import plan_images as PI
    size = tuple(PI.room_size() if size is None else size)
    m, d = _settled(world)
    seg = _seg_boxes(m, d, world, size)
    els = {}
    for e in ELEMENTS:
        alts = []
        for alt in e["alternates"]:
            if len(alt) == 1 and not e["group"]:
                alts.append(GP.true_box(m, d, alt[0]))
            else:
                yaw = GP.true_box(m, d, alt[0])["yaw"]
                gids = sorted({g for p in alt for g in _part_gids(m, p)})
                alts.append(_union_box(m, d, gids, yaw))
        els[e["name"]] = dict(kind=e["kind"], role=e["role"], group=e["group"], alternates=alts,
                              box2d={lab: (seg[lab][e["name"]][0] if seg[lab][e["name"]] else None) for lab in PHOTOS},
                              n_px={lab: (seg[lab][e["name"]][1] if seg[lab][e["name"]] else 0) for lab in PHOTOS},
                              src="MODEL: sim scene (geom_probe.true_box / union of its geoms), 2D = visible-pixel bbox of the segmentation render; for scoring only")
    return dict(task=task, size=list(size), photos=list(PHOTOS), elements=els, tag="truth (hidden from the proposer)")


# ---------------------------------------------------------------------------------------------------------------------------------- run
def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def default_specs():
    from world_model.v2.proposer.pan import llm as LLM
    return (SONNET, LLM.DEFAULT)


def call_record(spec, be, key, out, wall, system, user, paths, labels):
    """one row's call part (the score part is added by run).  Own record, not propose._record (that one writes plan-specific fields)."""
    from world_model.v2.proposer.house.lang.backend import CachedVLM
    from world_model.v2.proposer.pan import llm as LLM
    info = LLM.info(spec)
    out = out or {}
    cache_file = str(Path(be.dir) / f"{key}.json") if isinstance(be, CachedVLM) and key else None
    cli = out.get("cli") or {}
    return dict(spec=spec, model=info["model"], reasoning=info["reasoning"], backend=info["backend"], caveats=info["caveats"], request_hash=key, raw_reply_path=cache_file,
                prompt_version=PR.PROMPT_VERSION, geo_prompt_version=PR.GEO_PROMPT_VERSION,
                prompt_sha=hashlib.sha256((system + "\n" + user).encode()).hexdigest()[:16], system_sha=hashlib.sha256(system.encode()).hexdigest()[:16],
                images=[dict(label=lab, path=str(p), sha256=_sha256(p)) for lab, p in zip(labels, paths)],
                cached=bool(out.get("cached")), wall_s=round(float(wall), 2) if wall is not None else None, latency_s=PP._latency(out, wall) if out and wall is not None else None,
                cli=dict(cli) if cli else None)


def _read_rows(path):
    p = Path(path)
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()] if p.exists() else []


def _append(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row, sort_keys=True, default=str) + "\n")
        f.flush()


FINAL = ("ok", "invalid", "refusal")      # statuses `resume` does not redo


def run(worlds=WORLDS, specs=None, out_dir=None, task=TASK, offline=None, photo_dir=None, timeout_s=None, backend_factory=None, resume=True):
    """Per world, strictly sequential: render the room4 photos, then one request per spec (fixed order), score, append a row to out_dir/rows.jsonl.  -> dict(rows, out_dir, table).
    backend_factory(spec) -> backend (tests); default PP.make_backend(spec, out_dir/llm_cache, offline, timeout_s) (CachedVLM rw; ro when offline or BIMANUAL_NO_NETWORK=1)."""
    from world_model.v2.envs.table_behind import worlds as SM
    from world_model.v2.perception.carry import plan_images as PI
    from world_model.v2.proposer.pan import llm as LLM
    specs = tuple(specs) if specs else default_specs()
    out = Path(out_dir) if out_dir else RESULTS / f"box_score_{datetime.date.today().isoformat()}"
    out.mkdir(parents=True, exist_ok=True)
    photos_dir = Path(photo_dir) if photo_dir else out / "photos"
    rows_path = out / "rows.jsonl"
    system, user = PR.geo_system(), PR.geo_first_prompt(task)
    done = {(r["world"], r["spec"]) for r in _read_rows(rows_path) if r.get("status") in FINAL} if resume else set()
    for i in worlds:
        todo = [s for s in specs if (i, s) not in done]
        if not todo:
            continue
        seed = SM.behind_world(task, i)[0]
        base = dict(world=i, seed=seed, task=task, truth_tag="truth (hidden from the proposer)")
        pi = PI.render_views(task, i, "room4", photos_dir)
        paths = list(pi.paths)
        labels = list(pi.cameras)
        if len(paths) != 4 or not all(Path(p).exists() for p in paths) or labels != list(PHOTOS):
            for s in todo:
                info = LLM.info(s)
                _append(rows_path, dict(base, spec=s, model=info["model"], reasoning=info["reasoning"], backend=info["backend"], caveats=info["caveats"], status="missing_photo",
                                        reason=f"photos: {len(paths)} paths, {sum(Path(p).exists() for p in paths)} exist, cameras {labels}", score=None, request_hash=None))
            continue
        truth = None
        for s in todo:
            be = backend_factory(s) if backend_factory else PP.make_backend(s, out / "llm_cache", offline, timeout_s)
            row = dict(base, photo_assumptions=pi.assumptions)
            try:
                text, o, key, wall = PP._ask(be, system, user, paths)
            except PP.ProposerCacheMiss as e:
                row.update(call_record(s, be, None, None, None, system, user, paths, labels), status="cache_miss", reason=str(e), score=None)
            except (KeyError, RuntimeError) as e:
                row.update(call_record(s, be, None, None, None, system, user, paths, labels), status="error", reason=f"{type(e).__name__}: {e}", score=None)
            else:
                if truth is None:
                    truth = truth_boxes(SM.behind_world(task, i)[1], task)
                res = score(text, truth)
                row.update(call_record(s, be, key, o, wall, system, user, paths, labels), status=res["status"], reason=res["reason"], score=res, reply_text=text)
            _append(rows_path, row)
    rows = _last_rows(_read_rows(rows_path))
    txt = table(rows, out)
    return dict(rows=rows, out_dir=str(out), table=txt)


def _last_rows(rows):
    """the last row of each (world, spec), ordered by first appearance."""
    last = {}
    for r in rows:
        last[(r["world"], r["spec"])] = r
    return list(last.values())


# ---------------------------------------------------------------------------------------------------------------------------------- table
RESULTS = Path(__file__).resolve().parents[2] / "nero" / "results"


def _pct(v, q):
    return float(np.percentile(v, q)) if v else None


def _f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def _spec_stats(rows):
    ok = [r for r in rows if r["status"] == "ok"]
    ss = [r["score"] for r in rows if r.get("score")]                                  # every scored reply (ok / invalid / refusal)
    sc = [s["summary"]["score"] for s in ss]
    n_els = {}
    for name in _BY_NAME:
        els = [s["elements"][name] for s in ss]
        n_els[name] = dict(n=len(els), missing=sum(1 for e in els if e.get("missing")),
                           iou3d_mean=float(np.mean([e["iou3d"] for e in els])) if els else None,
                           iou2d_mean=_median([v for e in els for v in e["iou2d"].values() if v is not None]),
                           centre_err_m_p50=_median([e["centre_err_m"] for e in els if e["centre_err_m"] is not None]),
                           contained_frac=(float(np.mean([e["n_contained"] / len(FIELDS) for e in els])) if els and name != "bookcase" else None))
    ce = [s["summary"]["centre_err_m"]["median"] for s in ss if s["summary"]["centre_err_m"]["median"] is not None]
    cm = [s["summary"]["centre_err_m"]["max"] for s in ss if s["summary"]["centre_err_m"]["max"] is not None]
    se = [s["summary"]["size_err_m"]["median"] for s in ss if s["summary"]["size_err_m"]["median"] is not None]
    sm = [s["summary"]["size_err_m"]["max"] for s in ss if s["summary"]["size_err_m"]["max"] is not None]
    cli = [r.get("cli") or {} for r in rows]
    tok_in = [(c.get("usage") or {}).get("input_tokens") for c in cli]
    tok_out = [(c.get("usage") or {}).get("output_tokens") for c in cli]
    cost = [c.get("cost_usd") for c in cli if c.get("cost_usd") is not None]
    return dict(n_sent=len(rows), n_ok=len(ok), n_invalid=sum(r["status"] == "invalid" for r in rows), n_refusal=sum(r["status"] == "refusal" for r in rows),
                n_error=sum(r["status"] not in FINAL for r in rows), n_scored=len(ss),
                score=dict(mean=float(np.mean(sc)) if sc else None, p50=_pct(sc, 50), min=min(sc) if sc else None),
                contain_frac_mean=float(np.mean([s["summary"]["contain_frac"] for s in ss])) if ss else None,
                centre_err_m=dict(p50=_pct(ce, 50), p95=_pct(ce, 95), max=max(ce) if ce else None, worst_element_max=max(cm) if cm else None, n=len(ce)),
                size_err_m=dict(p50=_pct(se, 50), p95=_pct(se, 95), max=max(se) if se else None, worst_element_max=max(sm) if sm else None, n=len(se)),
                iou2d_mean=float(np.mean([s["summary"]["iou2d_mean"] for s in ss if s["summary"]["iou2d_mean"] is not None])) if any(s["summary"]["iou2d_mean"] is not None for s in ss) else None,
                n_missing_elements=sum(s["summary"]["n_missing"] for s in ss),
                role_ok_rate=dict(carried=float(np.mean([bool(s["summary"]["role_ok"].get("carried")) for s in ss])) if ss else None,
                                  goal_support=float(np.mean([bool(s["summary"]["role_ok"].get("goal_support")) for s in ss])) if ss else None),
                scale_fit_median=_median([s["summary"]["scale_fit"] for s in ss]),
                tokens=dict(input_sum=sum(t for t in tok_in if t), output_sum=sum(t for t in tok_out if t), n_with_usage=sum(t is not None for t in tok_in)),
                cost_usd_sum=float(sum(cost)) if cost else None, elements=n_els)


def table(rows, out_dir):
    """-> the table text; writes out_dir/table.md and out_dir/summary.json.  Deterministic in `rows` (no wall times, no dates)."""
    rows = _last_rows(rows)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    specs = list(dict.fromkeys(r["spec"] for r in rows))
    worlds = sorted({r["world"] for r in rows})
    shas = sorted({r.get("prompt_sha") for r in rows if r.get("prompt_sha")})
    summ = {}
    L = [f"sampled, n = {len(worlds)} worlds (box_bookcase {','.join(map(str, worlds))}, varied geometry: geom_prior ASSUMED ranges), one request per model per world, the same four room4 photos "
         f"(2208x1242, clean sim render, ASSUMED cameras) and the same prompt (prompt_sha {', '.join(shas) or '-'}); priors are the proposer's guesses (ASSUMED by definition) and the checker never uses them.",
         "", f"geometry prompt version {', '.join(sorted({r.get('geo_prompt_version') or '-' for r in rows}))}; score = mean 3D IoU of the midpoint prior boxes over the 5 elements "
         "(crate, counter, goal_support, table, bookcase; missing = 0); a reply that is not valid as a geometry reply scores 0 here; errors / cache misses / missing photos are not scored.", ""]
    for s in specs:
        rs = [r for r in rows if r["spec"] == s]
        st = _spec_stats(rs)
        summ[s] = st
        r0 = rs[0]
        n = st["n_scored"]
        L += [f"## {s}", f"model {r0.get('model')}, reasoning {r0.get('reasoning')}, backend {r0.get('backend')}; caveats: {r0.get('caveats')}", "",
              f"sent {st['n_sent']}: ok {st['n_ok']}, invalid {st['n_invalid']}, refusal {st['n_refusal']}, error / cache_miss / missing_photo {st['n_error']}", "",
              f"- score: mean {_f(st['score']['mean'])}, p50 {_f(st['score']['p50'])}, min {_f(st['score']['min'])} (n = {n})",
              f"- contain_frac mean {_f(st['contain_frac_mean'])} (fields of the 4 one-to-one elements whose truth lies in the prior interval; interval widths are in summary.json)",
              f"- centre error of the midpoint box, per-reply median over matched elements: p50 {_f(st['centre_err_m']['p50'])} m, p95 {_f(st['centre_err_m']['p95'])} m, "
              f"max {_f(st['centre_err_m']['max'])} m over n = {st['centre_err_m']['n']} (worst single element {_f(st['centre_err_m']['worst_element_max'])} m)",
              f"- size error (max of sx, sy, sz), per-reply median: p50 {_f(st['size_err_m']['p50'])} m, p95 {_f(st['size_err_m']['p95'])} m, max {_f(st['size_err_m']['max'])} m over n = {st['size_err_m']['n']}",
              f"- iou2d mean {_f(st['iou2d_mean'])}; missing elements {st['n_missing_elements']}; role_ok rate carried {_f(st['role_ok_rate']['carried'], 2)}, goal_support {_f(st['role_ok_rate']['goal_support'], 2)}; "
              f"scale_fit median {_f(st['scale_fit_median'])} (1.0 = pixels as sent; 0.71 = 1568/2208, 0.58 = 1280/2208 would mean the model saw a resized image)",
              f"- tokens (rows with CLI usage {st['tokens']['n_with_usage']}): input {st['tokens']['input_sum']}, output {st['tokens']['output_sum']}; cost_usd {_f(st['cost_usd_sum'], 4)}", "",
              "| element | n | missing | iou3d mean | iou2d p50 | centre err p50 [m] | fields contained |", "|---|---|---|---|---|---|---|"]
        for name, e in st["elements"].items():
            L.append(f"| {name} | {e['n']} | {e['missing']} | {_f(e['iou3d_mean'])} | {_f(e['iou2d_mean'])} | {_f(e['centre_err_m_p50'])} | {_f(e['contained_frac'], 2)} |")
        L.append("")
        bad = [r for r in rs if r["status"] not in ("ok",)]
        for r in bad:
            L.append(f"- world {r['world']}: {r['status']}: {str(r.get('reason'))[:200]}")
        L.append("")
    txt = "\n".join(L).rstrip() + "\n"
    (out / "table.md").write_text(txt)
    (out / "summary.json").write_text(json.dumps(dict(specs=summ, worlds=worlds, prompt_sha=shas), indent=1, sort_keys=True))
    return txt


# ---------------------------------------------------------------------------------------------------------------------------------- CLI
_ALIAS = {"fake": "mock:fixture", "fake2": "mock:numeric"}      # offline stand-ins (the mock's geometry reply, not a model)


def _worlds(s):
    out = []
    for part in s.split(","):
        m = re.fullmatch(r"(\d+)-(\d+)", part.strip())
        out += list(range(int(m.group(1)), int(m.group(2)) + 1)) if m else [int(part)]
    return tuple(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--worlds", default="0-9")
    r.add_argument("--specs", "--spec", dest="specs", default=None, help="comma list of specs (default: Sonnet then Codex); 'fake' = mock:fixture, 'fake2' = mock:numeric")
    r.add_argument("--out", default=None)
    r.add_argument("--photo-dir", default=None)
    r.add_argument("--offline", action="store_true")
    r.add_argument("--timeout-s", type=float, default=None)
    r.add_argument("--task", default=TASK)
    r.add_argument("--no-resume", action="store_true")
    t = sub.add_parser("table")
    t.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "table":
        print(table(_read_rows(Path(a.out) / "rows.jsonl"), a.out))
        return 0
    specs = [_ALIAS.get(s.strip(), s.strip()) for s in a.specs.split(",")] if a.specs else None
    res = run(worlds=_worlds(a.worlds), specs=specs, out_dir=a.out, task=a.task, offline=a.offline or None, photo_dir=a.photo_dir, timeout_s=a.timeout_s, resume=not a.no_resume)
    print(res["table"])
    print(f"rows: {Path(res['out_dir']) / 'rows.jsonl'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
