"""lang/pick_query.py -- typed phrase -> one proposal id of the current scan.  PURE (no physics, no network, no VLM).  SIMULATION ONLY.

    r = match(text, proposals, frame_w=640)      # proposals = [dict(id, label, box2d=[x0,y0,x1,y1], color=<optional>, ...)]
    r["status"]  CHOSEN | NO_SCAN | NO_MATCH | AMBIGUOUS
    r["chosen_id"] (CHOSEN only), r["candidates"] = [{id, label}] (AMBIGUOUS: the tied ones), r["labels"] = labels in the scan,
    r["rule"] = "exact" | "synonym" (how the label matched), r["why"] = operator-readable sentence.

Rules, in this order; nothing is ever guessed (a tie is AMBIGUOUS, an unknown word is NO_MATCH):
  1. no proposals -> NO_SCAN.
  2. words = lower-case [a-z0-9]+ tokens, each singularised (bottles -> bottle, boxes -> box).  FILLER words are dropped.  SIDE words
     (left, right) and COLOUR words are attributes; every other word is a noun word.
  3. exact: a proposal matches when every noun word is a word of its label.  If none does, synonym: the same test after SYNONYMS maps
     both sides to one canonical word (mug ~ cup).  A query with no noun word ("the left one") starts from all proposals.
  4. attributes narrow the matches.  left/right = the box centre is left/right of the image centre (ego head camera looks forward).
     A colour word needs a `color` / `colour` string on the proposal; the HUD telemetry does not carry one today, so a colour query
     is NO_MATCH until a perception source supplies it.
  5. one left -> CHOSEN; none -> NO_MATCH (with the labels available); several -> AMBIGUOUS (with the candidates).
The caller sends a CHOSEN id through the normal select path; every select gate (armed, feasible, scan not stale) still applies.
"""
from __future__ import annotations

import re

CHOSEN, NO_SCAN, NO_MATCH, AMBIGUOUS = "CHOSEN", "NO_SCAN", "NO_MATCH", "AMBIGUOUS"

# ---- USER 2026-12-09 data (src: the user approved these lists: "approved for those words") -------------------------------------------
# USER 2026-12-09: words that carry no object meaning in a pick command (dropped before matching).
FILLER = frozenset("""the a an pick up grab take get fetch bring me please that this it object thing one to of my on from can you
                      i want would like select choose find hand give""".split())
# USER 2026-12-09: synonym groups; every word maps to the first word of its group.  A group is used only when no label matches exactly.
SYNONYM_GROUPS = (("mug", "cup"), ("bottle", "flask"), ("box", "cube", "carton"), ("crate", "case"), ("basket", "bin"))
# USER 2026-12-09: attribute words.  SIDE is read from the box centre against the image centre; COLOUR needs a `color`/`colour` on the proposal.
SIDES = ("left", "right")
COLOURS = frozenset("red green blue yellow orange purple pink white black grey gray brown".split())
# ----------------------------------------------------------------------------------------------------------------------------------------
SYNONYMS = {w: g[0] for g in SYNONYM_GROUPS for w in g}


def singular(w):
    """conservative plural strip: ies -> y, (x|z|ch|sh|ss)es -> drop es, trailing s (not ss, not us/is) -> drop."""
    if len(w) > 3 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and re.search(r"(x|z|ch|sh|ss)es$", w):
        return w[:-2]
    if len(w) > 2 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def words(text):
    return [singular(t) for t in re.findall(r"[a-z0-9]+", str(text).lower())]


def _forms(w):
    """every stem a word may have: itself, minus s, minus es, ies -> y (so buses~bus, potatoes~potato, houses~house)."""
    f = {w}
    if len(w) > 2 and w.endswith("s"):
        f.add(w[:-1])
    if len(w) > 3 and w.endswith("es"):
        f.add(w[:-2])
    if len(w) > 3 and w.endswith("ies"):
        f.add(w[:-3] + "y")
    return f


def _label_forms(p, canon=False):
    out = set()
    for w in re.findall(r"[a-z0-9]+", str(p.get("label") or "").lower()):
        out |= _forms(w)
    return {SYNONYMS.get(w, w) for w in out} if canon else out


def _has(word, label_forms, canon=False):
    f = _forms(word)
    if canon:
        f = {SYNONYMS.get(w, w) for w in f}
    return bool(f & label_forms)


def _canon(ws):
    return {SYNONYMS.get(w, w) for w in ws}


def _row(p):
    return dict(id=p.get("id"), label=str(p.get("label") or ""))


def _side(p, frame_w):
    b = p.get("box2d")
    try:
        cx, half = 0.5 * (float(b[0]) + float(b[2])), 0.5 * float(frame_w)
    except (TypeError, ValueError, IndexError):
        return None
    if not b or len(b) < 4 or not half > 0:
        return None
    return "left" if cx < half else ("right" if cx > half else None)   # a box centred exactly on the image is neither


def match(text, proposals, frame_w=640):
    props = [p for p in (proposals or []) if isinstance(p, dict) and p.get("id") is not None]
    out = dict(status=NO_MATCH, chosen_id=None, candidates=[], labels=[str(p.get("label") or "") for p in props], rule=None, why="")
    if not props:
        out.update(status=NO_SCAN, why="no scan yet: press Scan first")
        return out
    all_forms = set().union(*(_label_forms(p) for p in props))
    # a filler or colour word that is a word of some label is part of the object name ("tin can", "red mug")
    raw = re.findall(r"[a-z0-9]+", str(text).lower())[:40]   # raw words: _forms makes the plural stems on both sides
    ws = [w for w in raw if singular(w) not in FILLER or _has(w, all_forms)]
    sides = [w for w in ws if singular(w) in SIDES and not _has(w, all_forms)]
    cols = [w for w in ws if singular(w) in COLOURS and not _has(w, all_forms)]
    nouns = [w for w in ws if w not in sides and w not in cols]
    if not ws:
        out["why"] = "empty query: name an object, e.g. " + (out["labels"][0] if out["labels"][0] else "mug")
        return out
    if len(set(sides)) > 1:
        out["why"] = "both left and right in the query"
        return out
    if len(set(cols)) > 1:
        out["why"] = "more than one colour in the query"
        return out
    if not nouns:
        cand, rule = list(props), "attribute"
    else:
        cand = [p for p in props if all(_has(n, _label_forms(p)) for n in nouns)]
        rule = "exact"
        if not cand:
            cand = [p for p in props if all(_has(n, _label_forms(p, canon=True), canon=True) for n in nouns)]
            rule = "synonym"
    if not cand:
        out["why"] = f"no object matches '{' '.join(nouns)}'; scan has: {', '.join(sorted(set(out['labels'])))}"
        return out
    if sides:
        cand = [p for p in cand if _side(p, frame_w) == singular(sides[0])]
    if cols:
        cand = [p for p in cand if singular(cols[0]) in (str(p.get("color") or p.get("colour") or "").lower(),)]
    if not cand:
        what = " ".join(sides + cols)
        extra = " (proposals carry no colour)" if cols and not any(p.get("color") or p.get("colour") for p in props) else ""
        out["why"] = f"nothing matches '{what}' among '{' '.join(nouns) or 'all objects'}'{extra}; scan has: {', '.join(sorted(set(out['labels'])))}"
        return out
    out["rule"] = rule
    if len(cand) == 1:
        out.update(status=CHOSEN, chosen_id=cand[0]["id"], candidates=[_row(cand[0])], why=f"{rule} match: {cand[0].get('label')} (id {cand[0]['id']})")
    else:
        out.update(status=AMBIGUOUS, candidates=[_row(p) for p in cand], why=f"{len(cand)} objects match; click one")
    return out
