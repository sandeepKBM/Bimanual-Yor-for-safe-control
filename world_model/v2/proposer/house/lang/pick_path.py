"""lang/pick_path.py -- the typed phrase of a "is the path to <surface> clear?" query -> one stand-off of the placement table.  PURE.  SIMULATION ONLY.

    r = match(text, scene)           # scene = "h5" | "office" (the keys of core/worlds/pick_placement.PLACEMENT)
    r["status"]  MATCHED | NO_MATCH | AMBIGUOUS | EMPTY
    r["surface"] (MATCHED only) = the surface name of the table, r["candidates"], r["surfaces"] = the names of the scene, r["rule"], r["why"].

The surfaces and their words come from the placement table (a surface name split at "_": worktop_w -> worktop, w).  The matching rules are those of
pick_query (singularise, drop FILLER, a filler word that is a word of a surface name stays part of it); nothing is guessed: no match -> NO_MATCH, a tie ->
AMBIGUOUS.  When several surfaces contain every typed noun word, the surface whose word set EQUALS the typed set wins ("worktop" -> worktop, not worktop_w).
The three word lists below are USER 2026-12-09 ("path words approved").
"""
from __future__ import annotations

import re

from world_model.v2.core.worlds import pick_placement as PD
from world_model.v2.proposer.house.lang import pick_query as PQ

MATCHED, NO_MATCH, AMBIGUOUS, EMPTY = "MATCHED", "NO_MATCH", "AMBIGUOUS", "EMPTY"

# ---- USER 2026-12-09 ("path words approved"): word lists of the path question ------------------------------------------------------------------------------------------
# words that only carry the question, dropped before matching ("is the path to the worktop clear?", "can I drive to the desk stand-off?").  The words of
# pick_query.FILLER (the, to, from, can, i, you, get, me, on ...) are dropped as well.
QUERY_WORDS = frozenset("""path route way clear free open blocked obstructed obstacle drive go navigate move walk is are do does could would will able possible
                           there here any stand off standoff pose spot position base robot""".split())
# synonym groups of surface words (every word maps to the first of its group); used only when a typed word is not a word of a surface name.
SURFACE_SYNONYMS = tuple(tuple(g.split()) for g in ("worktop counter countertop", "chest drawer dresser", "dining table"))
# "worktop_w" is the same counter 0.95 m further west (placement table comment): "west" names its "w".
SURFACE_ALIASES = {"west": "w"}
# -------------------------------------------------------------------------------------------------------------------------------------------------------------
_CANON = {w: g[0] for g in SURFACE_SYNONYMS for w in g}


def surface_words(name):
    """the words of a surface name: split at '_' (worktop_w -> {worktop, w})."""
    return {w for w in re.split(r"[^a-z0-9]+", str(name).lower()) if w}


def _canon(w):
    w = SURFACE_ALIASES.get(w, w)
    return _CANON.get(w, w)


def _query_nouns(text, names):
    """typed text -> canonical noun words (QUERY_WORDS and FILLER dropped, unless a word of a surface name)."""
    all_words = set().union(*(surface_words(n) for n in names)) if names else set()
    all_canon = {_canon(w) for w in all_words}
    raw = re.findall(r"[a-z0-9]+", str(text).lower())[:40]
    out = []
    for w in raw:
        s = PQ.singular(w)
        part_of_name = bool({w, s} & all_words) or _canon(s) in all_canon
        if (s in PQ.FILLER or s in QUERY_WORDS or w in QUERY_WORDS) and not part_of_name:
            continue
        out.append(_canon(s))
    return out


def surfaces_of(scene):
    """the surface names of the scene in table order, or None when the scene has no placement table."""
    row = PD.PLACEMENT.get(scene)
    return None if row is None else [s.name for s in row["surfaces"]]


def match(text, scene):
    names = surfaces_of(scene)
    out = dict(status=NO_MATCH, surface=None, candidates=[], surfaces=names or [], rule=None, why="")
    if names is None:
        out["why"] = f"scene {scene!r} has no stand-off table"
        return out
    nouns = _query_nouns(text, names)
    if not nouns:
        out.update(status=EMPTY, why="name a surface, e.g. " + ", ".join(names))
        return out
    want = set(nouns)
    canon = {n: {_canon(w) for w in surface_words(n)} for n in names}
    cand = [n for n in names if want <= canon[n]]
    if not cand:
        out["why"] = f"no surface matches '{' '.join(nouns)}'; surfaces of {scene}: {', '.join(names)}"
        return out
    rule = "words" if len(cand) == 1 else "equal-word-set"
    if len(cand) > 1:
        eq = [n for n in cand if canon[n] == want]
        if len(eq) == 1:
            cand = eq
        else:
            out.update(status=AMBIGUOUS, candidates=cand, why=f"{len(cand)} surfaces match: {', '.join(cand)}; name one")
            return out
    out.update(status=MATCHED, surface=cand[0], candidates=cand, rule=rule, why=f"match ({rule}): {cand[0]}")
    return out
