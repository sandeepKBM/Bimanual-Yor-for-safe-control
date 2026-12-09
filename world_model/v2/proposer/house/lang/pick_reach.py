"""lang/pick_reach.py -- the typed phrase of a "can I pick <object> from here?" / "reach <object>" query -> one proposal id.  PURE.  SIMULATION ONLY.

    r = match(text, proposals, frame_w=640)     # same result dict as pick_query.match

The query words (can I, from here, reach, is it possible ...) are dropped, then the SAME matcher as pick-by-name (pick_query.match) decides, with the
user-approved FILLER / SYNONYM / SIDE / COLOUR lists untouched.  The query words live in ONE separate table below; it is NOT user-approved.
"""
from __future__ import annotations

import re

from world_model.v2.proposer.house.lang import pick_query as PQ

# ---- ASSUMED 2026-12-09 (agent-chosen, NOT user-approved; raised in the T4b report): words that only carry the reach question, dropped before matching.
# ASSUMED: "can/could/you/i/it/pick/from" are already in pick_query.FILLER (USER 2026-12-09); these are the rest.
REACH_WORDS = frozenset("""reach reachable reaching here there possible able is are do does could far within near""".split())
# ---------------------------------------------------------------------------------------------------------------------------------------------------


def strip_query_words(text):
    """drop REACH_WORDS (matched on the singularised token, before the matcher's own filler drop); returns the remaining text."""
    toks = re.findall(r"[a-z0-9]+", str(text).lower())
    return " ".join(t for t in toks if PQ.singular(t) not in REACH_WORDS and t not in REACH_WORDS)


def match(text, proposals, frame_w=640):
    return PQ.match(strip_query_words(text), proposals, frame_w=frame_w)
