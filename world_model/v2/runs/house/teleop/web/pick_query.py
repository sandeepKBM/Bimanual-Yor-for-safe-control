"""teleop/web/pick_query.py -- the `pick_query` websocket message (PROTOCOL_BETA.md section 2).  SIMULATION ONLY.

    reply = handle(worker, msg)       # -> the `pick_query_result` dict to send back (never raises)

Matches the typed phrase against the proposals in the latest telemetry (what the HUD shows) with proposer/house/lang/pick_query.match.
A single match calls worker.pick.enqueue_select(id): the SAME queue and the SAME gates as a click (armed, episode active, feasible,
scan not stale, status idle|failed).  A refusal by those gates appears in telemetry `pick.last_reject`, as for a click.
"""
from __future__ import annotations

from world_model.v2.proposer.house.lang import pick_query as PQ

MAX_TEXT = 200


def handle(worker, msg):
    text = msg.get("text") if isinstance(msg, dict) else None
    text = text.strip()[:MAX_TEXT] if isinstance(text, str) else ""
    pick = getattr(worker, "pick", None)
    if pick is None:
        return dict(type="pick_query_result", text=text, status=PQ.NO_SCAN, chosen_id=None, candidates=[], labels=[], rule=None, why="not a pick task")
    tel = (getattr(worker, "telemetry", None) or {}).get("pick") or {}
    fr = tel.get("frame")
    fw = fr[0] if isinstance(fr, (list, tuple)) and fr else None   # a missing or malformed frame: side words cannot match
    r = PQ.match(text, tel.get("proposals") or [], frame_w=fw)
    if r["status"] == PQ.CHOSEN:
        pick.enqueue_select(r["chosen_id"])
    return dict(type="pick_query_result", text=text, **r)
