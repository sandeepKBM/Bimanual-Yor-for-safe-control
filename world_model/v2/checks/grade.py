"""checks/grade.py -- grade the proposer's `failure_modes` list against the checker rows of one admission (schema v3, USER 11-22; build decisions owner 11-23).  PURE: no physics, no sim imports.

Input rows are NORMALIZED rows (one adapter builds them: runs/carry/probe_select.normalized_rows):
    {name, kind, ok, margin, unit, step}
  kind    kinds.kind_of(name) (None = the name maps to no kind: counted in `no_kind`, never dropped silently)
  ok      True / False / None (None = not evaluated: ignored)
  margin  >= 0 passes, < 0 fails, None when the row has no number.  `unit` is KINDS[kind]["unit"], the one source.
  step    plan step index when the row knows it, else None (owner 11-23: no segment -> step map is built)
Matching is by KIND only (owner 11-23).  A kind PASSES when it has rows and every row with ok not None is ok; it FAILS when any row has ok False.

grade(failure_modes, rows) -> dict(named_failed, missed, false_alarm, no_row, no_kind, unevaluated):
  named_failed  one entry per failure-mode entry whose kind failed: {id, kind, handle, row, step, margin, unit}; row / step / margin = those of the WORST failing row of the kind
                (lowest margin; a row with margin None ranks after rows with a number).  The only list that goes back to the proposer (prompt.named_failed_lines).
  missed        a kind that failed and no entry named: {kind, row, step, margin, unit}.  LOGGED ONLY (USER 11-22).
  false_alarm   an entry whose kind has rows and every one passed: {id, kind}.  Logged.
  no_row        entries with kind "no_row" (no checker row covers it): {id, name}.  Flagged to the owner as possible model gaps.
  no_kind       rows whose name has no kind: {name, ok}.
  unevaluated   entries whose kind had no row in this admission (nothing to compare): {id, kind}.
"""
from __future__ import annotations

from world_model.v2.checks import kinds as KD


def _worst(rows):
    """the failing row with the lowest margin (None margins last; first-seen breaks ties)."""
    return min(rows, key=lambda r: (r.get("margin") is None, r.get("margin") if r.get("margin") is not None else 0.0))


def grade(failure_modes, rows):
    by_kind, no_kind = {}, []
    for r in rows or []:
        k = r.get("kind")
        if k is None:
            no_kind.append(dict(name=r.get("name"), ok=r.get("ok")))
        elif r.get("ok") is not None:
            by_kind.setdefault(k, []).append(r)
    failed = {k: [r for r in rs if r["ok"] is False] for k, rs in by_kind.items()}
    failed = {k: v for k, v in failed.items() if v}
    out = dict(named_failed=[], missed=[], false_alarm=[], no_row=[], no_kind=no_kind, unevaluated=[])
    named = set()
    for e in failure_modes or []:
        k = e.get("kind")
        if k == KD.NO_ROW:
            out["no_row"].append(dict(id=e.get("id"), name=e.get("name")))
            continue
        named.add(k)
        if k in failed:
            w = _worst(failed[k])
            out["named_failed"].append(dict(id=e.get("id"), kind=k, handle=e.get("handle"), row=w.get("name"), step=w.get("step"), margin=w.get("margin"), unit=w.get("unit")))
        elif k in by_kind:
            out["false_alarm"].append(dict(id=e.get("id"), kind=k))
        else:
            out["unevaluated"].append(dict(id=e.get("id"), kind=k))
    for k, rs in failed.items():
        if k not in named:
            w = _worst(rs)
            out["missed"].append(dict(kind=k, row=w.get("name"), step=w.get("step"), margin=w.get("margin"), unit=w.get("unit")))
    return out


def named_failed_lines(named_failed):
    """one evidence line per named_failed entry (the re-ask evidence; `missed` is never shown): 'you named claw_dynamic at step 4; its handle (choice: L2) still fails by 3.1 N'.
    Step and margin are left out when unknown; the unit is the entry's (KINDS)."""
    lines = []
    for n in named_failed or []:
        h = n.get("handle") or {}
        hk = next(iter(h), None)
        hs = f" its handle ({hk}: {h[hk]})" if hk else " its handle"
        at = f" at step {n['step']}" if n.get("step") is not None else ""
        by = f" by {abs(n['margin']):.3g} {n.get('unit') or ''}".rstrip() if n.get("margin") is not None else ""
        lines.append(f"you named {n.get('kind')}{at};{hs} still fails{by}")
    return lines
