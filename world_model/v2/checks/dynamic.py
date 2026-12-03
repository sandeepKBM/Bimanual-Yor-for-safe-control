"""checks/dynamic.py -- sampled rows: a backup family stays out of U and ends in R over worlds drawn from the belief cell.  SIMULATION ONLY.
Guarantee: sampled (n worlds stated) with a one-sided Clopper-Pearson upper bound on the failure rate (i.i.d. worlds, conf).  margin = None (a sampled
family has no signed distance); ok says whether a family member passed every world."""
from __future__ import annotations

from world_model.v2.checks.row import Row


def cp_upper(k, n, conf=0.95):
    """one-sided Clopper-Pearson upper bound on a failure rate after k failures in n i.i.d. trials."""
    from scipy.stats import beta
    return 1.0 if k >= n else float(beta.ppf(conf, k + 1, n - k))


def _key(fam, d):
    """family dicts are keyed by float in memory and by str after a JSON round trip."""
    return d if d in fam else str(float(d))


def counts_row(name: str, n: int, n_bad: int, conf: float = 0.95, **worst) -> Row:
    eps = cp_upper(n_bad, n, conf) if n else 1.0
    return Row(name, bool(n and n_bad == 0), margin=None, unit="", guarantee="sampled" if (n and n_bad == 0) else "refuted", worst=worst or None,
               n=n, eps_upper=round(eps, 4), assumptions=dict(conf=conf, bound="Clopper-Pearson, i.i.d. worlds from the cell"),
               why="" if (n and n_bad == 0) else (f"{n_bad} of {n} worlds failed" if n else "no world qualified: nothing was sampled"))


def family_row(records, seg, family, conf=0.95, n_min=None, n_requested=None, n_skipped=0) -> Row:
    """records: per-world dicts with 'segments' (each with 'seg', 'nominal' {viol}, 'family' {d: {n, n_bad, first_bad}}); the longest-first `family` of
    backup parameters.  ok = some member passes every qualifying world and the nominal run had no U entry.
    A dropped sample is counted, never silent: records with 'error' (a crashed trial), 'refused' worlds, worlds without the segment and `n_skipped` (worlds that were never
    built) are carried as n_total / n_used / n_error / n_refused / n_noseg / n_skipped in worst.  Any error or skipped world, or n_used < n_min, is an unknown
    outcome: the row is not ok.  n_requested = worlds asked for (default len(records) + n_skipped); n_min default = n_requested."""
    records = list(records)
    n_requested = len(records) + int(n_skipped) if n_requested is None else int(n_requested)
    n_min = n_requested if n_min is None else int(n_min)
    n_error = sum(1 for r in records if "error" in r)
    ok_recs = [r for r in records if "error" not in r]
    n_refused = sum(1 for r in ok_recs if r.get("refused"))
    worlds = [(r, next((s for s in r.get("segments", ()) if s["seg"] == seg), None)) for r in ok_recs if not r.get("refused")]
    n_noseg = sum(1 for _, s in worlds if s is None)
    worlds = [(r, s) for r, s in worlds if s is not None]
    n = len(worlds)
    counts = dict(n_total=n_requested, n_used=n, n_error=n_error, n_refused=n_refused, n_noseg=n_noseg, n_skipped=int(n_skipped), n_min=n_min)
    row = _family_core(worlds, seg, family, conf)
    row.worst = dict(row.worst or {}, **counts)
    row.assumptions = dict(row.assumptions, **counts)
    problems = []
    if n_error:
        problems.append(f"{n_error} of {n_requested} world trials errored (unknown outcome)")
    if n_skipped:
        problems.append(f"{int(n_skipped)} of {n_requested} worlds were never built")
    if n < n_min:
        problems.append(f"only {n} worlds used (n_min {n_min}; refused {n_refused}, no segment {n_noseg})")
    if problems and row.ok:
        row.ok, row.guarantee = False, "missing"
        row.margin = None
        row.why = "; ".join(problems)
    elif problems:
        row.why = (row.why + "; " if row.why else "") + "; ".join(problems)
    return row


def _family_core(worlds, seg, family, conf):
    n = len(worlds)
    if not n:
        return counts_row(f"dynamic[{seg}]", 0, 0, conf)
    nominal_bad = [(r, s) for r, s in worlds if s["nominal"]["viol"]]
    for d in family:
        if not nominal_bad and not any(s["family"][_key(s["family"], d)]["n_bad"] for _, s in worlds):
            return counts_row(f"dynamic[{seg}]", n, 0, conf, backup_retreat=float(d))
    best = min(family, key=lambda d: sum(bool(s["family"][_key(s["family"], d)]["n_bad"]) for _, s in worlds))
    tags = {r.get("tag") for r, s in nominal_bad} | {r.get("tag") for r, s in worlds if s["family"][_key(s["family"], best)]["first_bad"]}
    return counts_row(f"dynamic[{seg}]", n, max(len(tags), 1), conf, best_retreat=float(best))
