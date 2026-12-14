"""Pure helpers of the SafeTeleop validation harness (no server, no sockets): percentiles, resampling, monotonicity / flicker
metrics, and the scenario result record.  SIMULATION ONLY."""
from __future__ import annotations

import math

RESULT_KEYS = ("id", "name", "task", "passed", "checks", "metrics", "notes")
CHECK_KEYS = ("what", "value", "expect", "ok")


# ------------------------------------------------------------------------------------------------------------------ statistics
def percentile(xs, q):
    """linear-interpolation percentile (q in [0, 100]) of a finite-number list; None when empty."""
    v = sorted(float(x) for x in xs if x is not None and math.isfinite(float(x)))
    if not v:
        return None
    if len(v) == 1:
        return v[0]
    k = (len(v) - 1) * q / 100.0
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def stats(xs):
    """{n, mean, std, min, p50, p95, max} of the finite values (all None except n=0 when empty)."""
    v = [float(x) for x in xs if x is not None and math.isfinite(float(x))]
    if not v:
        return dict(n=0, mean=None, std=None, min=None, p50=None, p95=None, max=None)
    m = sum(v) / len(v)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / len(v))
    return dict(n=len(v), mean=m, std=sd, min=min(v), p50=percentile(v, 50), p95=percentile(v, 95), max=max(v))


def slope_per_min(ts_s, ys):
    """least-squares slope of ys against ts (seconds) in units of y per minute; None with < 2 points or no time spread."""
    n = len(ts_s)
    if n < 2 or n != len(ys):
        return None
    mt, my = sum(ts_s) / n, sum(ys) / n
    den = sum((t - mt) ** 2 for t in ts_s)
    if den <= 0:
        return None
    return 60.0 * sum((t - mt) * (y - my) for t, y in zip(ts_s, ys)) / den


# ------------------------------------------------------------------------------------------------------------------ series
def resample(ts, vs, dt):
    """linear resampling of (ts, vs) (ts increasing) on a uniform grid of step dt from ts[0]; returns (grid_t, grid_v)."""
    if len(ts) < 2:
        return list(ts), list(vs)
    out_t, out_v, j = [], [], 0
    t = ts[0]
    while t <= ts[-1] + 1e-9:
        while j < len(ts) - 2 and ts[j + 1] < t:
            j += 1
        t0, t1 = ts[j], ts[j + 1]
        a = 0.0 if t1 <= t0 else min(max((t - t0) / (t1 - t0), 0.0), 1.0)
        out_t.append(t)
        out_v.append(vs[j] + a * (vs[j + 1] - vs[j]))
        t += dt
    return out_t, out_v


def dedupe_time(ts, vs):
    """drop samples whose time does not increase (telemetry repeats between sim ticks)."""
    ot, ov = [], []
    for t, v in zip(ts, vs):
        if not ot or t > ot[-1]:
            ot.append(t)
            ov.append(v)
    return ot, ov


def violations(vs, direction, tol):
    """number of steps that go AGAINST `direction` ('up' or 'down') by more than tol, and the largest such step."""
    n, worst = 0, 0.0
    for a, b in zip(vs, vs[1:]):
        d = (a - b) if direction == "up" else (b - a)
        if d > tol:
            n += 1
            worst = max(worst, d)
    return n, worst


def max_step(vs):
    """largest absolute change between consecutive samples."""
    return max((abs(b - a) for a, b in zip(vs, vs[1:])), default=0.0)


def max_relative_drop(vs, floor=0.03):
    """largest drop between consecutive samples relative to the previous value (a first-order decay has a bounded ratio, a snap to 0
    has ratio 1).  Steps from values below `floor` are ignored."""
    worst = 0.0
    for a, b in zip(vs, vs[1:]):
        if a > floor:
            worst = max(worst, (a - b) / a)
    return worst


def flicker(vs):
    """total variation divided by net change: 1.0 for a monotone series, larger when it zig-zags; total variation when net ~ 0."""
    tv = sum(abs(b - a) for a, b in zip(vs, vs[1:]))
    net = abs(vs[-1] - vs[0]) if vs else 0.0
    return tv / net if net > 1e-6 else tv


def first_time_below(ts, vs, thr):
    """time (relative to ts[0]) at which vs first stays <= thr until the end; None if it never does."""
    idx = None
    for i in range(len(vs) - 1, -1, -1):
        if vs[i] > thr:
            break
        idx = i
    return None if idx is None else ts[idx] - ts[0]


def strictly_increasing(vs, min_gap):
    return all(b - a >= min_gap for a, b in zip(vs, vs[1:]))


# ------------------------------------------------------------------------------------------------------------------ result record
class Result:
    """one scenario outcome: {id, name, task, passed, checks:[{what, value, expect, ok}], metrics, notes}.  `passed` = all checks ok
    (and at least one check) unless forced."""

    def __init__(self, sid, name, task):
        self.id, self.name, self.task = str(sid), name, task
        self.checks, self.metrics, self.notes, self._forced = [], {}, [], None

    def check(self, what, value, expect, ok):
        self.checks.append(dict(what=what, value=_jsonable(value), expect=expect, ok=bool(ok)))
        return bool(ok)

    def metric(self, key, value):
        self.metrics[key] = _jsonable(value)

    def note(self, text):
        self.notes.append(str(text))

    def force(self, passed, why):
        self._forced = bool(passed)
        self.note(why)

    @property
    def passed(self):
        if self._forced is not None:
            return self._forced
        return bool(self.checks) and all(c["ok"] for c in self.checks)

    def to_dict(self):
        return dict(id=self.id, name=self.name, task=self.task, passed=self.passed, checks=self.checks, metrics=self.metrics,
                    notes=" | ".join(self.notes))


def _jsonable(v):
    if isinstance(v, float):
        return round(v, 4) if math.isfinite(v) else None
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if hasattr(v, "item"):
        try:
            return _jsonable(v.item())
        except Exception:      # noqa: BLE001
            return str(v)
    return v


def validate_result(d):
    """schema check of a result dict; returns a list of problems (empty = ok)."""
    bad = [f"missing key {k}" for k in RESULT_KEYS if k not in d]
    if bad:
        return bad
    if not isinstance(d["passed"], bool):
        bad.append("passed is not a bool")
    if not isinstance(d["checks"], list):
        return bad + ["checks is not a list"]
    for i, c in enumerate(d["checks"]):
        bad += [f"check {i}: missing {k}" for k in CHECK_KEYS if k not in c]
    if d["passed"] and not d["checks"]:
        bad.append("passed without any check")
    return bad


def summary_table(results):
    """markdown table: id | name | pass | key numbers."""
    rows = ["| id | name | pass | key numbers |", "|---|---|---|---|"]
    for r in results:
        km = ", ".join(f"{k}={v}" for k, v in list(r.get("metrics", {}).items())[:6] if not isinstance(v, (list, dict)))
        rows.append(f"| {r['id']} | {r['name']} | {'PASS' if r['passed'] else 'FAIL'} | {km} |")
    return "\n".join(rows) + "\n"
