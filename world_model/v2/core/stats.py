"""Summary statistics of a measured sample (p50 / p95 / max over n; a max over n is never a bound)."""
from __future__ import annotations

import math

import numpy as np


def stats(v):
    """-> dict(n, p50, p95, max, min, n_total, n_nonfinite): p50 / p95 / max / min over the finite values (max over n, never a bound);
    n_total counts every input, n_nonfinite the None / NaN / inf inputs dropped."""
    allv = list(v)
    v = [float(x) for x in allv if x is not None and math.isfinite(float(x))]
    cnt = dict(n_total=len(allv), n_nonfinite=len(allv) - len(v))
    if not v:
        return dict(n=0, p50=None, p95=None, max=None, min=None, **cnt)
    return dict(n=len(v), p50=float(np.percentile(v, 50)), p95=float(np.percentile(v, 95)), max=float(max(v)), min=float(min(v)), **cnt)
