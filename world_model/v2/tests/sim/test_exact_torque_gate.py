"""K10 gate (owner-written, 11-16): exact inverse-dynamics torque row (backends/exact_torque.py, OPT-IN, not in admission).  SIMULATION ONLY.

  vertex = exact    (no rotation) the box row equals the max over its vertices evaluated one point at a time
  soundness         random contents (m in [m_lo, m_hi], COM a random point of hull(P)) never exceed the box row
"""
from __future__ import annotations


import numpy as np


def test_second_moment_box_contains_sampled_points():
    from world_model.v2.backends import exact_torque as X
    rng = np.random.default_rng(32)
    for _ in range(20):
        P = rng.uniform(-0.2, 0.2, (int(rng.integers(4, 12)), 3))
        lo, hi = X.second_moment_bounds(P)
        for _ in range(500):
            x = rng.dirichlet(np.ones(len(P))) @ P
            s = np.array([x[i] * x[j] for i, j in X._SIJ])
            assert np.all(s >= lo - 1e-12) and np.all(s <= hi + 1e-12), (P, x, s, lo, hi)
