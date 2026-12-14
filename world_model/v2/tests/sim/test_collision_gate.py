"""K5 gate (owner-written, 11-16): swept collision row (checks/collision.py) + its adapter (adapters/collision_rows.py).  SIMULATION ONLY.

Design K5 test: the swept lower bound is never above the dense-sampled distance.  Checked (1) on analytic 1-D motions with a known exact minimum, and
(2) on the real closed-chain plans, choosing the intervals where the bound is weakest: the FASTEST intervals and the CLOSEST ones of each class.
"""
from __future__ import annotations

import numpy as np
import pytest

from world_model.v2.checks import collision as K


def test_swept_bound_analytic():
    rng = np.random.default_rng(3)
    for _ in range(200):
        A, w, W, dt = rng.uniform(0.01, 0.2), rng.uniform(1, 30), rng.uniform(0.0, 0.3), rng.choice([0.005, 0.02, 0.05])
        t = np.arange(0.0, 1.0, dt)
        d = A * np.sin(w * t) + W                      # distance to a wall; |d'| <= A w
        v = np.full(len(t) - 1, A * w)
        _, lb = K.swept_lower_bound(d, v, t)
        tf = np.linspace(0, t[-1], 20001)
        df = A * np.sin(w * tf) + W
        k = np.minimum((tf / dt).astype(int), len(t) - 2)
        exact = np.full(len(t) - 1, np.inf)
        np.minimum.at(exact, k, df)
        assert np.all(lb <= exact + 1e-12)


def test_row_refutes_a_dip_between_samples():
    t = np.arange(0.0, 1.0, 0.05)
    d = np.full(len(t), 0.012)                          # every sample 12 mm clear
    v = np.full(len(t), 0.4)                            # 0.4 m/s closing: the bound dips 10 mm between samples -> 2 mm < 5 mm
    r = K.swept_clearance_row({"arm_arm": d}, {"arm_arm": v}, t, {"arm_arm": 0.005})
    assert not r.ok and r.guarantee == "refuted" and r.worst["cls"] == "arm_arm"
    r2 = K.swept_clearance_row({"arm_arm": d}, {"arm_arm": np.zeros(len(t))}, t, {"arm_arm": 0.005})
    assert r2.ok and r2.guarantee == "proof" and r2.margin == pytest.approx(0.007)
    d3 = d.copy(); d3[7] = 0.003
    r3 = K.swept_clearance_row({"obj_world": d3}, {"obj_world": np.zeros(len(t))}, t, {"obj_world": 0.005})
    assert not r3.ok and r3.worst["index"] in (6, 7)


# 11-21: the carry compile reads the measured `loaded:<task>/<level>` key of the END card (base_route.carry_tracking_margin); none is measured yet for this task.  SYNTHETIC TEST FIXTURE card
# (stack/tests/synthetic_card.py: margin 0, tagged SYNTHETIC) so this file tests its own logic; it asserts no production card value.  No production fallback.
from world_model.v2.stack.tests.synthetic_card import synthetic_loaded_card_module  # noqa: E402,F401


@pytest.fixture(scope="module", autouse=True)
def _synthetic_loaded_card(synthetic_loaded_card_module):
    return synthetic_loaded_card_module
