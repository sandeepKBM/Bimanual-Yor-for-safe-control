"""tests/fast/test_hpp_base_guesses.py -- the base guesses of the backward solve (backends/hpp_problem.base_guesses, USER 2026-11-29
"yes build it, both ends"), pure numpy (no HPP env).

  nominal   guess 0 is the nominal pose exactly
  disc      every guess lies within BASE_GUESS radius_m of the crate
  facing    each guess sees the crate at the nominal bearing +- dyaw_deg
  seeded    the same seed gives the same list
"""
import numpy as np
import pytest

from world_model.v2.backends import hpp_problem as HPR

NOMINAL = (0.3, -0.2, 0.4)     # test values
CRATE = (1.1, 0.2)


def _bearing(pose, crate):
    return np.arctan2(crate[1] - pose[1], crate[0] - pose[0]) - pose[2]


def _wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def test_guesses():
    g = HPR.base_guesses(NOMINAL, CRATE, np.random.default_rng(0))
    assert len(g) == HPR.BASE_GUESS["n"]
    assert g[0] == pytest.approx(list(NOMINAL))
    b0 = _bearing(NOMINAL, CRATE)
    for p in g[1:]:
        assert np.hypot(p[0] - CRATE[0], p[1] - CRATE[1]) <= HPR.BASE_GUESS["radius_m"] + 1e-12
        assert abs(_wrap(_bearing(p, CRATE) - b0)) <= np.deg2rad(HPR.BASE_GUESS["dyaw_deg"]) + 1e-9
    assert HPR.base_guesses(NOMINAL, CRATE, np.random.default_rng(0)) == g
    assert HPR.base_guesses(NOMINAL, CRATE, np.random.default_rng(1)) != g


def test_bad_mode():
    with pytest.raises(ValueError):
        HPR.build_problem("unused", None, None, 0.25, base_solve="sideways", task="box_bookcase")
