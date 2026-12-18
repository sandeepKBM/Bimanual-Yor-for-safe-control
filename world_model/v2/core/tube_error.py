"""core/tube_error.py -- the tracking-error source e(v) of the STELA-style tube (USER 2026-12-15).  Physics-free numpy; every layer may import it.

The planner (planners/hpp_plan) reads e(v) only through this interface: e_of(v), v_allow(r), e_min, v_top, levels.  EnvelopeError = the monotone conservative envelope of MEASURED card levels.  A data-driven
drift model (e.g. a learned or Koopman model of the tracker) plugs in by answering the same interface; backends/tube_clearance.error_model(task, part) is the one function that returns it."""
from __future__ import annotations

import numpy as np

from world_model.v2.core.types import PlanRefused


class EnvelopeError:
    """the tracking-error source of the tube: e(v), the ONE interface the planner reads (swap it for a data-driven drift model: same two methods + `levels` for the records).
    This one = the monotone conservative ENVELOPE of the MEASURED card levels [(cmd, e_m)]: e is non-decreasing in v (a level whose error is below a slower level's takes that level's error), between two measured
    levels the HIGHER level's error holds, below the lowest level the lowest level's error holds (e(0) = 0 only at the rest ends of a part: see EXEMPT in time_part), above the top level not allowed.
      e_of(v)       -> e [m] (array in, array out; inf above the top level)
      v_allow(r)    -> the largest v with e_of(v) <= r (array); the top level when r is above the top error; r below the lowest level's error is NOT answered (nan): the caller refuses (tube_too_thin)
      e_min         the lowest level's error;  v_top the top level's speed;  levels the (cmd, e_m) table of the records."""

    def __init__(self, levels):
        lv = sorted((float(c), float(e)) for c, e in levels)
        if not lv:
            raise PlanRefused("hpp_plan: no base-card levels for the tube", reason="missing_card")
        self.v = np.array([c for c, _ in lv])
        self.e = np.maximum.accumulate(np.array([e for _, e in lv]))
        self.levels = [(float(c), float(e)) for c, e in lv]

    @property
    def e_min(self):
        return float(self.e[0])

    @property
    def v_top(self):
        return float(self.v[-1])

    def e_of(self, v):
        v = np.asarray(v, float)
        i = np.searchsorted(self.v, v, side="left")                # first level >= v: its (higher) error holds; below the lowest: the lowest
        return np.where(i >= len(self.v), np.inf, self.e[np.minimum(i, len(self.v) - 1)])

    def v_allow(self, r):
        r = np.asarray(r, float)
        ok = r[..., None] >= self.e                                # level i is allowed when e_i <= r
        k = ok.sum(axis=-1)
        return np.where(k > 0, self.v[np.maximum(k - 1, 0)], np.nan)


def as_error_model(levels):
    """an error model from a [(cmd, e_m)] table or an object that already has the EnvelopeError interface (e_of, v_allow, e_min, v_top, levels)."""
    return levels if hasattr(levels, "v_allow") and hasattr(levels, "e_of") else EnvelopeError(levels)
