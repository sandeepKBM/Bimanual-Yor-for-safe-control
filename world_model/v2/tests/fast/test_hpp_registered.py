"""tests/fast/test_hpp_registered.py -- HPP is a registered planner (no HPP env, no server): the one planner list, resolve_planner, and the segments of
hpp_plan.segments carry every key executor.run_segments reads, with strictly increasing t0."""
import pathlib

import numpy as np
import pytest

from world_model.v2.backends.carry import carry as CR
from world_model.v2.core import registry as RG
from world_model.v2.core import results as RS
from world_model.v2.planners import hpp_plan as HP

BASE_LIMITS = (0.5, 0.5, 1.0, 1.0)          # test value: (v_max, a_max, w_max, alpha_max) of a base command box
SEG_KEYS = ("phases", "backup_phases", "accel")
REAL = pathlib.Path(RS.HPP_SOLUTION_STAND)


def _part(n=5, dbase=0.1, darm=0.1, carry=False):
    q = np.zeros((n, 18))
    f = np.linspace(0.0, 1.0, n)
    q[:, 0] = dbase * f
    q[:, 2] = 0.2 * dbase * f
    q[:, 4:18] = darm * f[:, None] * np.linspace(0.5, 1.0, 14)[None, :]
    part = dict(q=q)
    if carry:
        h = np.zeros((n, 20))
        h[:, -7:-4] = np.c_[0.05 * f, 0.0 * f, 0.02 * f]
        part["hpp_q"] = h
    return part


def _synthetic():
    still = _part(n=2, dbase=0.0, darm=0.0)
    return dict(G0=still, G1=_part(darm=0.2, dbase=0.0), G2=_part(darm=0.1, dbase=0.0),
                P1=_part(carry=True, dbase=0.0), P2=_part(carry=True, dbase=0.3), P3=_part(carry=True, dbase=0.0))


def _check(segs):
    assert segs[-1].mode == "release"
    t0 = [s.t0 for s in segs]
    assert all(b >= a for a, b in zip(t0, t0[1:]))
    timed = [s for s in segs if s.t1 > s.t0]
    assert len({s.t0 for s in timed}) == len(timed) and all(b > a for a, b in zip([s.t0 for s in timed], [s.t0 for s in timed][1:]))
    for a, b in zip(segs, segs[1:]):
        assert b.t0 == pytest.approx(a.t1)
    for s in segs:
        for k in SEG_KEYS:
            assert k in s.meta, (s.mode, s.meta.get("part"), k)
        assert s.meta["phases"] is not None
        if s.mode == "grasp":
            assert "q_hold" in s.meta and set(s.meta["q_hold"]) == {"left", "right"}
            assert all(np.asarray(v).shape == (7,) for v in s.meta["q_hold"].values())
    assert segs[-1].meta["backup_phases"] is None
    assert any(s.meta["phases"][0][0] == "wb_track" for s in segs)


def test_registered():
    assert "hpp" in RG.PLANNERS and "hpp" in RG.PLANNER_MODULES
    assert "hpp" in CR.PLANNERS
    assert CR.PLANNERS == tuple(RG.RUN_PLANNERS) == ("hpp",)          # USER 2026-12-09 "HPP only": the run list
    assert CR.resolve_planner("hpp") == "hpp"
    with pytest.raises(ValueError):
        CR.resolve_planner("nope")


def test_class_resolves():
    cls = RG.get("planners", "hpp")
    assert cls.name == "hpp" and callable(cls().plan)


def test_segments_synthetic():
    segs, summ = HP.segments(_synthetic(), BASE_LIMITS, a_plan=1.0, cmd=0.25)
    _check(segs)
    assert [s.mode for s in segs] == ["approach", "pregrasp", "grasp", "grasp", "lift", "carry", "place", "release"]
    assert set(summ) == {"G0", "G1", "G2", "P1", "P2", "P3"}
    assert [s for s in segs if s.meta["part"] == "P2"][0].meta["backup_phases"][0][0] == "base_stop"


@pytest.mark.skipif(not (REAL / "solution.json").exists(), reason=f"no cached real HPP solution at {REAL}")
def test_segments_real_solution_readonly():
    import json
    from world_model.v2.planners import hpp_planner as HPL
    P = json.loads((REAL / "problem.json").read_text())
    sol = json.loads((REAL / "solution.json").read_text())["parts"]
    parts = {n: {**{k: v for k, v in p.items() if k != "waypoints"}, "q": HPL._to_mujoco_order(np.asarray(p["waypoints"], float), P["mapping"]),
                 "hpp_q": np.asarray(p["waypoints"], float)} for n, p in sol.items()}
    segs, _ = HP.segments(parts, BASE_LIMITS, a_plan=1.0, cmd=0.25)
    _check(segs)


def test_carry_paths_run_hpp_only():
    """USER 2026-12-09 "HPP only": the carry episode and the static admission run hpp; closed_chain / scripted raise a clear error naming the commit that last ran them."""
    import pytest
    from world_model.v2.backends.carry import carry as CR
    assert CR.carry_planner("hpp") == "hpp" and CR.carry_planner(None) == "hpp"
    for old in ("closed_chain", "scripted"):
        with pytest.raises(ValueError, match="3815f52"):
            CR.carry_planner(old)


def test_probe_refuses_hpp_instead_of_scripted():
    """the probe's rest envelope raises for the hpp planner and names hpp_static.rest_envelope (fallback audit 12-03, B1)."""
    import pytest
    from world_model.v2.backends.carry import probe as P
    with pytest.raises(ValueError, match="hpp_static.rest_envelope"):
        P._rest_envelope("box", "hpp")
