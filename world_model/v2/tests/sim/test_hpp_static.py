"""tests/sim/test_hpp_static.py -- backends/hpp_static against the existing rows (USER 2026-11-30 probe in the HPP runs).

  rest      at the closed-chain hold arms of the nominal world (base at the start pose, crate yaw 0), hpp_static.rest_envelope gives the same
            rest-pose u as probe._rest_envelope (the closed-chain one) at several total masses (measured 11-30: equal to 1e-5)
  override  probe.rest_pose(env) routes rung_torque_u / l_admit_max through env and restores the default on exit
  samples   path_samples on a 3-part synthetic plan at the hold arms: shared boundary keys, offsets 0 (the arms do not move), disp = the crate move
"""
import numpy as np
import pytest

from world_model.v2.backends import base_sweep as BSW
from world_model.v2.backends import hpp_static as HS
from world_model.v2.backends.carry import probe as PR
from world_model.v2.envs.table_behind.worlds import behind_world

BT = "box_stand"
def _hold18(w):
    hq = BSW.hold_q(w)
    return np.r_[0.0, 0.0, 0.0, 0.0, hq["left"], hq["right"]]


def test_rest_pose_override():
    _, w = behind_world("box_stand", 0, nominal=True)
    env = HS.rest_envelope(w, _hold18(w), HS.rz(0.5), PR.interval_spec(BT, *PR.prior_contents(BT)))
    with pytest.raises(ValueError, match="rest_envelope"):          # the HPP planner has no default rest pose (fail closed, USER 2026-12-09)
        PR._rest_envelope(BT, world=w)
    with PR.rest_pose(env, "test"):
        assert PR._rest_envelope(BT, world=w) is env
        assert PR.rung_torque_u(BT, 3.0, w) > 0
    with pytest.raises(ValueError, match="rest_envelope"):          # the override is gone after the block
        PR._rest_envelope(BT, world=w)


def test_path_samples_structure():
    _, w = behind_world("box_stand", 0, nominal=True)
    q = _hold18(w)
    parts = {n: np.tile(q, (k, 1)) for n, k in (("P1", 5), ("P2", 30), ("P3", 4))}
    rest = np.r_[0.38, -0.22, 0.82, 0.0, 0.0, 0.0, 1.0]
    end = np.r_[-1.7, -0.2, 0.45, 0.0, 0.0, 0.0, 1.0]
    ps, be = HS.path_samples(parts, w, rest, end, 0.0)
    segs = list(ps.per_seg)
    assert segs == ["lift", "carry", "place"]
    for a, b in zip(segs, segs[1:]):
        assert ps.per_seg[a][-1] == ps.per_seg[b][0]
    assert ps.per_seg["lift"][0] == "p0"
    off0 = ps.offs["p0"]
    assert all(np.allclose(v, off0, atol=1e-9) for v in ps.offs.values())
    assert np.allclose(ps.disp, end[:3] - rest[:3])
    assert np.allclose(be.R0, np.eye(3))


# ----------------------------------------------------------------------------------------------------------------------- 2026-12-15: the rows judge the PLANNED posture, not the nominal hold
def _stretched(q, dq):
    q = q.copy()
    for k in (5, 12):                                    # both arms' joint 2 (shoulder): the planned posture leaves the nominal hold
        q[k] += dq
    return q


def _admit_at(w, q, mass):
    rest = np.r_[0.38, -0.22, 0.82, 0.0, 0.0, 0.0, 1.0]
    ps, be = HS.path_samples({n: np.tile(q, (3, 1)) for n in ("P1", "P2", "P3")}, w, rest, rest, 0.0)
    return HS.admit(BT, w, mass, mass, ps, be)


def test_a_planned_posture_that_violates_the_torque_row_is_refused_though_the_nominal_hold_passes():
    """same contents, same path shape: the arms at the nominal hold pass the torque / payload rows (u_nom < 1); the same plan with the planned arms stretched does not (u_nom > 1, refused).
    The rows read the arm angles of the plan's own samples (hpp_static.path_samples), never the hold pose."""
    _, w = behind_world("box_stand", 0, nominal=True)
    q = _hold18(w)
    mass = 2.4                                           # inside the prior contents [0.5, 5.0] kg
    at_hold = _admit_at(w, q, mass)
    stretched = _admit_at(w, _stretched(q, -0.8), mass)
    assert at_hold["u_nom"] < 1.0 < stretched["u_nom"], (at_hold["u_nom"], stretched["u_nom"])
    assert stretched["action"].startswith("refuse") and not stretched["action"].startswith("refuse (placement")


def test_the_weld_configuration_is_the_rows_start_configuration():
    q = _hold18(behind_world("box_stand", 0, nominal=True)[1])
    parts = {"G2": {"q": np.tile(q, (4, 1))}, "P1": {"q": np.tile(q, (5, 1))}}
    assert HS.weld_continuity(parts) == 0.0
    q2 = q.copy()
    q2[5] += 0.28                                        # the c_s1 gap
    parts["P1"]["q"] = np.tile(q2, (5, 1))
    with pytest.raises(ValueError, match="weld_continuity"):
        HS.weld_continuity(parts)
    parts["P1"]["q"] = np.tile(np.where(np.arange(18) == 5, np.nan, q), (5, 1))
    with pytest.raises(ValueError, match="weld_continuity"):
        HS.weld_continuity(parts)
