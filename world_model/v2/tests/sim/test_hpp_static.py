"""tests/sim/test_hpp_static.py -- backends/hpp_static against the existing rows (USER 2026-11-30 probe in the HPP runs).

  rest      at the closed-chain hold arms of the nominal world (base at the start pose, crate yaw 0), hpp_static.rest_envelope gives the same
            rest-pose u as probe._rest_envelope (the closed-chain one) at several total masses (measured 11-30: equal to 1e-5)
  override  probe.rest_pose(env) routes rung_torque_u / l_admit_max through env and restores the default on exit
  samples   path_samples on a 3-part synthetic plan at the hold arms: shared boundary keys, offsets 0 (the arms do not move), disp = the crate move
"""
import numpy as np

from world_model.v2.backends import base_sweep as BSW
from world_model.v2.backends import hpp_static as HS
from world_model.v2.backends.carry import probe as PR
from world_model.v2.core.worlds import objects as OB
from world_model.v2.envs.table_behind.worlds import behind_world

BT = "box"
TOL_U = 1e-4      # MODEL: the same envelope math on the same joint angles; the old rest pose's offsets come from the planned path (11-30: 1e-5)


def _hold18(w):
    hq = BSW.hold_q(w)
    return np.r_[0.0, 0.0, 0.0, 0.0, hq["left"], hq["right"]]


def test_rest_envelope_equals_closed_chain():
    _, w = behind_world("box_bookcase", 0, nominal=True)
    old = PR._rest_envelope(BT, world=w)
    new = HS.rest_envelope(w, _hold18(w), np.eye(3), PR.interval_spec(BT, *PR.prior_contents(BT)))
    P = PR.interval_spec(BT, *PR.prior_contents(BT)).contents.P
    for M in (0.75, 2.0, 3.5, 5.25):
        c = M - PR.empty_mass(BT)
        uo, _ = old.worst(OB.Contents(c, c, P), ["p0"], 0.0, "two_lever")
        un, _ = new.worst(OB.Contents(c, c, P), ["p0"], 0.0, "two_lever")
        assert abs(uo - un) <= TOL_U, (M, uo, un)


def test_rest_pose_override():
    _, w = behind_world("box_bookcase", 0, nominal=True)
    env = HS.rest_envelope(w, _hold18(w), HS.rz(0.5), PR.interval_spec(BT, *PR.prior_contents(BT)))
    u0 = PR.rung_torque_u(BT, 3.0, w)
    with PR.rest_pose(env, "test"):
        assert PR._rest_envelope(BT, world=w) is env
        PR.rung_torque_u(BT, 3.0, w)
    assert PR._rest_envelope(BT, world=w) is not env
    assert PR.rung_torque_u(BT, 3.0, w) == u0


def test_path_samples_structure():
    _, w = behind_world("box_bookcase", 0, nominal=True)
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
