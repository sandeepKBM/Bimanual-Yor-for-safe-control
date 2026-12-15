"""The base rows at a plan's own carry configurations (base_envelope.pick_command_held, hpp_static.held_poses)."""
import types

import numpy as np
import pytest

from world_model.v2.backends import base_envelope as BE
from world_model.v2.backends import base_tip_model as BT
from world_model.v2.backends import contents_specs as CS
from world_model.v2.backends import hpp_static as HS
from world_model.v2.backends.carry import nyu_hold as NH
from world_model.v2.core.worlds import objects as OB

TASK = "box_stand"


@pytest.fixture(scope="module")
def world():
    return CS.build_world(TASK)


@pytest.fixture(scope="module")
def hold(world):
    return {s: np.asarray(q, float) for s, q in NH.hold_pose(world).items()}


def _spec(world, lo, hi):
    return types.SimpleNamespace(contents=OB.boxed(lo, hi, outer=world.box_outer).contents)


def test_at_the_hold_pose_the_rows_equal_the_hold_pose_rows(world, hold):
    """same scene, same arms, object on its support: the object placed from the claws is where the scene has it, so every margin agrees (up to the hold pose's IK error)."""
    pose = BT.HeldPose("hold", hold, np.eye(3))
    (_, sc), = BT.held_scenes(world, [pose])
    ep = BT._episode(world)
    ref = lambda e: e.d.site_xpos[e.m.site("obj_ref").id]
    assert np.linalg.norm(ref(sc) - ref(ep)) < 2e-3
    _, new = BE.pick_command_held(TASK, _spec(world, 0.5, 3.0), [pose], (0.1,), world=world)
    _, old = BE.pick_command(TASK, _spec(world, 0.5, 3.0), (0.1,), world=world)
    for k, r in old[0.1].items():
        assert new[0.1][k].ok == r.ok and new[0.1][k].margin == pytest.approx(r.margin, abs=0.02 * max(1.0, abs(r.margin))), k


def test_the_worst_configuration_decides_and_is_named(world, hold):
    far = {s: q.copy() for s, q in hold.items()}
    for s in far:
        far[s][3] *= 0.8                                   # a straighter elbow: the object moves away from the base
    poses = [BT.HeldPose("near", hold, np.eye(3)), BT.HeldPose("far", far, np.eye(3))]
    sp = _spec(world, 0.5, 3.0)
    both = BE.pick_command_held(TASK, sp, poses, (0.1,), world=world)[1][0.1]
    one = [BE.pick_command_held(TASK, sp, [p], (0.1,), world=world)[1][0.1] for p in poses]
    for k, r in both.items():
        m = [o[k].margin for o in one]
        assert r.margin == pytest.approx(min(m)) and r.ok == all(o[k].ok for o in one)
        assert r.assumptions["plan_poses"]["worst"] == poses[int(np.argmin(m))].key and r.assumptions["plan_poses"]["n"] == 2


def test_the_object_turns_with_the_plan_not_with_the_scene(world, hold):
    R = HS.rz(0.3)
    (_, sc), = BT.held_scenes(world, [BT.HeldPose("turned", hold, R)])
    assert np.allclose(sc.d.xmat[sc.m.body("obj").id].reshape(3, 3), R, atol=1e-9)


def _seg(part, base, n=13):
    b = np.linspace(0.0, 1.0, n)[:, None] * np.asarray(base, float)
    fq = np.zeros((n, 26))
    fq[:, 0], fq[:, 1], fq[:, 2], fq[:, 3] = b[:, 0], b[:, 1], np.cos(b[:, 2]), np.sin(b[:, 2])
    fq[:, -2:] = np.column_stack([np.sin((b[:, 2] + 0.1) / 2), np.cos((b[:, 2] + 0.1) / 2)])          # the crate is 0.1 rad from the base heading all the way
    refs = dict(t=np.arange(n) * 0.02, left=np.arange(n)[:, None] * np.ones(7), right=-np.arange(n)[:, None] * np.ones(7))
    return types.SimpleNamespace(meta=dict(part=part, phases=[("wb_track", refs, 1.0)], full_q=fq))


def test_held_poses_take_the_parts_that_drive_the_base_in_the_base_frame():
    ps = HS.held_poses([_seg("P1", [0, 0, 0]), _seg("P2", [-0.5, 0.2, 3.0])], n=6)
    assert [p.key for p in ps] == [f"P2[{i}]" for i in (0, 2, 4, 6, 8, 10, 12)]
    assert all(np.allclose(p.R, HS.rz(0.1), atol=1e-9) for p in ps) and np.allclose(ps[3].q["left"], 6.0) and np.allclose(ps[3].q["right"], -6.0)
    with pytest.raises(ValueError, match="drives the base"):
        HS.held_poses([_seg("P1", [0, 0, 0])])


def test_the_static_rows_use_the_tab_height_of_the_world(world):
    arms = types.SimpleNamespace(terms={("p0", s): dict(p=np.array([0.4, y, 0.81])) for s, y in (("left", 0.15), ("right", -0.15))})
    o = HS._offsets(arms, ["p0"], world)["p0"] + HS.TH.o_ref(world)
    assert world.grasp_z == 0.10 and np.allclose(o, [0.4, 0.0, 0.71])


def test_the_claw_and_torque_rows_cover_the_crate_pose_error(world, hold, monkeypatch):
    """a set world whose crate may sit off its measured pose: every row is the worst over the COM corners, never above the row with no offset (review 2026-12-14)."""
    sp, pose = _spec(world, 0.5, 2.5), [BT.HeldPose("hold", hold, np.eye(3))]
    plain = BE.pick_command_held(TASK, sp, pose, (0.1,), world=world)[1][0.1]
    hw = np.array([0.0, 0.004, 0.0])
    gw = object()                                          # stands for the measured set: one size vertex, the pose half-width hw
    monkeypatch.setattr(CS, "is_set_world", lambda w: w is gw)
    monkeypatch.setattr(CS, "size_vertices", lambda w: [("v0", world)])
    monkeypatch.setattr(CS, "com_offset_hw", lambda w: hw)
    off = BE.pick_command_held(TASK, sp, pose, (0.1,), world=gw)[1][0.1]
    M = world.box_mass + 2.5
    env = BE.BaseEnvelope(TASK, world)
    gy = 0.5 * np.linalg.norm((env.p_claw["left"] - env.p_claw["right"])[:2])
    assert off["claw_dynamic"].margin == pytest.approx(plain["claw_dynamic"].margin - OB.G * M * hw[1] / (2 * gy), abs=0.02)       # the offset along the claw axis loads one claw more
    assert off["base_torque"].margin < plain["base_torque"].margin and off["base_tip"].margin < plain["base_tip"].margin


def test_a_moved_base_is_refused(world, hold):
    import dataclasses
    with pytest.raises(ValueError, match="base_dpose"):
        BT.held_scenes(dataclasses.replace(world, base_dpose=(-0.03, 0.0, 0.0)), [BT.HeldPose("hold", hold, np.eye(3))])
