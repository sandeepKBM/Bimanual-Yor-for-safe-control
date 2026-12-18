"""planners/hpp/server.sample_path_checked: the jump check measures motion, not the sign of the crate quaternion (q and -q are one orientation).  The server runs in the HPP env (no pyhpp here), so
the functions under test are read from its source."""
import ast
import math
import pathlib

import numpy as np
import pytest

from world_model.v2.planners import hpp_plan as HP

SRC = pathlib.Path(HP.__file__).parent / "hpp" / "server.py"


@pytest.fixture(scope="module")
def S():
    want = {"prange", "sample_path_checked", "align_quaternions", "Refused", "JUMP_FACTOR", "JUMP_ABS_RAD", "MAX_SPLIT"}
    tree = ast.parse(SRC.read_text())
    name = lambda n: n.targets[0].id if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) else getattr(n, "name", None)
    ns = dict(np=np)
    exec(compile(ast.Module([n for n in tree.body if name(n) in want], []), str(SRC), "exec"), ns)
    return ns


class _Path:
    """q(t) = 14 arm joints moving smoothly + crate pose (xyz, quaternion of a yaw that turns by `turn`), t in [0, 1]."""

    def __init__(self, turn=math.pi, flip_at=None, arm_jump_at=None, arm_jump=1.5, arm_speed=0.5):
        self.turn, self.flip_at, self.arm_jump_at, self.arm_jump, self.arm_speed = turn, flip_at, arm_jump_at, arm_jump, arm_speed

    def paramRange(self):
        return type("R", (), dict(first=0.0, second=1.0))()

    def eval(self, t):
        q = np.zeros(21)
        q[:14] = self.arm_speed * t
        if self.arm_jump_at is not None and t > self.arm_jump_at:
            q[3] += self.arm_jump
        y = self.turn * t
        q[-4:] = [0.0, 0.0, math.sin(y / 2), math.cos(y / 2)]
        if self.flip_at is not None and t > self.flip_at:
            q[-4:] *= -1.0
        return q, True


def test_a_quaternion_sign_change_is_not_a_jump(S):
    Q, info = S["sample_path_checked"](_Path(flip_at=0.66), 0.005, "P2", crate_free=True)
    assert info["n_jumps"] == 0 and info["n_inserted"] == 0
    assert (np.einsum("ij,ij->i", Q[1:, -4:], Q[:-1, -4:]) > 0.99).all()                 # the waypoints are interpolated linearly afterwards: their signs agree
    clean, _ = S["sample_path_checked"](_Path(), 0.005, "P2", crate_free=True)
    assert np.allclose(Q, clean)


def test_a_real_arm_jump_is_still_refused_with_and_without_a_sign_change(S):
    for flip in (None, 0.3):
        with pytest.raises(S["Refused"]):
            S["sample_path_checked"](_Path(flip_at=flip, arm_jump_at=0.5), 0.005, "P2", crate_free=True)


def test_without_a_free_crate_the_last_columns_are_joints_and_stay_untouched(S):
    with pytest.raises(S["Refused"]):
        S["sample_path_checked"](_Path(flip_at=0.66), 0.005, "G1", crate_free=False)


def test_a_small_step_against_a_tiny_median_is_not_a_jump_but_a_large_one_is(S):
    """USER-approved ASSUMED 2026-12-15: a jump must also exceed JUMP_ABS_RAD (0.05 rad).  Arm spacing 1e-4 rad per sample (median), one arm joint steps by 0.002 rad (20x the median) -> passes;
    by 0.3 rad -> refused."""
    assert S["JUMP_ABS_RAD"] == 0.05
    kw = dict(turn=0.0, arm_speed=0.02, arm_jump_at=0.5)                       # 0.02 rad over 200 samples = 1e-4 per sample
    Q, info = S["sample_path_checked"](_Path(arm_jump=0.002, **kw), 0.005, "P2", crate_free=True)
    assert info["n_jumps"] == 0 and info["n_inserted"] == 0 and info["max_spacing"] > S["JUMP_FACTOR"] * info["median_spacing"]
    with pytest.raises(S["Refused"]):
        S["sample_path_checked"](_Path(arm_jump=0.3, **kw), 0.005, "P2", crate_free=True)
