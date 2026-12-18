"""tests/fast/test_hpp_grasp_plan.py -- the plan's grasp choices enter the HPP problem (actor-critic, 2026-12-15).  No HPP env, no server (the compile-level half is tests/sim/test_ac_integration.py).

  handles   hpp_scene.tab_handles(grasp=): side "swap" puts each claw on the OTHER tab centre; roll_deg 0 / 180 forces the jaw sign of both claws (a 180 deg turn about the approach); the default is unchanged;
            the free tilt axis is the object x axis in every combination
  problem   hpp_problem.build_problem(grasp_plan=): tabs / approach / tilt sign follow the claw-to-tab assignment, the base guesses are centred on the plan's pose inside GRASP_BASE_REGION (guess 0 = the pose),
            problem["grasp"]["plan"] records the choice and the region; no grasp_plan (or the default choice) = no "plan" key, the problem as before; the content key (the HPP cache key) differs
PYTHONPATH=. python -m pytest -q world_model/v2/tests/fast/test_hpp_grasp_plan.py"""
import json
import pathlib

import mujoco
import numpy as np
import pytest

from world_model.v2.backends import base_sweep as BSW
from world_model.v2.backends import hpp_export as HE
from world_model.v2.backends import hpp_problem as HPR
from world_model.v2.backends import hpp_scene as HS
from world_model.v2.backends.carry import nyu_hold as NH
from world_model.v2.core import base_box as BX
from world_model.v2.envs.table_behind.worlds import behind_world
from world_model.v2.planners import hpp_planner as HPL
from world_model.v2.robots.nero_arm import travel_pose as AP

TOL = 1e-9


@pytest.fixture(scope="module")
def world():
    return behind_world("box_stand", 0, nominal=True)[1]


@pytest.fixture(scope="module")
def model(world):
    return BSW._episode(world).m


def _rot_about(axis, ang):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + np.sin(ang) * K + (1.0 - np.cos(ang)) * K @ K


def test_choice_normalisation():
    assert HS.grasp_choice(None) == ({"left": "left", "right": "right"}, None)
    assert HS.grasp_choice(dict(side="swap", roll_deg=180.0, pitch_deg=7.0)) == ({"left": "right", "right": "left"}, 180)
    for bad in (dict(side="up"), dict(roll_deg=90)):
        with pytest.raises(ValueError):
            HS.grasp_choice(bad)


def test_default_choice_is_the_old_handles(model):
    old = HS.tab_handles(model, pivot=True)
    for g in (None, dict(side="same", roll_deg=None, pitch_deg=5.0)):
        new = HS.tab_handles(model, pivot=True, grasp=g)
        assert all(np.allclose(new[k], old[k], atol=TOL) for k in old)


def test_swap_puts_each_claw_on_the_other_tab(model):
    old, sw = HS.tab_handles(model, pivot=True), HS.tab_handles(model, pivot=True, grasp=dict(side="swap"))
    for s, o in (("left", "right"), ("right", "left")):
        assert np.allclose(sw[f"tab_{s}"][:3, 3], old[f"tab_{o}"][:3, 3], atol=TOL)              # the tab centre of the OTHER side
        assert not np.allclose(sw[f"tab_{s}"][:3, 3], old[f"tab_{s}"][:3, 3], atol=1e-3)
    for s, o in (("left", "right"), ("right", "left")):                                            # the claw's approach (its gripper_base z) in the crate frame is the other tab's approach
        C = np.zeros(9)
        mujoco.mju_quat2Mat(C, model.site_quat[model.site(f"{s}_arm_ee_grasp").id])
        assert np.allclose(sw[f"tab_{s}"][:3, :3] @ C.reshape(3, 3).T @ np.array([0.0, 0.0, 1.0]), NH.APPROACH[o], atol=1e-6)


def test_roll_is_the_jaw_sign_of_both_claws(model):
    old = HS.tab_handles(model, pivot=True)
    r0, r180 = HS.tab_handles(model, pivot=True, grasp=dict(roll_deg=0)), HS.tab_handles(model, pivot=True, grasp=dict(roll_deg=180))
    T_obj = HS.obj_pose(model)
    assert np.allclose(r0["tab_left"], old["tab_left"], atol=TOL) and np.allclose(r180["tab_right"], old["tab_right"], atol=TOL)      # GRASP_JAW_SIGN: left +1 (roll 0), right -1 (roll 180)
    for s, new in (("right", r0), ("left", r180)):
        app = T_obj[:3, :3] @ NH.APPROACH[s]
        assert np.allclose(new[f"tab_{s}"][:3, 3], old[f"tab_{s}"][:3, 3], atol=TOL)                                                  # same tab centre
        assert np.allclose(new[f"tab_{s}"][:3, :3], _rot_about(app, np.pi) @ old[f"tab_{s}"][:3, :3], atol=1e-9)                       # a turn of 180 deg about the approach


@pytest.mark.parametrize("g", [dict(side="swap"), dict(roll_deg=0), dict(roll_deg=180), dict(side="swap", roll_deg=0), dict(side="swap", roll_deg=180)])
def test_free_tilt_axis_stays_the_object_x_axis(model, g):
    h = HS.tab_handles(model, pivot=True, grasp=g)
    ax = HS.tilt_axes(h)                                                                         # raises when the object x axis is not a handle frame axis
    assert set(ax) == {"tab_left", "tab_right"}
    for n, (k, sg) in ax.items():
        assert np.allclose(h[n][:3, :3][:, k] * sg, [1.0, 0.0, 0.0], atol=1e-6)


# ---------------------------------------------------------------------------------------------------------------------------- the problem
def _problem(tmp_path, world, name, plan=None, **kw):
    seed_arms, _ = BSW.hold_guess(world, "box_stand", plan)
    pj = HPR.build_problem(tmp_path / name, world, BSW, cmd=BX.ROUTE_CMD, seed=0, task="box_stand", grasp=True, start_arms=AP.TUCKED_Q, seed_arms=seed_arms, grasp_plan=plan, **kw)
    return pj, json.loads(pathlib.Path(pj).read_text())


def _handle_pos(pj, name):
    import re
    txt = (pathlib.Path(pj).parent / "crate" / "crate.srdf").read_text()
    return np.array([float(v) for v in re.search(rf'<handle name="{name}"[^>]*><position>([^<]*)</position>', txt).group(1).split()])


@pytest.fixture(scope="module")
def problems(world, tmp_path_factory):
    t = tmp_path_factory.mktemp("gp")
    base = _problem(t, world, "base", None)
    same = _problem(t, world, "same", dict(base_pose=None, side="same", roll_deg=None))
    swap = _problem(t, world, "swap", dict(base_pose=None, side="swap", roll_deg=180))
    p0 = base[1]["start_base_pose"]
    posed = _problem(t, world, "posed", dict(base_pose=[p0[0] + 0.05, p0[1] - 0.04, p0[2] + np.deg2rad(5.0)], side="same", roll_deg=None))
    posed2 = _problem(t, world, "posed2", dict(base_pose=[p0[0] - 0.05, p0[1] + 0.04, p0[2]], side="same", roll_deg=None))
    return dict(base=base, same=same, swap=swap, posed=posed, posed2=posed2)


def test_no_plan_choice_is_the_problem_as_before(problems):
    (pj0, P0), (pj1, P1) = problems["base"], problems["same"]
    assert "plan" not in P0["grasp"] and "plan" not in P1["grasp"] and "plan_grasp" not in P0["assumptions"]
    assert HPL.content_key(pj0) == HPL.content_key(pj1)                                         # a default choice is not a new problem (the cache is shared)
    assert len(P0["grasp"]["base_guesses"]) == HPR.BASE_GUESS["n"]


def test_side_swaps_the_handle_assignment(problems):
    (pj0, P0), (pj1, P1) = problems["base"], problems["swap"]
    g0, g1 = P0["grasp"], P1["grasp"]
    assert g1["tabs"] == {"left": g0["tabs"]["right"], "right": g0["tabs"]["left"]} and g1["tabs"] != g0["tabs"]
    assert g1["approach"]["left"] == g0["approach"]["right"] and g1["approach"]["right"] == g0["approach"]["left"]
    assert g1["tilt"]["sign"] == {"left": g0["tilt"]["sign"]["right"], "right": g0["tilt"]["sign"]["left"]}
    assert np.allclose(_handle_pos(pj1, "tab_left")[:3], _handle_pos(pj0, "tab_right")[:3], atol=1e-6)               # the handle position (xyz): the other tab's centre
    assert np.allclose(_handle_pos(pj1, "tab_right")[:3], _handle_pos(pj0, "tab_left")[:3], atol=1e-6)
    assert np.allclose(_handle_pos(pj1, "tab_left")[3:], _handle_pos(pj0, "tab_right")[3:], atol=1e-6)               # the plan's roll 180 gives the left claw the right claw's jaw sign (-1): the same frame (the two sites share their rotation)
    assert not np.allclose(_handle_pos(pj1, "tab_right")[3:], _handle_pos(pj0, "tab_left")[3:], atol=1e-3)           # ... and the right claw (now on the left tab) the sign -1 where it had +1: turned 180 deg
    assert g1["plan"]["assign"] == {"left": "right", "right": "left"} and g1["plan"]["roll_deg"] == 180 and g1["plan"]["base_pose"] is None
    assert g1["base_guesses"] == g0["base_guesses"]                                             # no base pose in the plan: HPP's own guesses
    assert HPL.content_key(pj1) != HPL.content_key(pj0)


def test_base_pose_is_the_centre_of_the_draws(problems):
    for key, sgn in (("posed", 1.0), ("posed2", -1.0)):
        pj, P = problems[key]
        gp = P["grasp"]["plan"]
        c = np.array(gp["base_pose"])
        gs = np.array(P["grasp"]["base_guesses"])
        assert len(gs) == HPR.PLAN_GUESS_N and np.allclose(gs[0], c) and gp["base_region"] == json.loads(json.dumps(HPR.GRASP_BASE_REGION)) and gp["n_guesses"] == HPR.PLAN_GUESS_N
        R = HPR.GRASP_BASE_REGION
        cy, sy = np.cos(c[2]), np.sin(c[2])
        d = gs[1:, :2] - c[:2]
        dx, dy = cy * d[:, 0] + sy * d[:, 1], -sy * d[:, 0] + cy * d[:, 1]                                 # offsets in the frame of the plan's pose
        dyaw = np.degrees(gs[1:, 2] - c[2])
        assert (dx >= R["dx_m"][0] - 1e-9).all() and (dx <= R["dx_m"][1] + 1e-9).all() and (dy >= R["dy_m"][0] - 1e-9).all() and (dy <= R["dy_m"][1] + 1e-9).all()
        assert (dyaw >= R["dyaw_deg"][0] - 1e-9).all() and (dyaw <= R["dyaw_deg"][1] + 1e-9).all() and dx.std() > 0.01        # drawn, inside the region
        assert "plan_grasp" in P["assumptions"] and "PLAN_GUESS_N" in P["assumptions"]
    (pa, Pa), (pb, Pb), (p0, P0) = problems["posed"], problems["posed2"], problems["base"]
    assert Pa["grasp"]["base_guesses"][0] != Pb["grasp"]["base_guesses"][0] != P0["grasp"]["base_guesses"][0]
    assert len({HPL.content_key(pa), HPL.content_key(pb), HPL.content_key(p0)}) == 3             # the cache key carries the base pose


def test_locked_base_solve_refuses_a_plan_base_pose(world, tmp_path):
    with pytest.raises(ValueError):
        HPR.build_problem(tmp_path / "x", world, BSW, cmd=BX.ROUTE_CMD, seed=0, task="box_stand", grasp=True, start_arms=AP.TUCKED_Q, base_solve="locked", grasp_plan=dict(base_pose=[0.0, 0.0, 0.0]))


def test_region_guesses_first_is_the_pose_and_seeded():
    a = HPR.region_guesses([1.0, 2.0, 0.5], np.random.default_rng(3), n=5)
    b = HPR.region_guesses([1.0, 2.0, 0.5], np.random.default_rng(3), n=5)
    assert a[0] == [1.0, 2.0, 0.5] and a == b and len(a) == 5 and a[1] != a[0]
