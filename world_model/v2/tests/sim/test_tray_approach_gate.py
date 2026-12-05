"""Tray planner assumptions (11-20, step 12 S12-3).  SIMULATION ONLY, CPU, no network.

  test_object_box_tray_top_counts_rim_and_mugs   object_box(tray world): height = base plate + max(rim, mug) (MODEL scenes.TrayWorld), so approach._top_height sees the mug tops
  test_object_box_box_unchanged                  the crate's object_box is its box_outer (unchanged)
  test_top_height_sees_tray                      approach._top_height over the tray claws' xy = counter top + 0.008 + 0.095 (not the counter top)
  test_tucked_pose_clear_tray                    TUCKED_Q: >= CLEARANCE_MIN from every world geom (counter2 / table2 scene) at the start pose of tray worlds 0..N_TUCK-1 (owner: 0..9)
"""
import numpy as np
import pytest

from world_model.v2.backends import base_sweep as BSW
from world_model.v2.robots.nero_arm import clearance as CL
from world_model.v2.envs.table_behind import worlds as SM
from world_model.v2.core.worlds import objects as OB
from world_model.v2.backends.scenes import contents as SC
from world_model.v2.planners import approach as AP

N_TUCK = 10


def test_object_box_tray_top_counts_rim_and_mugs():
    w = SM.behind_world("tray6_behind", 0)[1]
    ob = BSW.object_box(w)
    assert abs(2 * ob["half"][2] - (0.008 + OB.CUP["H"])) < 1e-12, ob
    assert 2 * ob["half"][2] > w.base_t + w.rim_h                      # above the rim
    nomug = BSW.object_box(SC.TrayWorld(n_cups=0))
    assert abs(2 * nomug["half"][2] - (w.base_t + w.rim_h)) < 1e-12     # no mugs: the rim is the top
    assert abs(2 * ob["half"][0] - OB.TRAY["lx"]) < 1e-12 and abs(2 * ob["half"][1] - OB.TRAY["ly"]) < 1e-12


def test_object_box_box_unchanged():
    for i in range(3):
        w = SM.behind_world("box_bookcase", i)[1]
        ob = BSW.object_box(w)
        assert ob["half"] == tuple(float(v) / 2 for v in w.box_outer)


def test_top_height_sees_tray():
    w = SM.behind_world("tray6_behind", 0)[1]
    sup = BSW.supports(w)
    xy = [(float(w.obj_xy[0]), float(w.obj_xy[1]))]
    z, what = AP._top_height(BSW, w, xy)
    assert abs(z - (float(sup["counter"]["top"]) + 0.008 + OB.CUP["H"])) < 1e-9 and what == "object", (z, what)


def test_tucked_pose_clear_tray():
    for i in range(N_TUCK):
        w = SM.behind_world("tray6_behind", i)[1]
        p0 = BSW.start_pose(w)
        r = BSW.sweep(w, [(0, *p0)], q_hold={s: np.asarray(AP.TUCKED_Q[s], float) for s in ("left", "right")}, claw_frac=1.0, load_rides=False)
        assert r["min_dist"] >= CL.CLEARANCE_MIN, (i, r["worst"])
