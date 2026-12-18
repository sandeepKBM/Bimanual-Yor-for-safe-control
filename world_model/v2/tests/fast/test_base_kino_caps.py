"""backends/base_kino_caps: the follow ratio of a logged route drive, the cap rule, the mass lookup at the UPPER end, the plan box."""
import json

import numpy as np

from world_model.v2.backends import base_kino_caps as KC
from world_model.v2.core import base_box as BX


def _cols(wref, lag_ratio, T=12.0, hz=40.0):
    t = np.arange(0, T, 1 / hz)
    ref = np.where((t > 1) & (t < 11), wref, 0.0)
    z = np.zeros_like(t)
    return dict(t_s=t, ref_vx=z, ref_vy=z, vx=z, vy=z, ref_wz=ref, wz=ref * lag_ratio)


def test_steady_yaw_ratio_is_achieved_over_reference():
    rows = KC.drive_rows(_cols(0.2, 0.7), dict(v=0.1, a=0.1, w=0.2, alpha=0.2), 2.75)
    r = [x[2] for x in rows if x[0] == "w"]
    assert len(r) > 5 and abs(np.median(r) - 0.7) < 1e-6 and all(x[1] == 0.2 for x in rows if x[0] == "w")


def test_cap_is_the_top_of_the_contiguous_passing_run_and_unmet_has_none():
    rows = {}
    for m, ok in ((0.75, 0.9), (4.75, 0.5)):
        for L in (0.05, 0.1, 0.2):
            rows[(m, "w", L)] = [ok] * 20
        for L in (0.025, 0.05, 0.1, 0.2):
            rows[(m, "a", L)] = [0.8] * 5 if L <= 0.1 else [0.4] * 5          # a fails above 0.1
        for L in (0.05, 0.1):
            rows[(m, "alpha", L)] = [0.8] * 5
        rows[(m, "v", 0.1)] = [1.0] * 5
    M = KC.derive(rows)
    assert M["table"]["0.75"]["w"]["cap"] == 0.2 and M["table"]["0.75"]["a"]["cap"] == 0.1 and M["table"]["0.75"]["a"]["binds"]
    assert M["table"]["4.75"]["w"]["cap"] is None and M["table"]["4.75"]["w"]["unmet"]


def test_mass_lookup_takes_the_upper_level_and_flags_extrapolation():
    M = dict(masses_kg=[0.0, 0.75, 2.75, 4.75], table={f"{m:g}": {k: dict(cap=c, unmet=False) for k, c in zip(("a", "w", "alpha"), (0.1, w, 0.2))} for m, w in ((0.0, 0.4), (0.75, 0.3), (2.75, 0.2), (4.75, 0.1))})
    assert KC.caps_for_mass(M, 1.0)["mass_level"] == 2.75 and KC.caps_for_mass(M, 1.0)["w"] == 0.2
    assert KC.caps_for_mass(M, 0.75)["mass_level"] == 0.75
    c = KC.caps_for_mass(M, 5.25)
    assert c["mass_level"] == 4.75 and c["extrapolated"]


def test_plan_box_is_the_plain_box_without_a_file_and_capped_with_one(tmp_path):
    b0, info = KC.plan_box("box_stand", 0.1, path=str(tmp_path / "none.json"))
    assert info is None and b0 == BX.box_of(0.1)
    M = dict(version=KC.VERSION, masses_kg=[0.0, 4.75], table={m: {k: dict(cap=c, unmet=False) for k, c in zip(("a", "w", "alpha"), (0.05, 0.1, 0.1))} for m in ("0", "4.75")})
    p = tmp_path / "caps.json"
    p.write_text(json.dumps(M))
    b, info = KC.plan_box("box_stand", 0.1, mass_hi_kg=3.0, path=str(p))
    assert (b.v, b.a, b.w, b.alpha) == (0.1, 0.05, 0.1, 0.1) and info["mass_level"] == 4.75
    b2, info2 = KC.plan_box("box_stand", 0.1, path=str(p))          # no caller mass: the prior's upper end + the empty crate, never the world's mass
    assert info2["mass_kg"] > 5.0
