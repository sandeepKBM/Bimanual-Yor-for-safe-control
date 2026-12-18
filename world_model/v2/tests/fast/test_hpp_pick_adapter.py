"""planners/hpp_pick.py: the adapter of the whole-body pick server -- refusal codes, cache, timeout.  No HPP env, no sim: the 'interpreter' is a shell script that writes a canned solution."""
import math
import json
import pathlib
import stat
import time

import pytest

from world_model.v2.planners import hpp_pick as HP


@pytest.fixture
def prob(tmp_path, monkeypatch):
    monkeypatch.setattr(HP.HPL, "env_versions", lambda: {"fake": "1"})
    out = tmp_path / "q" / "out"
    out.mkdir(parents=True)
    f = out / "a.urdf"
    f.write_text(f"<robot path='{out}'/>")
    pj = out / "problem.json"
    pj.write_text(json.dumps(dict(out_dir=str(out), files=dict(a=str(f)), seed=0)))
    return pj


def fake_python(tmp_path, body, name="fakepy"):
    p = tmp_path / name
    p.write_text("#!/bin/sh\n" + body)
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return p


def sol_script(tmp_path, sol, name="fakepy"):
    return fake_python(tmp_path, f"cat > \"$3\" <<'EOF'\n{json.dumps(sol)}\nEOF\n", name)


@pytest.mark.parametrize("server,code", [("no_goal", "grasp_unreachable"), ("no_path", "hpp_no_path"), ("invalid_path", "hpp_no_path"), ("stats_violation", "hpp_no_path"), ("error", "hpp_error")])
def test_refusal_mapping(tmp_path, prob, server, code):
    py = sol_script(tmp_path, dict(refused=server, part="transit", detail="x"))
    with pytest.raises(HP.HppPickRefused) as e:
        HP.run(prob, timeout_s=20, cache_dir=tmp_path / "cache", hpp_python=py)
    assert e.value.code == code and code in HP.REFUSALS


def test_solution_cached_and_error_not_cached(tmp_path, prob):
    py = sol_script(tmp_path, dict(parts={"transit": {}}, goal={}))
    s1 = HP.run(prob, timeout_s=20, cache_dir=tmp_path / "cache", hpp_python=py)
    assert s1["_meta"]["cached"] is False
    dead = fake_python(tmp_path, "exit 3\n", "deadpy")                      # a second call must hit the cache, never the (dead) interpreter
    s2 = HP.run(prob, timeout_s=20, cache_dir=tmp_path / "cache", hpp_python=dead)
    assert s2["_meta"]["cached"] is True and s2["parts"] == s1["parts"]
    # a different problem is a miss
    P = json.loads(prob.read_text())
    P["seed"] = 1
    prob.write_text(json.dumps(P))
    with pytest.raises(HP.HppPickRefused) as e:
        HP.run(prob, timeout_s=20, cache_dir=tmp_path / "cache", hpp_python=dead)
    assert e.value.code == "hpp_error"                                         # no solution written by the dead interpreter
    assert not list((tmp_path / "cache").glob("*.tmp*"))
    n = len(list((tmp_path / "cache").glob("*.json")))
    err = sol_script(tmp_path, dict(refused="error", part="", detail="boom"), "errpy")
    with pytest.raises(HP.HppPickRefused):
        HP.run(prob, timeout_s=20, cache_dir=tmp_path / "cache", hpp_python=err)
    assert len(list((tmp_path / "cache").glob("*.json"))) == n                 # an error is not cached
    nogoal = sol_script(tmp_path, dict(refused="no_goal", part="goal", detail="x"), "ngpy")
    with pytest.raises(HP.HppPickRefused):
        HP.run(prob, timeout_s=20, cache_dir=tmp_path / "cache", hpp_python=nogoal)
    with pytest.raises(HP.HppPickRefused) as e:
        HP.run(prob, timeout_s=20, cache_dir=tmp_path / "cache", hpp_python=dead)
    assert e.value.code == "grasp_unreachable"                                 # a finished refusal is cached


def test_timeout_kills_the_group(tmp_path, prob):
    py = fake_python(tmp_path, "sleep 30\n", "slowpy")
    t0 = time.time()
    with pytest.raises(HP.HppPickRefused) as e:
        HP.run(prob, timeout_s=1.0, cache_dir=tmp_path / "cache", hpp_python=py)
    assert e.value.code == "timeout" and time.time() - t0 < 10


def test_missing_env_is_named(tmp_path, prob):
    with pytest.raises(HP.HppPickRefused) as e:
        HP.run(prob, timeout_s=5, cache_dir=tmp_path / "cache", hpp_python=tmp_path / "nope")
    assert e.value.code == "hpp_error"


def test_transit_target_grows_away_from_the_camera():
    """the transit obstacle = the scanned box + UNSEEN_DEPTH_M behind it (along base -> centre); the grasp keeps the scanned box."""
    from world_model.v2.backends import hpp_pick_problem as HPR
    c, h, y = HPR.transit_target((1.0, 0.0, 0.9), (0.02, 0.01, 0.04), 0.0, (0.0, 0.0), depth=0.08, pad=0.0)
    assert c == pytest.approx((1.04, 0.0, 0.9)) and h == pytest.approx((0.06, 0.01, 0.04)) and y == 0.0       # the box grows 8 cm in +x (away from the base), centre shifts 4 cm
    c, h, y = HPR.transit_target((0.0, 1.0, 0.9), (0.02, 0.01, 0.04), math.pi / 2, (0.0, 0.0), depth=0.08, pad=0.0)      # rotated box: the box x axis points along world +y: the growth lands on its own x half extent
    assert c == pytest.approx((0.0, 1.04, 0.9)) and h == pytest.approx((0.06, 0.01, 0.04), abs=1e-9)
    assert HPR.transit_target((1.0, 0.0, 0.9), (0.02, 0.01, 0.04), 0.0, (0.0, 0.0), depth=0.0, pad=0.0)[1] == (0.02, 0.01, 0.04)


def test_transit_target_pad_grows_every_face():
    from world_model.v2.backends import hpp_pick_problem as HPR
    c, h, y = HPR.transit_target((1.0, 0.0, 0.9), (0.02, 0.01, 0.04), 0.0, (0.0, 0.0), depth=0.08, pad=0.04)
    assert c == pytest.approx((1.04, 0.0, 0.9)) and h == pytest.approx((0.10, 0.05, 0.08))


def test_pick_catalogue_extend_and_matches_the_sim_props():
    import numpy as np
    from world_model.v2.perception.house import pick_catalogue as CAT
    from world_model.v2.backends.house.pick import props as PP
    names = {"bottle": "pp_bottle", "mug": "pp_mug", "box": "pp_cube", "crate": "pp_crate", "basket": "pp_basket"}
    for lab, nm in names.items():
        sx, sy, sz = PP.PROPS[nm]["size"]
        assert CAT.CATALOGUE[lab] == pytest.approx((sx, sy if PP.PROPS[nm]["kind"] == "box" else sx, sz))       # catalogue = the sim prop spec (cylinder: diameter x diameter x height)
    prop = dict(label="mug", extent=(0.041, 0.019, 0.082), centroid=np.array([0.0, 0.40, 0.938]), yaw=0.0, top_z=0.979, base_z=0.897)
    e = CAT.extend(prop)
    assert e["extent"] == pytest.approx((0.055, 0.055, 0.095))
    assert e["centroid"][1] == pytest.approx(0.40 + 0.5 * (0.055 - 0.019)) and e["centroid"][0] == pytest.approx(0.0)     # grows away from the camera along +y, symmetric laterally
    assert e["top_z"] == pytest.approx(0.897 + 0.095) and CAT.extend(dict(prop, label="unknown")) is None


def _card(tmp_path, t=0.020, a=0.004, l=0.003):
    p = tmp_path / "CARD.json"
    p.write_text(json.dumps(dict(channels={"cart_transit_m": dict(max=t), "cart_approach_m": dict(max=a), "cart_lift_m": dict(max=l)})))
    return str(p)


def test_cross_margins_read_the_card_rounded_up(tmp_path, monkeypatch):
    """review 2026-12-10: the extra clearance per leg = the MEASURED cart_<phase>_m max of the cross-track card, rounded UP to 1 mm."""
    from world_model.v2.backends import hpp_pick_problem as HPR
    from world_model.v2.core import results as R
    monkeypatch.setattr(R, "HPP_CROSS_TRACK_CARD", _card(tmp_path, 0.0201, 0.004, 0.0031))
    monkeypatch.setattr(HPR, "USE_CROSS_CARD", True)
    assert HPR.cross_margins_m() == dict(transit=0.021, approach=0.004, lift=0.004)
    monkeypatch.setattr(HPR, "USE_CROSS_CARD", False)                              # the card harness: zeros
    assert HPR.cross_margins_m() == dict(transit=0.0, approach=0.0, lift=0.0)


def test_missing_or_broken_card_is_refused_by_name(tmp_path, monkeypatch):
    """a missing card must not turn into an HPP error nor into a plan at the bare CLEARANCE_MIN: MissingCard (nero_plan -> PickRefusal missing_card)."""
    from world_model.v2.backends import hpp_pick_problem as HPR
    from world_model.v2.core import results as R
    monkeypatch.setattr(HPR, "USE_CROSS_CARD", True)
    monkeypatch.setattr(R, "HPP_CROSS_TRACK_CARD", str(tmp_path / "nope.json"))
    with pytest.raises(HPR.MissingCard):
        HPR.cross_margins_m()
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(dict(channels={})))
    monkeypatch.setattr(R, "HPP_CROSS_TRACK_CARD", str(bad))
    with pytest.raises(HPR.MissingCard):
        HPR.cross_margins_m()
