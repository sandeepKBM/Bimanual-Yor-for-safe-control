"""G4 (11-20): adapters/geom_bind.py -- the binder of the proposer's 2D boxes to the sim entities.  Synthetic segmentation views (no simulation) for the rules; one fresh render of a
fixture world (stack/proposer/fixtures/geo_boxes/w04.json, subprocess, MUJOCO_GL osmesa unless set) for the real path.  No network."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from world_model.v2.adapters import geom_bind as GB
from world_model.v2.adapters import geom_probe_run as GPR

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
GM = {0: "crate", 1: "counter", 2: "bookcase_mid", 3: "bookcase_top"}


def _views(rects, labels=("a", "b")):
    """rects: {geom id: (v0, v1, u0, u1)} drawn in order (later covers earlier) on a 200x300 image, identical in every photo."""
    out = []
    for lb in labels:
        g = np.full((200, 300), -1, np.int32)
        for gid, (v0, v1, u0, u1) in rects.items():
            g[v0:v1, u0:u1] = gid
        out.append(dict(label=lb, gimg=g))
    return out


def _ent(name, boxes, roles=()):
    return dict(name=name, roles=list(roles), boxes=boxes)


def _both(box):
    return {"a": list(box), "b": list(box)}


R = {1: (100, 180, 20, 140), 0: (80, 120, 50, 110), 2: (10, 30, 150, 250), 3: (60, 90, 200, 280)}     # counter, crate on it, two boards (all > 200 px)


def _ok_reply():
    return dict(entities=[_ent("box", _both((50, 80, 110, 120)), ["carried"]), _ent("table", _both((20, 80, 140, 180)), ["start_support"]),
                          _ent("shelf", _both((150, 10, 250, 30)), ["goal_support"]), _ent("lid", _both((200, 60, 280, 90)))])


def test_bind_ok_and_scene_geom():
    b = GB.bind_from_views(_ok_reply(), _views(R), GM)
    assert b.refusal is None, b.refusal
    assert b.targets == {"box": "crate", "table": "counter", "shelf": "bookcase_mid", "lid": "bookcase_top"}
    assert "box" not in b.entity_geom and b.entity_geom["table"] == "counter"          # the carried crate has no scene geom entry
    assert GB.SCENE_GEOM["pan_table"] == "pan_table_top"


def test_support_hidden_behind_its_load_binds_to_the_support():
    """the crate's box is the smaller box; most of the counter's visible pixels lie inside it (78 % in w04), but the counter's own box holds all of them: the counter binds to the counter."""
    rects = {1: (100, 140, 20, 140), 0: (80, 140, 30, 130)}        # the crate covers most of the counter's top
    rep = dict(entities=[_ent("box", _both((30, 80, 130, 140)), ["carried"]), _ent("table", _both((20, 80, 140, 140)), ["start_support"])])
    b = GB.bind_from_views(rep, _views(rects), {0: "crate", 1: "counter"})
    assert b.refusal is None and b.targets == {"box": "crate", "table": "counter"}


def test_ambiguous_across_photos():
    rep = _ok_reply()
    rep["entities"][0]["boxes"] = {"a": [50, 80, 110, 120]}                                        # the crate's box only in photo a
    rep["entities"].append(_ent("alt", {"b": [48, 78, 112, 122]}))                               # another entity boxes the crate in photo b
    b = GB.bind_from_views(rep, _views(R), GM)
    assert b.refusal and b.refusal["kind"] == "ambiguous" and b.targets == {}
    assert set(b.refusal["items"][0]["entities"]) == {"box", "alt"}


def test_ambiguous_equal_boxes():
    rep = _ok_reply()
    rep["entities"].append(_ent("twin", _both((50, 80, 110, 120))))                              # same box as the crate's, other name
    b = GB.bind_from_views(rep, _views(R), GM)
    assert b.refusal and b.refusal["kind"] == "ambiguous"


def test_split_one_entity_covers_two_objects():
    rep = _ok_reply()
    rep["entities"][2] = _ent("shelves", _both((150, 10, 280, 90)), ["goal_support"])            # one box over both boards
    rep["entities"].pop(3)
    own = {s: s for s in GM.values()}                                                              # each sim entity its own assembly (the pre-11-22 rule); USER 11-22 default: mid + top are one bookcase
    b = GB.bind_from_views(rep, _views(R), GM, assembly=own)
    assert b.refusal and b.refusal["kind"] == "split"
    assert b.refusal["items"][0] == dict(kind="split", entity="shelves", n_objects=2)


def _has_float(o):
    return isinstance(o, float) or (isinstance(o, dict) and any(_has_float(v) for v in o.values())) or (isinstance(o, list) and any(_has_float(v) for v in o))


def test_uncovered_shows_photo_label_and_pixel_box_only():
    rep = _ok_reply()
    rep["entities"].pop(3)                                                                         # the second board has no entity
    b = GB.bind_from_views(rep, _views(R), GM)
    assert b.refusal and b.refusal["kind"] == "uncovered"
    it = b.refusal["items"][0]
    assert set(it) == {"kind", "photo", "box"} and it["photo"] in ("a", "b") and it["box"] == [200, 60, 280, 90]
    flat = json.dumps(b.refusal)
    assert not _has_float(b.refusal)                                                               # integers only: no metre
    assert "bookcase_top" not in flat and "counter" not in flat                                    # no sim name


def test_role_entity_must_bind_and_carried_must_be_crate():
    rep = _ok_reply()
    rep["entities"][2]["boxes"] = {}                                                               # goal support with no box
    b = GB.bind_from_views(rep, _views(R), GM)
    assert b.refusal and "role_entity" in b.refusal["kinds"] and any(i.get("role") == "goal_support" for i in b.refusal["items"])
    rep = _ok_reply()
    rep["entities"][0]["roles"] = []
    rep["entities"][3]["roles"] = ["carried"]                                                      # the carried role on a board; the crate is boxed by a non-carried entity
    b = GB.bind_from_views(rep, _views(R), GM)
    assert b.refusal and b.refusal["kind"] == "role_entity" and {i["entity"] for i in b.refusal["items"]} == {"lid", "box"}


def test_not_seen_below_min_vis_is_not_uncovered():
    r = dict(R)
    r[3] = (60, 62, 200, 280)                                                                      # 160 px < MIN_VIS_PX in both photos
    assert 80 * 2 < 2 * GB.MIN_VIS_PX
    rep = _ok_reply()
    rep["entities"].pop(3)
    b = GB.bind_from_views(rep, _views(r), GM)
    assert b.refusal is None and "bookcase_top" not in b.report["bound"] and b.report["visible_px"]["bookcase_top"]["a"] == 160


def test_invalid_boxes_and_assumed_values():
    rep = _ok_reply()
    rep["entities"][0]["boxes"] = {"a": [50, 80, 40, 120]}
    b = GB.bind_from_views(rep, _views(R), GM)
    assert b.refusal and b.refusal["kind"] == "invalid_boxes"
    b = GB.bind_from_views(dict(entities=[_ent("box", {"nope": [0, 0, 5, 5]})]), _views(R), GM)
    assert b.refusal and b.refusal["kind"] == "invalid_boxes"
    assert (GB.BIND_FRAC, GB.MIN_VIS_PX) == (0.6, 200)


def test_probe_group_restricts_to_the_assembly():
    assert set(GPR.probe_group("bookcase_mid")) == set(GPR.BOOK_ALL) and "counter" not in GPR.probe_group("bookcase_top")
    assert GPR.probe_group("crate") == ("crate", "counter") == GPR.probe_group("counter")
    assert GPR.probe_group("pan_table") == ("pan_table",)
    from world_model.v2.stack import geometry as G
    gs = G.GeometrySet()
    gs.add_entity("box", "object", ["carried"])
    with pytest.raises(ValueError):
        GPR.run_scene(None, None, None, gs, {}, probe_entity="nope")


_LIVE = """
import json, os, sys, importlib
from world_model.v2.adapters import geom_bind as GB
S = importlib.import_module("world_model.v2.nero.results.geom_noise_2026-11-19.study")
fx = json.load(open(sys.argv[1]))
w, m, d = S._scene("box_bookcase", fx["world"])
b = GB.bind_entities(dict(entities=fx["entities"]), m, d, w)
print("RESULT " + json.dumps(dict(refusal=b.refusal, targets=b.targets, entity_geom=b.entity_geom)))
"""


@pytest.mark.skipif(os.environ.get("G4_SKIP_LIVE") == "1", reason="live render skipped")
def test_bind_fixture_world4_live():
    fx = os.path.join(ROOT, "world_model", "v2", "stack", "proposer", "fixtures", "geo_boxes", "w04.json")
    if not os.path.exists(fx):
        pytest.skip("fixture w04.json not generated")
    env = dict(os.environ, MUJOCO_GL=os.environ.get("MUJOCO_GL", "osmesa"), PYTHONPATH=ROOT, BIMANUAL_NO_NETWORK="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    r = subprocess.run([sys.executable, "-c", _LIVE, fx], env=env, capture_output=True, text=True, timeout=900, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    res = json.loads(next(l for l in r.stdout.splitlines() if l.startswith("RESULT "))[7:])
    assert res["refusal"] is None
    assert res["targets"]["crate"] == "crate" and res["targets"]["counter"] == "counter" and "crate" not in res["entity_geom"]
    assert res["entity_geom"]["pan_table"] == "pan_table_top" and len(res["targets"]) == 11
