"""Tests of nero/contents/box_score.py (step 10 box scorer).  Offline: hand-built truth for the pure scorer, mock backends for run().  No network.

Pure:   test_iou_known, test_missing_view, test_perfect_reply_scores_one, test_empty_reply_is_refusal, test_invalid_reply, test_last_json_object_used, test_yaw_symmetry,
        test_bookcase_split_into_boards, test_extras_and_role_dup, test_geo_photo_size_is_room_size
MuJoCo: test_truth_boxes_world0, test_missing_photo, test_record_and_offline_replay (a 2208x1242 room4 render per world on CPU: ~30 s)
"""
import json
import math
import shutil
from types import SimpleNamespace

import pytest

from world_model.v2.nero.contents import box_score as BX

CUBE = dict(cx=0.0, cy=0.0, cz=0.5, sx=1.0, sy=1.0, sz=1.0, yaw=0.0)


def box(cx, cy, cz, sx, sy, sz, yaw=0.0):
    return dict(cx=cx, cy=cy, cz=cz, sx=sx, sy=sy, sz=sz, yaw=yaw)


def test_iou_known():
    a = dict(CUBE)
    assert BX.iou3d(a, a) == pytest.approx(1.0)
    assert BX.iou3d(a, dict(a, cx=0.5)) == pytest.approx(1 / 3)
    assert BX.iou3d(a, dict(a, cx=5.0)) == 0.0
    assert BX.iou3d(a, dict(a, cz=1.0)) == pytest.approx(1 / 3)                 # z offset half a height
    assert BX.iou3d(a, dict(a, yaw=math.pi / 4)) == pytest.approx(1 / math.sqrt(2))   # octagon 2(sqrt2-1) over the union 1 + 1 - octagon
    assert BX.iou3d(a, dict(a, yaw=math.pi / 2)) == pytest.approx(1.0)
    assert BX.iou3d(box(0, 0, 0, 0, 1, 1), box(0, 0, 0, 0, 1, 1)) == 0.0        # zero volume: no division error
    assert BX.iou2d([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert BX.iou2d([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3)
    assert BX.iou2d([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0


# ----------------------------------------------------------------------------------------------------------------------- hand truth and replies
PH = list(BX.PHOTOS)
T3 = dict(crate=box(0.363, -0.242, 0.906, 0.232, 0.262, 0.154, 0.066), counter=box(0.40, -0.24, 0.41, 0.8, 1.2, 0.82, 0.0),
          floor=box(-1.2, 0.0, 0.45, 0.35, 0.90, 0.03, 0.0), plinth=box(-1.2, 0.0, 0.42, 0.30, 0.80, 0.06, 0.0),
          table=box(1.5, 1.0, 0.75, 0.8, 0.8, 0.05, 0.2), table_legs=box(1.5, 1.0, 0.375, 0.76, 0.76, 0.75, 0.2),
          bookcase=box(-1.2, 0.0, 0.9, 0.4, 1.0, 1.8, 0.0))
B2 = dict(crate={"room_front": [100, 100, 200, 180], "room_left": [300, 120, 380, 190], "room_back": [900, 500, 980, 560], "room_right": [50, 60, 140, 130]},
          counter={p: [10, 300, 800, 700] for p in PH},
          goal_support={"room_front": [1000, 400, 1200, 450], "room_left": [950, 410, 1150, 460], "room_back": None, "room_right": [920, 400, 1120, 440]},
          table={p: [1500, 200, 1900, 600] for p in PH},
          bookcase={p: [900, 100, 1300, 900] for p in PH})


def truth():
    els = {}
    for e in BX.ELEMENTS:
        n = e["name"]
        alts = {"crate": [T3["crate"]], "counter": [T3["counter"]], "goal_support": [T3["floor"], T3["plinth"]], "table": [T3["table"], T3["table_legs"]], "bookcase": [T3["bookcase"]]}[n]
        els[n] = dict(kind=e["kind"], role=e["role"], group=e["group"], alternates=alts, box2d=dict(B2[n]), n_px={p: (1000 if B2[n][p] else 0) for p in PH}, src="hand")
    return dict(task="box_bookcase", size=[2208, 1242], photos=list(PH), elements=els, tag="hand")


def prior(b, w=0.0):
    return {f: [b[f] - w, b[f] + w] for f in BX.FIELDS}


def ent(name, kind, b, roles=(), boxes=None, w=0.0):
    d = dict(name=name, kind=kind, roles=list(roles), priors=prior(b, w), why={f: "r" for f in BX.FIELDS})
    if boxes is not None:
        d["boxes"] = {k: v for k, v in boxes.items() if v}
    return d


def perfect():
    return dict(entities=[ent("crate", "object", T3["crate"], ["carried"], B2["crate"]), ent("counter", "support", T3["counter"], [], B2["counter"]),
                          ent("lower_floor", "support", T3["floor"], ["goal_support"], B2["goal_support"]), ent("pan_table", "support", T3["table"], [], B2["table"]),
                          ent("bookcase", "obstacle", T3["bookcase"], [], B2["bookcase"])],
                probes=[dict(probe="measure_box", entity="crate")], why="x")


def test_perfect_reply_scores_one():
    r = BX.score(perfect(), truth())
    assert r["status"] == "ok", r["reason"]
    s = r["summary"]
    assert s["score"] == pytest.approx(1.0) and s["contain_frac"] == 1.0 and s["iou2d_mean"] == pytest.approx(1.0)
    assert s["n_missing"] == 0 and r["extras"] == [] and s["n_missing_view"] == 0 and s["n_box_errors"] == 0
    assert s["role_ok"] == dict(carried=True, goal_support=True)
    assert s["scale_fit"] == pytest.approx(1.0) and s["iou2d_mean_at_fit"] == pytest.approx(1.0)
    assert s["centre_err_m"]["max"] == pytest.approx(0.0, abs=1e-9)
    assert r["elements"]["goal_support"]["iou2d"]["room_back"] is None            # truth not visible: not counted
    assert r["elements"]["bookcase"]["members"] == ["lower_floor", "bookcase"]
    json.dumps(r)


def test_missing_view():
    rep = perfect()
    del rep["entities"][0]["boxes"]["room_back"]                                    # truth is visible there
    rep["entities"][2]["boxes"]["room_back"] = [1000, 200, 1100, 300]                         # a box where the truth is not visible: not counted, no error
    r = BX.score(rep, truth())
    c = r["elements"]["crate"]
    assert c["missing_view"] == ["room_back"] and c["iou2d"]["room_back"] == 0.0
    assert r["elements"]["goal_support"]["missing_view"] == [] and r["elements"]["goal_support"]["iou2d"]["room_back"] is None
    assert r["summary"]["n_missing_view"] == 1
    assert r["summary"]["iou2d_mean"] == pytest.approx(1 - 1 / 19)                  # 19 visible (element, photo) pairs, one scores 0
    rep = perfect()
    rep["entities"][0]["boxes"]["room_back"] = [10, 10, 5, 5]                       # malformed: u0 >= u1
    rep["entities"][0]["boxes"]["room_nowhere"] = [1, 1, 2, 2]                      # unknown photo
    r = BX.score(rep, truth())
    assert len(r["elements"]["crate"]["box_errors"]) == 2 and r["elements"]["crate"]["iou2d"]["room_back"] == 0.0 and r["status"] == "ok"


@pytest.mark.parametrize("reply", ["", "   ", None, {"entities": []}, "{}", '{"entities": [], "why": "cannot"}'])
def test_empty_reply_is_refusal(reply):
    r = BX.score(reply, truth())
    assert r["status"] == "refusal"
    assert r["summary"]["score"] == 0.0 and r["summary"]["n_missing"] == 5
    assert all(e["missing"] and e["iou3d"] == 0.0 and not any(e["contained"].values()) for k, e in r["elements"].items() if k != "bookcase")
    assert r["elements"]["crate"]["iou2d"]["room_front"] == 0.0 and r["elements"]["goal_support"]["iou2d"]["room_back"] is None


def test_invalid_reply():
    r = BX.score("no json here", truth())
    assert r["status"] == "invalid" and "no JSON" in r["reason"] and r["summary"]["score"] == 0.0 and r["summary_priors_only"] is None
    rep = perfect()
    rep["entities"][1]["kind"] = "furniture"
    r = BX.score(rep, truth())
    assert r["status"] == "invalid" and "kind" in r["reason"] and r["summary"]["score"] == 0.0 and r["summary_priors_only"] is None
    rep = perfect()
    rep["probes"] = [dict(probe="measure_everything", entity="crate")]
    r = BX.score(json.dumps(rep), truth())
    assert r["status"] == "invalid" and "probe" in r["reason"]
    assert r["summary"]["score"] == 0.0                                              # the headline stays 0 ...
    assert r["summary_priors_only"]["score"] == pytest.approx(1.0)                   # ... the prior quality is shown separately
    assert r["parse"] == dict(valid_geo=False, priors_only=True)


def test_last_json_object_used():
    first = dict(entities=[ent("crate", "object", dict(T3["crate"], cx=9.0), ["carried"])], why="draft")
    text = "thinking {not json}\n" + json.dumps(first) + "\nFinal answer:\n" + json.dumps(perfect()) + "\n"
    r = BX.score(text, truth())
    assert r["status"] == "ok" and r["summary"]["score"] == pytest.approx(1.0)
    r2 = BX.score(json.dumps(perfect()) + "\n" + json.dumps(first), truth())
    assert r2["summary"]["score"] < 0.3 and r2["elements"]["crate"]["centre_err_m"] > 8.0


def test_yaw_symmetry():
    rep = perfect()
    c = T3["crate"]
    rep["entities"][0]["priors"].update(sx=[c["sy"]] * 2, sy=[c["sx"]] * 2, yaw=[c["yaw"] + math.pi / 2] * 2)
    r = BX.score(rep, truth())
    e = r["elements"]["crate"]
    assert e["iou3d"] == pytest.approx(1.0) and e["n_contained"] == 7 and e["yaw_err_deg"] == pytest.approx(0.0, abs=1e-6)
    assert max(e["size_err_m"].values()) == pytest.approx(0.0, abs=1e-9)
    assert r["summary"]["contain_frac"] == 1.0


def test_bookcase_split_into_boards():
    def board(n, cx, cy, sx, sy, sz, cz):
        return ent(n, "obstacle", box(cx, cy, cz, sx, sy, sz))
    rep = dict(entities=[board("back", -1.39, 0.0, 0.02, 1.0, 1.8, 0.9), board("left", -1.2, 0.49, 0.4, 0.02, 1.8, 0.9), board("right", -1.2, -0.49, 0.4, 0.02, 1.8, 0.9)])
    r = BX.score(rep, truth())
    g = r["elements"]["bookcase"]
    assert g["members"] == ["back", "left", "right"] and g["iou3d"] == pytest.approx(1.0) and r["extras"] == []
    assert r["summary"]["n_missing"] == 4
    rep = dict(entities=[board("left", -1.2, 0.49, 0.4, 0.02, 0.9, 0.45), board("right", -1.2, -0.49, 0.4, 0.02, 0.9, 0.45)])   # lower half only
    g = BX.score(rep, truth())["elements"]["bookcase"]
    assert g["iou3d"] == pytest.approx(0.5) and g["union_box"]["sz"] == pytest.approx(0.9)


def test_extras_and_role_dup():
    rep = perfect()
    rep["entities"].append(ent("floor", "obstacle", box(5.0, 5.0, 0.0, 10.0, 10.0, 0.01)))
    rep["entities"].append(ent("crate2", "object", box(0.363, -0.242, 0.906, 0.232, 0.262, 0.154, 0.066), ["carried"]))
    r = BX.score(rep, truth())
    assert r["status"] == "ok" and sorted(r["extras"]) == ["crate2", "floor"]
    assert r["elements"]["crate"]["role_dup"] == ["crate", "crate2"] and r["summary"]["role_ok"]["carried"] is False
    rep = perfect()
    rep["entities"][0]["roles"] = []                                                  # no carried role: matched like the others, role_ok False
    r = BX.score(rep, truth())
    assert r["elements"]["crate"]["matched"] == "crate" and r["elements"]["crate"]["role_ok"] is False and r["summary"]["score"] == pytest.approx(1.0)


def test_geo_photo_size_is_room_size():
    from world_model.v2.nero.contents import plan_images as PI
    from world_model.v2.stack.proposer import prompt as PR
    w, h = PI.room_size()
    assert f"{w} x {h} pixels" in PR.geo_first_prompt("box_bookcase")


# ----------------------------------------------------------------------------------------------------------------------- MuJoCo / run
@pytest.fixture(scope="module")
def world0():
    from world_model.v2.envs.table_behind import worlds as SM
    return SM.behind_world("box_bookcase", 0)[1]


def test_truth_boxes_world0(world0):
    from world_model.v2.nero.contents import geom_probe as GP
    t = BX.truth_boxes(world0)
    m, d = BX._settled(world0)
    assert t["size"] == [2208, 1242] and t["photos"] == PH and set(t["elements"]) == {e["name"] for e in BX.ELEMENTS}
    for k, v in GP.true_box(m, d, "crate").items():
        assert t["elements"]["crate"]["alternates"][0][k] == pytest.approx(v)
    cu = BX._union_box(m, d, GP.entity_geoms(m, "counter"), GP.true_box(m, d, "counter")["yaw"])
    for k, v in GP.true_box(m, d, "counter").items():
        assert cu[k] == pytest.approx(v, abs=1e-9)                                    # one geom: the union is the geom's box
    bk = t["elements"]["bookcase"]["alternates"][0]
    for part in BX._BOOK_BOARDS:
        b = GP.true_box(m, d, part)
        u = BX._union_of_boxes([bk, b], bk["yaw"])
        assert all(u[f] == pytest.approx(bk[f], abs=1e-6) for f in BX.FIELDS), part
    g = t["elements"]["goal_support"]
    assert len(g["alternates"]) == 2 and g["box2d"]["room_back"] is None and g["n_px"]["room_back"] < BX.VIS_MIN_PX
    assert len(t["elements"]["table"]["alternates"]) == 2
    assert t["elements"]["crate"]["box2d"]["room_front"] is not None
    json.dumps(t)
    # a truth-built reply scores 1.0 against this truth (3D)
    rep = dict(entities=[ent("crate", "object", t["elements"]["crate"]["alternates"][0], ["carried"]), ent("counter", "support", t["elements"]["counter"]["alternates"][0]),
                         ent("floor", "support", g["alternates"][0], ["goal_support"]), ent("table", "support", t["elements"]["table"]["alternates"][0]),
                         ent("bookcase", "obstacle", bk)])
    assert BX.score(rep, t)["summary"]["score"] == pytest.approx(1.0)


def _fake_views(paths, cameras):
    return lambda task, i, mode, out_dir: SimpleNamespace(paths=paths, cameras=cameras, assumptions={})


class _NoAsk:
    def ask(self, *a, **k):
        raise AssertionError("a request was sent")


def test_missing_photo(tmp_path, monkeypatch):
    from world_model.v2.nero.contents import plan_images as PI
    files = []
    for k in range(4):
        p = tmp_path / f"p{k}.png"
        p.write_bytes(b"x%d" % k)
        files.append(str(p))
    monkeypatch.setattr(PI, "render_views", _fake_views(files[:3], PH[:3]))
    res = BX.run(worlds=(0,), specs=("mock:fixture", "mock:numeric"), out_dir=tmp_path / "a", backend_factory=lambda s: _NoAsk())
    assert [r["status"] for r in res["rows"]] == ["missing_photo", "missing_photo"]
    (tmp_path / "p3.png").unlink()
    monkeypatch.setattr(PI, "render_views", _fake_views(files, PH))
    res = BX.run(worlds=(0,), specs=("mock:fixture", "mock:numeric"), out_dir=tmp_path / "b", backend_factory=lambda s: _NoAsk())
    assert [r["status"] for r in res["rows"]] == ["missing_photo", "missing_photo"] and "3 exist" in res["rows"][0]["reason"]


def test_record_and_offline_replay(tmp_path):
    specs = ("mock:fixture", "mock:numeric")
    photos = tmp_path / "photos"
    a = BX.run(worlds=(0,), specs=specs, out_dir=tmp_path / "a", photo_dir=photos)
    rows = a["rows"]
    assert [r["spec"] for r in rows] == list(specs) and all(r["status"] in ("ok", "invalid", "refusal") for r in rows), [r.get("reason") for r in rows]
    for r in rows:
        for k in ("spec", "model", "reasoning", "backend", "caveats", "request_hash", "prompt_sha", "system_sha", "prompt_version", "geo_prompt_version", "raw_reply_path"):
            assert r[k], k
        assert len(r["images"]) == 4 and all(len(i["sha256"]) == 64 for i in r["images"]) and [i["label"] for i in r["images"]] == PH
        assert r["cached"] is False and r["score"]["summary"]["score"] is not None
    assert rows[0]["prompt_sha"] == rows[1]["prompt_sha"] and rows[0]["images"] == rows[1]["images"] and rows[0]["request_hash"] != rows[1]["request_hash"]
    assert (tmp_path / "a" / "table.md").exists() and (tmp_path / "a" / "summary.json").exists()
    shutil.copytree(tmp_path / "a" / "llm_cache", tmp_path / "b" / "llm_cache")
    b = BX.run(worlds=(0,), specs=specs, out_dir=tmp_path / "b", photo_dir=photos, offline=True)
    assert all(r["cached"] is True for r in b["rows"])
    assert [r["score"] for r in b["rows"]] == [r["score"] for r in rows] and b["table"] == a["table"]
    assert (tmp_path / "b" / "table.md").read_bytes() == (tmp_path / "a" / "table.md").read_bytes()
    c = BX.run(worlds=(0,), specs=specs, out_dir=tmp_path / "b", photo_dir=photos, offline=True)                  # resume: nothing is re-asked, rows unchanged
    assert len((tmp_path / "b" / "rows.jsonl").read_text().splitlines()) == 2 and c["table"] == a["table"]
