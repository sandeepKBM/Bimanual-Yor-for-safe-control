"""mock proposer world index.

  test_world_of                      the world index of a photo path (any number of digits; the first image that names one)
  test_world_of_takes_the_last_folder a parent folder w<N> (e.g. /data/w2_test/) never wins over the run's photos/w<NN>/ folder
  test_geo_request_without_world     a geometry request whose photos name no world fails loud (never the hand world's fixture)
  test_new_object_uses_current_world a re-ask through a NEW mock object plans the world set by set_current_world, not the previous world of the process
"""
import pytest

from world_model.v2.proposer import mock as M


def test_world_of():
    assert M._world_of(["/a/b/w02_front.png"]) == 2
    assert M._world_of(["/a/w100/x.png"]) == 100
    assert M._world_of(["/a/w149_left.png"]) == 149
    assert M._world_of(["/a/none.png"]) is None
    assert M._world_of(["/a/w07_x.png", "/a/w100/x.png"]) == 7


def test_world_of_takes_the_last_folder():
    assert M._world_of(["/data/w2_test/photos/w07/cam0.png"]) == 7
    assert M._world_of(["/w3/run/photos/w12/0dcbc4edf609cc98.png"]) == 12


def test_geo_request_without_world():
    with pytest.raises(ValueError, match="no w<N> folder"):
        M.MockProposer("geo:oracle")._ask_geo(M.GEO_MARK, ["/x/photos/cam0.png"], "box_bookcase")


def test_new_object_uses_current_world(monkeypatch):
    seen = []
    monkeypatch.setattr(M, "oracle_plan", lambda task, wi, goal=None, **kw: seen.append(int(wi)) or dict(steps=[]))
    monkeypatch.setattr(M, "load_geo_fixture", lambda task, wi: [])
    monkeypatch.setattr(M, "geo_reply_fixture", lambda ents, v="ok": dict(entities=[]))
    M.MockProposer("geo:oracle")._ask_geo(M.GEO_MARK, ["/r/photos/w07/a.png"], "box_bookcase")   # world 7's geometry request (the previous world of this worker)
    M.set_current_world(8)                                                                       # run_world_geo starts world 8
    try:
        M.MockProposer("geo:oracle")._ask_geo("plan request", [], "box_bookcase")                # a re-ask through a new object, no photos
    finally:
        M.set_current_world(None)
    assert seen == [8]
