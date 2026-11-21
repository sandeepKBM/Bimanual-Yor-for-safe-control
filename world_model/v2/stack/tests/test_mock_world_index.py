from world_model.v2.stack.proposer import mock as M


def test_world_of():
    assert M._world_of(["/a/b/w02_front.png"]) == 2
    assert M._world_of(["/a/w100/x.png"]) == 100
    assert M._world_of(["/a/w149_left.png"]) == 149
    assert M._world_of(["/a/none.png"]) is None
    assert M._world_of(["/a/w07_x.png", "/a/w100/x.png"]) == 7
