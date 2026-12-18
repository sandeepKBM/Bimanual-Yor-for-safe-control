"""runs/goldens.py --write never overwrites a store: a folder that already holds a smoke's JSON is refused before anything is computed.

  test_write_refuses_existing_store   <dir>/run3_mock.json exists -> --write --only run3_mock exits 2, compute is not called, the file is unchanged
  test_write_into_new_folder          an empty folder -> --write writes <smoke>.json and <smoke>.sha256, exit 0
"""
from world_model.v2.runs import goldens as G


def test_write_refuses_existing_store(tmp_path, monkeypatch):
    (tmp_path / "run3_mock.json").write_text("old")
    monkeypatch.setattr(G, "compute", lambda name: (_ for _ in ()).throw(AssertionError("computed despite the refusal")))
    assert G.main(["--write", "--only", "run3_mock", "--dir", str(tmp_path)]) == 2
    assert (tmp_path / "run3_mock.json").read_text() == "old"


def test_write_into_new_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "compute", lambda name: ({"x": 1.0}, 0.0))
    d = tmp_path / "new_store"
    assert G.main(["--write", "--only", "run3_mock", "--dir", str(d)]) == 0
    assert (d / "run3_mock.json").exists() and (d / "run3_mock.sha256").exists()
