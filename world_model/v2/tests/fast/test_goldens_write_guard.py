"""runs/goldens.py --write never overwrites a store: a folder that already holds a smoke's JSON is refused before anything is computed.

  test_write_refuses_existing_store   <dir>/base_route.json exists -> --write --only base_route exits 2, compute is not called, the file is unchanged
  test_write_into_new_folder          an empty folder -> --write writes <smoke>.json and <smoke>.sha256, exit 0
"""
from world_model.v2.runs import goldens as G


def test_write_refuses_existing_store(tmp_path, monkeypatch):
    (tmp_path / "base_route.json").write_text("old")
    monkeypatch.setattr(G, "compute", lambda name: (_ for _ in ()).throw(AssertionError("computed despite the refusal")))
    assert G.main(["--write", "--only", "base_route", "--dir", str(tmp_path)]) == 2
    assert (tmp_path / "base_route.json").read_text() == "old"


def test_write_into_new_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "compute", lambda name: ({"x": 1.0}, 0.0))
    d = tmp_path / "new_store"
    assert G.main(["--write", "--only", "base_route", "--dir", str(d)]) == 0
    assert (d / "base_route.json").exists() and (d / "base_route.sha256").exists()
