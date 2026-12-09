"""RenderLink.reload keeps at most two saved model files on disk (no render process is started).  SIMULATION ONLY."""
import os

from world_model.v2.backends.house.teleop.web import render_proc as RP


class _Pipe:
    def __init__(self):
        self.sent = []

    def send(self, msg):
        self.sent.append(msg)


def test_reload_removes_the_file_two_reloads_back(tmp_path, monkeypatch):
    link = RP.RenderLink.__new__(RP.RenderLink)
    link.lay = {"size": 1}
    link.ctrl_p = _Pipe()
    n = [0]

    def save(_m):
        n[0] += 1
        p = tmp_path / f"m{n[0]}.mjb"
        p.write_bytes(b"x")
        return str(p)

    monkeypatch.setattr(RP, "layout", lambda m: {"size": 1})
    link._save = save
    link.path = save(None)                                   # the file the child started with
    for _ in range(5):
        link.reload(None)
    left = sorted(os.listdir(tmp_path))
    assert left == ["m5.mjb", "m6.mjb"], left                # the current file and the one the child may still be loading
    assert [m[1] for m in link.ctrl_p.sent] == [str(tmp_path / f"m{k}.mjb") for k in range(2, 7)]


def test_pin_mmap_threshold_reports_glibc_result():
    from world_model.v2.runs.house.teleop.web import server as S
    assert S.pin_mmap_threshold() in (True, False)            # True on glibc Linux; never raises
