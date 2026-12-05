"""runs/carry/behind_job.c_admit_max: the probe's stop threshold is computed on the world it is given (the run's own world, the same one its admission
rows use), and on the task's default scene only when none is given."""
from world_model.v2.runs.carry import behind_job as BJ


class _Unhashable:
    __hash__ = None                                # a world dataclass is not hashable either


def _fake_static(seen, limit):
    def f(task, lo, hi, w, wp, com=None):
        seen.append(w)
        return dict(action="refuse" if hi > limit else "two arms")
    return f


def test_cmax_uses_the_given_world(monkeypatch):
    seen, world = [], _Unhashable()
    monkeypatch.setattr(BJ, "_static", _fake_static(seen, 2.0))
    c = BJ.c_admit_max("box_bookcase", wp=None, world=world)
    assert seen and all(w is world for w in seen)
    assert abs(c - 2.0) <= 0.01


def test_cmax_default_world_when_none(monkeypatch):
    seen = []
    monkeypatch.setattr(BJ, "_static", _fake_static(seen, 1.0))
    BJ.c_admit_max("box_bookcase", wp=None)
    assert seen and all(getattr(w, "bookcase", None) for w in seen)
