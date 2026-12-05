from world_model.v2.tests.fast import dated_paths as dp


def test_no_new_dated_paths():
    new, _ = dp.check()
    assert not new, ("dated result paths (results/...YYYY-MM-DD) must go through the core/results.py registry "
                     "(USER 11-22 plan). (file, text, count, baseline):\n" + "\n".join(map(str, new)))


def test_no_stale_dated_baseline():
    _, stale = dp.check()
    assert not stale, ("dated_paths_baseline.json lists hits that are gone; rerun `python -m "
                       "world_model.v2.tests.fast.dated_paths --write-baseline` (the baseline may only shrink). "
                       "(file, text, baseline, now):\n" + "\n".join(map(str, stale)))
