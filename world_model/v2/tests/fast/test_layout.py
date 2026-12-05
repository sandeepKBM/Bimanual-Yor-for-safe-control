from world_model.v2.tests.fast import layout_check as lc


def test_no_new_files_outside_layout():
    new, _ = lc.check()
    assert not new, ("files outside the target layout (layout_rules.json):\n"
                     + "\n".join(f"  {f}  -> {lc.hint_for(f)}" for f in new))


def test_no_stale_baseline():
    _, stale = lc.check()
    assert not stale, ("baseline lists files that no longer exist; rerun `python -m world_model.v2.tests.fast.layout_check "
                       "--write-baseline` (the baseline may only shrink):\n" + "\n".join(stale))
