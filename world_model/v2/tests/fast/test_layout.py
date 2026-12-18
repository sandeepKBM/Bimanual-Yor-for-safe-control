from world_model.v2.tests.fast import layout_check as lc


def test_no_new_files_outside_layout():
    new, _ = lc.check()
    assert not new, ("files outside the target layout (layout_rules.json):\n"
                     + "\n".join(f"  {f}  -> {lc.hint_for(f)}" for f in new))


def test_no_new_short_lived_docs():
    new, _ = lc.short_lived_check()
    assert not new, ("short-lived files in docs/status/ (layout_rules.json short_lived_docs): "
                     + lc.rules()["short_lived_docs"]["hint"] + "\n" + "\n".join(f"  {f}" for f in new))


def test_short_lived_baseline_not_stale():
    _, stale = lc.short_lived_check()
    assert not stale, ("short_lived_docs.baseline in layout_rules.json lists files that no longer exist; remove them "
                       "(the baseline may only shrink):\n" + "\n".join(stale))


def test_short_lived_names():
    assert lc.is_short_lived("docs/status/2026-12-16_handoff_auto.md")
    assert lc.is_short_lived("docs/status/goals_2026-12-16.md")
    assert not lc.is_short_lived("docs/status/STATUS.md")
    assert not lc.is_short_lived("docs/status/literature_notes.md")
    assert not lc.is_short_lived("docs/design/goals_2026-12-16.md")


def test_no_stale_baseline():
    _, stale = lc.check()
    assert not stale, ("baseline lists files that no longer exist; rerun `python -m world_model.v2.tests.fast.layout_check "
                       "--write-baseline` (the baseline may only shrink):\n" + "\n".join(stale))
