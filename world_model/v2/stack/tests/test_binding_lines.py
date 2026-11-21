"""_binding_lines renders the binder's refusal items (USER 11-20 whitelist: entity names, kind word, photo ids, role word, integer pixel boxes)."""
import re

from world_model.v2.stack.proposer import prompt as PR

# item dicts exactly as built in world_model/v2/adapters/geom_bind.py bind_from_views (L166, L175, L183-188, L192)
AMBIG = dict(kind="ambiguous", entities=["pan_a", "pan_b"], photos=["room_left", "room_right"])
SPLIT = dict(kind="split", entity="shelf", n_objects=7)
ROLE = dict(kind="role_entity", entity="box1", role="carried", why="the carried entity must be exactly one object, the crate")
UNCOV = dict(kind="uncovered", photo="room_left", box=[10, 20, 110, 220])


def _lines(*items):
    return PR._binding_lines(list(items))


def test_no_none_and_whitelist():
    for it in (AMBIG, SPLIT, ROLE, UNCOV, dict(kind="weird", entities=["x"], photos=["p"]), dict(kind="weird")):
        for ln in _lines(it):
            assert "None" not in ln, ln
            assert "must be exactly one object" not in ln and "crate" not in ln
            assert "7" not in ln


def test_ambiguous_lists_all():
    (ln,) = _lines(AMBIG)
    for w in ("pan_a", "pan_b", "room_left", "room_right"):
        assert w in ln


def test_role_entity():
    (ln,) = _lines(ROLE)
    assert "box1" in ln and "carried" in ln and "role_entity" in ln


def test_split_and_uncovered():
    (ln,) = _lines(SPLIT)
    assert "shelf" in ln and not re.search(r"\d", ln)
    (ln,) = _lines(UNCOV)
    assert "room_left" in ln and "[10, 20, 110, 220]" in ln


def test_unknown_kind_names_entities():
    (ln,) = _lines(dict(kind="weird", entities=["x", "y"], photos=["p1"]))
    assert "'x'" in ln and "'y'" in ln and "p1" in ln
