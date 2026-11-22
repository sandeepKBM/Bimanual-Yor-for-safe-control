"""Start-support binding check (USER 2026-11-22, option "Both").

The sim `counter` fields come from the entity bound to the sim geom `counter`. The checker refuses with a binding error when no
entity (or more than one) is bound to `counter`, or when the start_support role sits on a different entity. Run 3b w01-w09 is the
case of the second kind: start_support on the big table (bound to `pan_table`), the crate on the pad bound to `counter`.
"""
import pytest

from world_model.v2.adapters import geom_world as GW
from world_model.v2.stack import geometry as G

TASK = "box_bookcase"
PAD = dict(cx=0.33, cy=-0.22, cz=0.79, sx=0.40, sy=0.30, sz=0.06, yaw=0.0)
TABLE = dict(cx=0.30, cy=-0.10, cz=0.734, sx=0.65, sy=0.93, sz=0.06, yaw=0.0)


def _gs(pad_roles=(), table_roles=None, pad=True):
    """crate on the pad, the bookcase floor as goal; optionally a big table (another support)."""
    g = G.GeometrySet()
    spec = {"crate": ("object", ("carried",), dict(cx=0.40, cy=-0.20, cz=0.915, sx=0.20, sy=0.30, sz=0.15, yaw=0.0)),
            "bookcase_l1_floor": ("support", ("goal_support",), dict(cx=-0.50, cy=0.20, cz=0.80, sx=0.30, sy=0.80, sz=0.02, yaw=0.1)),
            "bookcase_mid": ("obstacle", (), dict(cx=-0.50, cy=0.20, cz=1.10, sx=0.30, sy=0.80, sz=0.02, yaw=0.1))}
    if pad:
        spec["counter"] = ("support", tuple(pad_roles), PAD)
    if table_roles is not None:
        spec["big_table"] = ("support", tuple(table_roles), TABLE)
    for name, (kind, roles, vals) in spec.items():
        g.add_entity(name, kind, roles)
        for f, v in vals.items():
            g.add_reading(name, f, G.Reading("measure_box", v, 0.0, "sampled", "test fixture", 10))
    return g


@pytest.fixture(scope="module")
def base_world():
    from world_model.v2.adapters import contents_specs as CS
    return CS.build_world(TASK)


def _gw(base_world, gs, **entity_geom):
    return GW.GeomWorld(gs, TASK, base_world, entity_geom=dict(entity_geom))


def test_role_on_the_pad_passes(base_world):
    gw = _gw(base_world, _gs(pad_roles=("start_support",), table_roles=()), counter="counter", big_table="pan_table")
    assert GW.counter_entity(gw) == "counter"
    w = GW.point_world(gw)
    assert w.counter_centre == pytest.approx((PAD["cx"], PAD["cy"], PAD["cz"]))
    assert w.counter_half == pytest.approx((PAD["sx"] / 2, PAD["sy"] / 2, PAD["sz"] / 2))


def test_role_on_the_table_refuses_run3b_w01_case(base_world):
    gw = _gw(base_world, _gs(pad_roles=(), table_roles=("start_support",)), counter="counter", big_table="pan_table")
    with pytest.raises(GW.BindingMismatch) as ei:
        GW.counter_entity(gw)
    e = ei.value
    assert isinstance(e, G.GeometryMissing)
    assert e.entity == "big_table" and e.bound_geom == "pan_table" and e.expected_geom == "counter"
    assert list(e.counter_entities) == ["counter"]
    assert "big_table" in str(e) and "counter" in str(e)
    for f in (GW.point_world, GW.supports_bounds):            # every counter-field path refuses, none falls back to the table
        with pytest.raises(GW.BindingMismatch):
            f(gw)


def test_nothing_bound_to_counter_refuses(base_world):
    gw = _gw(base_world, _gs(pad=False, table_roles=("start_support",)), big_table="pan_table")
    with pytest.raises(GW.BindingMismatch) as ei:
        GW.counter_entity(gw)
    assert list(ei.value.counter_entities) == []


def test_two_entities_bound_to_counter_refuse(base_world):
    gw = _gw(base_world, _gs(pad_roles=("start_support",), table_roles=()), counter="counter", big_table="counter")
    with pytest.raises(GW.BindingMismatch) as ei:
        GW.counter_entity(gw)
    assert sorted(ei.value.counter_entities) == ["big_table", "counter"]


def test_renamed_support_bound_to_counter_passes(base_world):
    gs = _gs(pad=False, table_roles=("start_support",))
    gw = _gw(base_world, gs, big_table="counter")
    assert GW.counter_entity(gw) == "big_table"
    assert GW.point_world(gw).counter_centre == pytest.approx((TABLE["cx"], TABLE["cy"], TABLE["cz"]))


def test_no_role_uses_the_entity_bound_to_counter(base_world):
    gw = _gw(base_world, _gs(pad_roles=(), table_roles=()), counter="counter", big_table="pan_table")
    assert GW.counter_entity(gw) == "counter"


def test_rejection_prompt_names_entities_not_sim_geoms():
    from world_model.v2.stack.proposer import prompt as PR
    item = GW.BindingMismatch("x", entity="counter", bound_geom="pan_table_top", counter_entities=["gray_block"]).refusal_item()
    txt = PR.geo_rejection_prompt("binding", [item], prompt="P", reply="R")      # the Run 3b w01 case
    assert "'counter'" in txt and "gray_block" in txt and "start_support" in txt
    assert "pan_table_top" not in txt                         # sim geom names stay hidden from the model (USER 11-20)
