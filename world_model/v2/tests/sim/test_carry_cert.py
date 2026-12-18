"""tests for backends/carry/carry_cert.py: fixed per-cell seeds."""
from world_model.v2.backends.carry import carry_cert as CC


def test_cell_seed_depends_only_on_task_cell_index():
    a = CC.cell_seed("pot", (2.0, 2.5), 3)
    assert a == CC.cell_seed("pot", (2.0, 2.5), 3)
    assert len({CC.cell_seed("pot", (2.0, 2.5), i) for i in range(20)}) == 20
    assert a != CC.cell_seed("pot", (2.5, 3.0), 3) and a != CC.cell_seed("box_stand", (2.0, 2.5), 3)
