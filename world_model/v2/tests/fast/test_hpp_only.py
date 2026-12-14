"""tests/fast/test_hpp_only.py -- USER 2026-12-09 "HPP only" (steps H1.2-H1.6, task 1): the planner choice of a run.  No HPP env, no sim."""
import pytest

from world_model.v2.backends.carry import carry as CR
from world_model.v2.core import registry as RG
from world_model.v2.core import tasks as TK
from world_model.v2.core import task_load as TL
from world_model.v2.core.config import config, override


def test_default_is_hpp_and_old_planners_name_the_commit():
    assert config().planner == "hpp" and CR.resolve_planner() == "hpp" and CR.carry_planner() == "hpp"
    for old in ("closed_chain", "scripted"):
        with pytest.raises(ValueError, match=r"HPP is the only carry planner.*3815f52"):
            CR.resolve_planner(old)
        with pytest.raises(ValueError, match="3815f52"):
            CR.carry_planner(old)
    with pytest.raises(ValueError, match="planner must be one of"):
        CR.resolve_planner("nope")


def test_config_asking_for_an_old_planner_is_refused_when_resolved():
    with override(planner="closed_chain"):
        with pytest.raises(ValueError, match="3815f52"):
            CR.resolve_planner()


def test_only_hpp_is_registered():
    assert set(RG.RETIRED_PLANNERS) == {"closed_chain", "scripted", "approach"} and set(RG.PLANNERS) == {"hpp"}
    assert RG.RUN_PLANNERS == ("hpp",) and CR.PLANNERS == ("hpp",) and CR.CARRY_PLANNERS == ("hpp",)
    for old in RG.RETIRED_PLANNERS:
        with pytest.raises(ValueError, match="3815f52"):
            RG.planner_module(old)


def test_every_task_lists_hpp_only():
    assert TK.TASKS
    for n, td in TK.TASKS.items():
        if td.backend == "carry":
            assert td.planners == ("hpp",), (n, td.planners)


def test_yaml_planner_list_is_validated(tmp_path):
    import shutil
    import yaml
    shutil.copy(TL.ENVS_DIR / "carry_defaults.yaml", tmp_path / "carry_defaults.yaml")
    for bad, msg in ((["closed_chain"], "3815f52"), (["hpp", "scripted"], "3815f52"), (["nope"], "unknown planner")):
        (tmp_path / "t").mkdir(exist_ok=True)
        (tmp_path / "t" / "task.yaml").write_text(yaml.safe_dump(dict(extends="carry_defaults", kind="box", planners=bad)))
        with pytest.raises(ValueError, match=msg):
            TL.load_tasks(tmp_path)
    (tmp_path / "t" / "task.yaml").write_text(yaml.safe_dump(dict(extends="carry_defaults", kind="box", planners=["hpp"])))
    assert TL.load_tasks(tmp_path)["t"].planners == ("hpp",)
