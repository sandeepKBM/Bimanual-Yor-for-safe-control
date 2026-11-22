"""The old path of the base smoke, for saved scripts under nero/results/: the episode is envs/table_behind/base_episode.py, the world
list envs/table_behind/worlds.py, the CLI runs/base_smoke.py (`python -m world_model.v2.runs.base_smoke`)."""
from world_model.v2.envs.table_behind.base_episode import *  # noqa: F401,F403
from world_model.v2.envs.table_behind.base_episode import LEVELS, DT  # noqa: F401
from world_model.v2.envs.table_behind.worlds import _contents_kg, behind_world, heaviest_seed, task_world  # noqa: F401
