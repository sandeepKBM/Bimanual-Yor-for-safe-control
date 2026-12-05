"""Moved to world_model.v2.runs.house.grasp.sweep."""
import importlib, runpy, sys
if __name__ == "__main__":
    runpy.run_module("world_model.v2.runs.house.grasp.sweep", run_name="__main__", alter_sys=True)
else:
    sys.modules[__name__] = importlib.import_module("world_model.v2.runs.house.grasp.sweep")
