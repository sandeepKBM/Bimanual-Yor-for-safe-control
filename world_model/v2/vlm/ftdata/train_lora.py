"""Moved to world_model.v2.runs.data.vlm.ftdata.train_lora."""
import importlib, runpy, sys
if __name__ == "__main__":
    runpy.run_module("world_model.v2.runs.data.vlm.ftdata.train_lora", run_name="__main__", alter_sys=True)
else:
    sys.modules[__name__] = importlib.import_module("world_model.v2.runs.data.vlm.ftdata.train_lora")
