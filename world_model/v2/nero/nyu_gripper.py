"""Moved to world_model.v2.robots.nero_arm.nyu_gripper."""
import importlib, runpy, sys
if __name__ == "__main__":
    runpy.run_module("world_model.v2.robots.nero_arm.nyu_gripper", run_name="__main__", alter_sys=True)
else:
    sys.modules[__name__] = importlib.import_module("world_model.v2.robots.nero_arm.nyu_gripper")
