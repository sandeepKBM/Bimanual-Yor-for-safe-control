"""Moved: the spec is world_model.v2.core.worlds.pan, the MuJoCo builder is world_model.v2.backends.scenes.pan (this path is that builder module)."""
import importlib
import sys

_m = importlib.import_module("world_model.v2.backends.scenes.pan")
if __name__ == "__main__":
    _m.main()
else:
    sys.modules[__name__] = _m
