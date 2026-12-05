"""Moved: the spec is world_model.v2.core.worlds.contents, the MuJoCo builder is world_model.v2.backends.scenes.contents (this path is that builder module)."""
import importlib, sys; sys.modules[__name__] = importlib.import_module("world_model.v2.backends.scenes.contents")
