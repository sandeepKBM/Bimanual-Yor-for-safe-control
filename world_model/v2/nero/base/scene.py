"""Moved: the spec is world_model.v2.core.worlds.base_scene, the MuJoCo builder is world_model.v2.backends.scenes.base_scene (this path is that builder module)."""
import importlib, sys; sys.modules[__name__] = importlib.import_module("world_model.v2.backends.scenes.base_scene")
