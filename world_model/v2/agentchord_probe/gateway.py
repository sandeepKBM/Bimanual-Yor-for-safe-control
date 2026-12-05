"""Moved to world_model.v2.vlm_service.agentchord_probe.gateway."""
import importlib, runpy, sys
if __name__ == "__main__":
    runpy.run_module("world_model.v2.vlm_service.agentchord_probe.gateway", run_name="__main__", alter_sys=True)
else:
    sys.modules[__name__] = importlib.import_module("world_model.v2.vlm_service.agentchord_probe.gateway")
