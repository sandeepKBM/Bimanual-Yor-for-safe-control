"""Package alias: an old package path resolves to the same module objects as the new path."""
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys

_ALIASES: dict = {}


class _AliasLoader(importlib.abc.Loader):
    """Hands back the real module; the module keeps its own spec."""

    def __init__(self, real):
        self.real = real
        self._spec = None

    def create_module(self, spec):
        mod = importlib.import_module(self.real)
        self._spec = getattr(mod, "__spec__", None)
        return mod

    def exec_module(self, module):
        # the import machinery stamps the alias spec on the module; put the real one back
        if self._spec is not None:
            module.__spec__ = self._spec


class _AliasFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        for old in sorted(_ALIASES, key=len, reverse=True):
            if not fullname.startswith(old + "."):
                continue
            real = _ALIASES[old] + fullname[len(old):]
            try:
                real_spec = importlib.util.find_spec(real)
            except (ImportError, ValueError):
                return None
            if real_spec is None:
                return None
            return importlib.machinery.ModuleSpec(
                fullname, _AliasLoader(real),
                is_package=real_spec.submodule_search_locations is not None)
        return None


_FINDER = _AliasFinder()


def alias_package(old, new):
    """Make package `old` and every `old.<sub>` the same module objects as `new` and `new.<sub>`."""
    _ALIASES[old] = new
    if _FINDER not in sys.meta_path:
        sys.meta_path.insert(0, _FINDER)
    mod = importlib.import_module(new)
    sys.modules[old] = mod
    return mod
