"""core/card.py -- the one card parser: read a measured-card JSON file.  No paths, defaults or caching here: each caller keeps its own."""
import json
from pathlib import Path


def read_card(path) -> dict:
    """json of the file at `path` (as given).  Raises OSError when it cannot be read and ValueError (JSONDecodeError) when it is not JSON."""
    return json.loads(Path(path).read_text())


def usable_commands(card: dict) -> tuple:
    """the commands of an acceleration card (core/results.BASE_ACCEL_CARD form) whose entry is usable (the card's PREREG pass rule), sorted; () for no entries."""
    c = (card or {}).get("commands") or {}
    return tuple(sorted(float(x) for x, e in c.items() if isinstance(e, dict) and e.get("usable") is True))
