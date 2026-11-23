"""core/card.py -- the one card parser: read a measured-card JSON file.  No paths, defaults or caching here: each caller keeps its own."""
import json
from pathlib import Path


def read_card(path) -> dict:
    """json of the file at `path` (as given).  Raises OSError when it cannot be read and ValueError (JSONDecodeError) when it is not JSON."""
    return json.loads(Path(path).read_text())
