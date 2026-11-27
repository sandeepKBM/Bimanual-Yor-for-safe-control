"""core/results.py -- the registry of dated result paths that code reads (the dated-path guard tests/fast/dated_paths.py exempts this file).  Paths are absolute."""

# MEASURED in sim with runs/end_error_card.py (run --arms loaded --task box_bookcase_v2, aggregate): the loaded keys "loaded:box_bookcase_v2/<level>" of the base end-error card.
# A missing file = no keys (backends/base_route.carry_tracking_margin then answers missing_card for v2).
BASE_END_ERROR_V2_CARD = "/common/users/ss5772/bimanual_data/results/base_end_error_v2_2026-11-24/CARD_end_error.json"

# the restructure golden store runs/goldens.py checks against by default (OSMesa; README.txt there names the commit, and per smoke the cause and ruling of each change).
GOLDEN_STORE = "/common/users/ss5772/bimanual_data/results/restructure_goldens_2026-11-26_route"
