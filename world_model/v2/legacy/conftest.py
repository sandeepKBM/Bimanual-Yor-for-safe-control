"""legacy/ tests are out of the default collection (`pytest world_model/v2`, `pytest world_model/v2/legacy`).  Run one on purpose:
`python -m pytest world_model/v2/legacy/tests/test_X.py -p no:cacheprovider` (a file named on the command line is still collected)."""
collect_ignore_glob = ["tests/*"]
