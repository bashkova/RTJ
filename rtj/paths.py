"""Checkout-relative paths shared by readers, experiments and reports.

Importing this module never changes the working directory or writes to disk.
User-supplied CLI paths are resolved relative to the caller as usual.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SINGLE_DATA = ROOT / "data" / "single"
SWARM_DATA = ROOT / "data" / "swarm"

RESULTS = ROOT / "results"
LOCAL_RESULTS = RESULTS / "local"
SEARCH_RESULTS = RESULTS / "search"
EPDE_RESULTS = RESULTS / "epde"
SIM_RESULTS = RESULTS / "simulation"
VIZ_RESULTS = RESULTS / "viz"
FIELD_RESULTS = RESULTS / "fields"
FIELD_RUNS = FIELD_RESULTS / "runs"
FIELD_COMBOS = FIELD_RESULTS / "combos"
FIELD_CACHE = FIELD_RESULTS / "cache"
