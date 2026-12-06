"""
Project wide constants and paths.

All notebooks import these so that thresholds, horizons and folder locations
are defined in exactly one place.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# Project root = two levels up from this file (src/bgforecast/config.py)
# ---------------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = ROOT_DIR / "Ohio Data"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures"
MODELS_DIR = ROOT_DIR / "models"

# Output folders are created on import, so a fresh clone runs without manual setup.
# "Ohio Data" is not created: it must contain the (licensed) data set.
for _dir in (PROCESSED_DIR, RESULTS_DIR, FIGURES_DIR, MODELS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Sampling and prediction horizons
# The processed Ohio files are on a regular 5-minute grid
# ---------------------------------------------------------------------------

SAMPLE_MIN = 5

# Prediction horizon in minutes -> number of 5-minute steps
HORIZONS = {30: 6, 60: 12, 120: 24}
MAX_HORIZON = max(HORIZONS.values())

# Longest history that any experiment uses (3 h). Windows are always built
# with this length so every model is evaluated on exactly the same samples;
# models that need a shorter history just take the last L steps.
MAX_HISTORY = 36

# ---------------------------------------------------------------------------
# Glycaemic event definitions (project description, section 3.2)
# ---------------------------------------------------------------------------
HYPO_THR = 70.0     # hypoglycaemia: glucose < 70 mg/dL
HYPER_THR = 180.0   # hyperglycaemia: glucose > 180 mg/dL
# ">= 15 minutes" = 3 consecutive 5-minute CGM readings beyond the threshold
MIN_EVENT_STEPS = 3

# ---------------------------------------------------------------------------
# Subject-wise split (12 subjects, stratified by cohort 2018 / 2020)
# Fixed here so that every notebook uses the identical split.
# It is drawn with a seeded RNG in 02_preprocessing.ipynb.
# ---------------------------------------------------------------------------
SEED = 42
