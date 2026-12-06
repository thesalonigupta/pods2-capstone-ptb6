"""Shared configuration: paths, seed, CV settings."""
from pathlib import Path

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"
N_SPLITS = 5          # CV folds shared by every model within a question
for p in (RESULTS, FIGS):
    p.mkdir(parents=True, exist_ok=True)

import os, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("PYTHONWARNINGS", "ignore")  # silences joblib worker warnings
