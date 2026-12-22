"""Project settings in one place, so experiments are easy to change and repeat."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

SUBSET = "FD001"

# Column names for the space-separated NASA files (no header in the files).
COLUMNS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]

# Engines degrade slowly at first, so the true RUL early in life carries little
# signal. Capping the target at 125 cycles is the standard trick in the C-MAPSS
# literature: the model learns "healthy" (125) and then the countdown to failure.
RUL_CAP = 125

# Rolling windows (in cycles) for smoothing noisy sensors and measuring trends.
WINDOWS = (5, 10)
SLOPE_WINDOW = 10

# A sensor is dropped if its standard deviation on the training set is below this.
MIN_STD = 0.01

N_FOLDS = 5
SEED = 42
