"""Loading the raw NASA files and building the Remaining Useful Life target."""
import pandas as pd

from src import config


def load_raw(kind: str, subset: str = config.SUBSET) -> pd.DataFrame:
    """Load train_FD001.txt or test_FD001.txt into a DataFrame.

    The files have no header and end each line with spaces, so we split on any
    whitespace (sep=r"\\s+") and name the 26 columns ourselves.
    """
    path = config.RAW_DIR / f"{kind}_{subset}.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the NASA C-MAPSS data (see data/README.md) "
            "and put the .txt files in data/raw/."
        )
    return pd.read_csv(path, sep=r"\s+", header=None, names=config.COLUMNS)


def load_test_truth(subset: str = config.SUBSET) -> pd.Series:
    """True RUL for each test engine at its last recorded cycle (one value per engine)."""
    path = config.RAW_DIR / f"RUL_{subset}.txt"
    truth = pd.read_csv(path, sep=r"\s+", header=None, names=["rul"])["rul"]
    truth.index = range(1, len(truth) + 1)  # engine numbers start at 1
    truth.index.name = "unit"
    return truth


def add_rul(df: pd.DataFrame, cap: int | None = config.RUL_CAP) -> pd.DataFrame:
    """Add the target column 'rul' to training data.

    Every training engine runs until it fails, so at each row:
        RUL = (last cycle of this engine) - (current cycle)
    The last row of each engine therefore has RUL = 0.
    If cap is set, RUL is clipped so it never goes above the cap.
    """
    out = df.copy()
    last_cycle = out.groupby("unit")["cycle"].transform("max")
    out["rul"] = last_cycle - out["cycle"]
    if cap is not None:
        out["rul"] = out["rul"].clip(upper=cap)
    return out
