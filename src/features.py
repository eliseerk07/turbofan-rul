"""Turning raw sensor readings into model inputs.

Every feature here only uses the current and past cycles of the same engine.
That matters: in real life you can't look at tomorrow's sensor readings.
"""
import numpy as np
import pandas as pd

from src import config

SETTINGS = ["op1", "op2", "op3"]
SENSORS = [f"s{i}" for i in range(1, 22)]


def useful_sensors(train: pd.DataFrame, min_std: float = config.MIN_STD) -> list[str]:
    """Return the sensors that actually change on the training set.

    In FD001 the engines all run at one operating condition, so several sensors
    are flat (or flat apart from rounding). A flat column can't tell the model
    anything about wear, so we drop it. The decision is made on training data only.
    """
    stds = train[SENSORS].std()
    return [s for s in SENSORS if stds[s] >= min_std]


def _rolling_slope(group: pd.DataFrame, col: str, window: int) -> pd.Series:
    """Least-squares slope of `col` against cycle over the last `window` rows.

    slope = cov(t, x) / var(t), computed with rolling means so it stays fast and
    only uses past rows. Where var(t) is 0 (the very first row), slope is 0.
    """
    t = group["cycle"].astype(float)
    x = group[col]
    r = lambda s: s.rolling(window, min_periods=1).mean()  # noqa: E731
    cov = r(t * x) - r(t) * r(x)
    var = r(t * t) - r(t) ** 2
    return (cov / var.replace(0, np.nan)).fillna(0.0)


def build_features(df: pd.DataFrame, sensors: list[str]) -> pd.DataFrame:
    """Add rolling mean, rolling std and rolling slope for each kept sensor.

    Computed per engine (groupby 'unit'), so one engine's history never leaks
    into another's. Returns a new DataFrame; the input isn't changed.
    """
    out = df.sort_values(["unit", "cycle"]).copy()
    g = out.groupby("unit", group_keys=False)
    new_cols = {}
    for s in sensors:
        for w in config.WINDOWS:
            new_cols[f"{s}_mean{w}"] = g[s].transform(lambda x, w=w: x.rolling(w, min_periods=1).mean())
            new_cols[f"{s}_std{w}"] = g[s].transform(
                lambda x, w=w: x.rolling(w, min_periods=1).std().fillna(0.0)
            )
        new_cols[f"{s}_slope{config.SLOPE_WINDOW}"] = g.apply(
            lambda grp, s=s: _rolling_slope(grp, s, config.SLOPE_WINDOW)
        )
    return pd.concat([out, pd.DataFrame(new_cols, index=out.index)], axis=1)


def feature_columns(sensors: list[str]) -> list[str]:
    """Names of all model inputs: raw kept sensors, the cycle count and the rolling features."""
    cols = ["cycle"] + list(sensors)
    for s in sensors:
        for w in config.WINDOWS:
            cols += [f"{s}_mean{w}", f"{s}_std{w}"]
        cols.append(f"{s}_slope{config.SLOPE_WINDOW}")
    return cols


def last_cycle_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the last recorded row of each engine (what we predict on for the test set)."""
    return df.sort_values(["unit", "cycle"]).groupby("unit").tail(1).set_index("unit").sort_index()
