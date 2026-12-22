"""Checks that protect the parts that are easy to get silently wrong."""
import numpy as np
import pandas as pd
import pytest

from src import config
from src.data import add_rul, load_raw, load_test_truth
from src.features import build_features, useful_sensors
from src.metrics import nasa_score, rmse
from src.train import engine_folds

needs_data = pytest.mark.skipif(
    not (config.RAW_DIR / "train_FD001.txt").exists(), reason="NASA data not downloaded"
)


@needs_data
def test_load_shapes():
    train, test = load_raw("train"), load_raw("test")
    assert train.shape[1] == 26 and test.shape[1] == 26
    assert train["unit"].nunique() == 100
    assert len(load_test_truth()) == test["unit"].nunique()


def toy_engines():
    rows = [{"unit": u, "cycle": c, "s2": float(c), "s3": 1.0} for u in (1, 2) for c in range(1, 201)]
    return pd.DataFrame(rows)


def test_rul_target_and_cap():
    df = add_rul(toy_engines(), cap=None)
    last = df.groupby("unit").tail(1)
    assert (last["rul"] == 0).all()  # every engine fails at its last cycle
    assert df.loc[(df.unit == 1) & (df.cycle == 1), "rul"].item() == 199
    capped = add_rul(toy_engines(), cap=125)
    assert capped["rul"].max() == 125


def test_flat_sensor_dropped():
    df = toy_engines().assign(**{f"s{i}": 0.0 for i in range(1, 22) if i not in (2, 3)})
    assert useful_sensors(df) == ["s2"]  # s3 is constant


def test_rolling_features_do_not_look_ahead():
    """Changing future readings must not change features for earlier cycles."""
    df = toy_engines()
    before = build_features(df, ["s2"])
    changed = df.copy()
    changed.loc[changed.cycle > 100, "s2"] = 999.0
    after = build_features(changed, ["s2"])
    early = before.cycle <= 100
    cols = [c for c in before.columns if c.startswith("s2_")]
    pd.testing.assert_frame_equal(before.loc[early, cols], after.loc[early, cols])


def test_slope_of_straight_line_is_its_gradient():
    feats = build_features(toy_engines(), ["s2"])  # s2 = cycle, so slope = 1
    assert np.allclose(feats.loc[feats.cycle > 1, "s2_slope10"], 1.0)


def test_no_engine_in_both_train_and_validation():
    df = pd.DataFrame({"unit": np.repeat(np.arange(1, 21), 5)})
    for tr, va in engine_folds(df, n_folds=5):
        assert set(df.unit.iloc[tr]).isdisjoint(df.unit.iloc[va])


def test_metrics():
    assert rmse([0, 0], [3, 4]) == pytest.approx(np.sqrt(12.5))
    late, early = nasa_score([50], [60]), nasa_score([50], [40])
    assert late > early > 0  # late predictions cost more
