"""Shared steps used by both training and evaluation."""
from src import config
from src.data import add_rul, load_raw
from src.features import build_features, feature_columns, useful_sensors


def prepare_train():
    """Load training data, add the capped RUL target and build features.

    Returns (features DataFrame, list of feature column names, kept sensors).
    """
    train = add_rul(load_raw("train"), cap=config.RUL_CAP)
    sensors = useful_sensors(train)
    feats = build_features(train, sensors)
    return feats, feature_columns(sensors), sensors
