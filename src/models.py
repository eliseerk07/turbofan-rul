"""The models we compare. All are scikit-learn, so they share fit/predict."""
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

from src import config


def get_models() -> dict:
    """Return fresh, unfitted models, from simplest to most flexible.

    The scaler sits inside each pipeline, so during cross-validation it is fitted
    on the training folds only. Tree models don't need scaling, but keeping the
    same pipeline shape makes the comparison fair and simple.
    """
    return {
        "Baseline (mean RUL)": DummyRegressor(strategy="mean"),
        "Ridge regression": make_pipeline(MinMaxScaler(), Ridge(alpha=1.0)),
        "Random forest": make_pipeline(
            MinMaxScaler(),
            RandomForestRegressor(
                n_estimators=200, min_samples_leaf=5, max_features=0.33, n_jobs=-1, random_state=config.SEED
            ),
        ),
        "Gradient boosting": make_pipeline(
            MinMaxScaler(),
            HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=config.SEED),
        ),
    }
