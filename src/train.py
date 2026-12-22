"""Compare models with 5-fold cross-validation, split by engine.

Run with:  python -m src.train
Writes results/metrics.json (the 'cv' part).
"""
import json
import time

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

from src import config
from src.features import SENSORS
from src.metrics import rmse
from src.models import get_models
from src.pipeline import prepare_train


def engine_folds(df, n_folds: int = config.N_FOLDS):
    """Yield (train_idx, val_idx) so that each engine is in exactly one validation fold.

    Splitting by row instead would put early and late cycles of the SAME engine on
    both sides, and the model would look better than it really is (data leakage).
    """
    return GroupKFold(n_splits=n_folds).split(df, groups=df["unit"])


def main():
    np.random.seed(config.SEED)
    feats, cols, sensors = prepare_train()
    dropped = [s for s in SENSORS if s not in sensors]
    print(f"Training rows: {len(feats)}, engines: {feats['unit'].nunique()}")
    print(f"Kept {len(sensors)} sensors, dropped as flat: {dropped}")
    print(f"Features: {len(cols)}")

    X, y = feats[cols], feats["rul"]
    results = {}
    for name, model in get_models().items():
        start = time.time()
        fold_scores = []
        for tr, va in engine_folds(feats):
            m = clone(model).fit(X.iloc[tr], y.iloc[tr])
            fold_scores.append(rmse(y.iloc[va], m.predict(X.iloc[va])))
        results[name] = {
            "cv_rmse_mean": round(float(np.mean(fold_scores)), 2),
            "cv_rmse_std": round(float(np.std(fold_scores)), 2),
            "fold_rmse": [round(s, 2) for s in fold_scores],
            "seconds": round(time.time() - start, 1),
        }
        print(f"{name:22s} CV RMSE {results[name]['cv_rmse_mean']:6.2f} ± {results[name]['cv_rmse_std']:.2f}")

    best = min(results, key=lambda k: results[k]["cv_rmse_mean"])
    print(f"Best model on CV: {best}")

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "subset": config.SUBSET,
        "rul_cap": config.RUL_CAP,
        "kept_sensors": sensors,
        "dropped_sensors": dropped,
        "n_features": len(cols),
        "cv": results,
        "best_model": best,
    }
    path = config.RESULTS_DIR / "metrics.json"
    if path.exists():  # keep any earlier test results
        old = json.loads(path.read_text())
        old.update(out)
        out = old
    path.write_text(json.dumps(out, indent=2))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
