"""Train the best model on all training engines and score it on NASA's test set.

Run with:  python -m src.evaluate   (after python -m src.train)
Writes the 'test' part of results/metrics.json, the figures in results/figures/
and the results table inside README.md.
"""
import json

import matplotlib

matplotlib.use("Agg")  # save figures without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src import config
from src.data import add_rul, load_raw, load_test_truth
from src.features import build_features, last_cycle_rows
from src.metrics import nasa_score, rmse
from src.models import get_models
from src.pipeline import prepare_train


def plot_sensor_trends(sensors):
    """How a few sensors drift as engines approach failure (x-axis: cycles left)."""
    train = add_rul(load_raw("train"), cap=None)
    show = sensors[:4]
    fig, axes = plt.subplots(len(show), 1, figsize=(8, 2.2 * len(show)), sharex=True)
    for ax, s in zip(axes, show):
        for unit in (1, 2, 3):
            e = train[train["unit"] == unit]
            ax.plot(e["rul"], e[s], lw=1, label=f"engine {unit}")
        ax.set_ylabel(s)
    axes[0].invert_xaxis()  # shared x-axis: invert once so failure (0) is on the right
    axes[0].legend(fontsize=8)
    axes[-1].set_xlabel("True remaining cycles (failure at 0)")
    fig.suptitle("Sensor readings drift as engines wear out")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "sensor_trends.png", dpi=120)
    plt.close(fig)


def plot_pred_vs_true(y_true, y_pred):
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(y_true, y_pred, s=18, alpha=0.7)
    lim = [0, max(y_true.max(), y_pred.max()) + 5]
    ax.plot(lim, lim, "k--", lw=1, label="perfect prediction")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("True RUL (cycles)")
    ax.set_ylabel("Predicted RUL (cycles)")
    ax.set_title("Test engines: predicted vs true RUL")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "pred_vs_true.png", dpi=120)
    plt.close(fig)


def plot_error_vs_true(y_true, y_pred):
    err = y_pred - y_true
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(y_true, err, s=18, alpha=0.7)
    ax.axhline(0, color="k", lw=1)
    ax.set_xlabel("True RUL (cycles)")
    ax.set_ylabel("Error (predicted - true)")
    ax.set_title("Errors are smaller close to failure")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "error_vs_true.png", dpi=120)
    plt.close(fig)


def plot_importance(model, X, y):
    """Permutation importance: how much RMSE gets worse when one feature is shuffled."""
    sample = X.sample(n=min(4000, len(X)), random_state=config.SEED)
    r = permutation_importance(
        model, sample, y.loc[sample.index], n_repeats=5, random_state=config.SEED,
        scoring="neg_root_mean_squared_error",
    )
    imp = pd.Series(r.importances_mean, index=X.columns).sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(7, 5))
    imp.plot.barh(ax=ax)
    ax.set_xlabel("Increase in RMSE when shuffled (cycles)")
    ax.set_title("Top 15 features")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "feature_importance.png", dpi=120)
    plt.close(fig)
    return imp.sort_values(ascending=False).round(2).to_dict()


def write_readme_table(metrics):
    """Replace the block between the RESULTS markers in README.md with real numbers."""
    rows = ["| Model | CV RMSE (cycles) |", "|---|---|"]
    for name, r in metrics["cv"].items():
        rows.append(f"| {name} | {r['cv_rmse_mean']:.2f} ± {r['cv_rmse_std']:.2f} |")
    t = metrics["test"]
    rows += [
        "",
        f"**Final test ({metrics['best_model']}, 100 unseen engines):**",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| RMSE vs true RUL | {t['rmse']:.2f} cycles |",
        f"| RMSE vs true RUL capped at {metrics['rul_cap']} | {t['rmse_capped_truth']:.2f} cycles |",
        f"| NASA score (lower is better) | {t['nasa_score']:.0f} |",
        f"| Mean error (predicted - true) | {t['mean_error']:+.2f} cycles |",
    ]
    table = "\n".join(rows)
    readme = config.ROOT / "README.md"
    text = readme.read_text()
    start, end = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
    if start in text and end in text:
        before, rest = text.split(start, 1)
        _, after = rest.split(end, 1)
        readme.write_text(f"{before}{start}\n{table}\n{end}{after}")


def main():
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = config.RESULTS_DIR / "metrics.json"
    if not path.exists():
        raise SystemExit("Run `python -m src.train` first.")
    metrics = json.loads(path.read_text())
    best = metrics["best_model"]

    # 1. Fit the best model on ALL training engines.
    feats, cols, sensors = prepare_train()
    model = get_models()[best].fit(feats[cols], feats["rul"])

    # 2. Build the same features for the test engines (their histories stop before failure)
    #    and predict at each engine's last recorded cycle.
    test = build_features(load_raw("test"), sensors)
    last = last_cycle_rows(test)
    y_pred = pd.Series(np.clip(model.predict(last[cols]), 0, None), index=last.index)
    y_true = load_test_truth().loc[y_pred.index]

    metrics["test"] = {
        "model": best,
        "n_engines": int(len(y_true)),
        "rmse": round(rmse(y_true, y_pred), 2),
        "rmse_capped_truth": round(rmse(y_true.clip(upper=config.RUL_CAP), y_pred), 2),
        "nasa_score": round(nasa_score(y_true, y_pred), 1),
        "mean_error": round(float((y_pred - y_true).mean()), 2),
    }
    print(json.dumps(metrics["test"], indent=2))

    # 3. Figures.
    plot_sensor_trends(sensors)
    plot_pred_vs_true(y_true, y_pred)
    plot_error_vs_true(y_true, y_pred)
    metrics["top_features"] = plot_importance(model, feats[cols], feats["rul"])

    pd.DataFrame({"true_rul": y_true, "predicted_rul": y_pred.round(1)}).to_csv(
        config.RESULTS_DIR / "test_predictions.csv"
    )
    path.write_text(json.dumps(metrics, indent=2))
    write_readme_table(metrics)
    print(f"Saved metrics, predictions and figures in {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
