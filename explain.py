from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


def _shap_matrix(explainer: shap.TreeExplainer, X: np.ndarray) -> np.ndarray:
    values = explainer.shap_values(X)
    if isinstance(values, list):
        values = values[1] if len(values) > 1 else values[0]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, -1]
    return values


def compute_shap(clf, X: np.ndarray) -> np.ndarray:
    """SHAP values for the positive class, shape (n_samples, n_features)."""
    return _shap_matrix(shap.TreeExplainer(clf), np.asarray(X))


def explain_model(
    clf,
    X: np.ndarray,
    feature_names: list[str],
    out_dir: str | Path,
    max_display: int = 25,
    top_dependence: int = 4,
    max_rows: int = 3000,
) -> pd.DataFrame:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    explainer = shap.TreeExplainer(clf)
    values = _shap_matrix(explainer, X)

    importance = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "mean_abs_shap": np.abs(values).mean(axis=0),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    importance.to_csv(out_dir / "shap_importance.csv", index=False)

    rng = np.random.default_rng(0)
    if len(X) > max_rows:
        idx = rng.choice(len(X), size=max_rows, replace=False)
    else:
        idx = np.arange(len(X))
    X_plot = X[idx]
    values_plot = values[idx]

    plt.figure()
    shap.summary_plot(
        values_plot, X_plot, feature_names=feature_names,
        plot_type="bar", max_display=max_display, show=False,
    )
    plt.tight_layout()
    plt.savefig(out_dir / "shap_bar.png", dpi=150)
    plt.close()

    plt.figure()
    shap.summary_plot(
        values_plot, X_plot, feature_names=feature_names,
        max_display=max_display, show=False,
    )
    plt.tight_layout()
    plt.savefig(out_dir / "shap_beeswarm.png", dpi=150)
    plt.close()

    for feature in importance["feature"].head(top_dependence):
        col = feature_names.index(feature)
        plt.figure()
        shap.dependence_plot(
            col, values_plot, X_plot, feature_names=feature_names, show=False
        )
        plt.tight_layout()
        safe = feature.replace("/", "_")
        plt.savefig(out_dir / f"shap_dependence_{safe}.png", dpi=150)
        plt.close()

    return importance
