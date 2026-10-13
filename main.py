import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import explain
import features
import io_data
import model
import split
from config import (
    AGG_MODES,
    DESCRIPTOR_CATALOG,
    OUTPUT_DIR,
    PAIR_COL,
    PROTEIN_COL,
    TARGET_COL,
)
from descriptors import write_descriptor_catalog

METRIC_COLS = ["auroc", "auprc", "f1", "balanced_accuracy", "accuracy"]


def _run_mode(df: pd.DataFrame, mode: str) -> tuple[list[dict], pd.DataFrame]:
    X, feature_names = features.build_features(df, mode)
    y = df[TARGET_COL].to_numpy()
    protein_ids = df[PROTEIN_COL].to_numpy()
    pair_ids = df[PAIR_COL].to_numpy()

    out_dir = OUTPUT_DIR / mode
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    oof = np.full(len(y), np.nan)
    for train_idx, test_idx, name in split.iter_splits(protein_ids, pair_ids):
        clf = model.train_xgb(X[train_idx], y[train_idx])
        metrics = model.evaluate(clf, X[test_idx], y[test_idx])
        oof[test_idx] = metrics.pop("proba")
        rows.append({"mode": mode, "split": name, **metrics})

    if not np.isnan(oof).any():
        rows.append(
            {
                "mode": mode,
                "split": "oof_all",
                "n": int(len(y)),
                "positives": int((y == 1).sum()),
                "auroc": float(roc_auc_score(y, oof)),
                "auprc": float(average_precision_score(y, oof)),
            }
        )

    clf_full = model.train_xgb(X, y)
    importance = explain.explain_model(clf_full, X, feature_names, out_dir)
    importance.head(30).to_csv(out_dir / "top30_shap.csv", index=False)
    return rows, importance


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_descriptor_catalog(DESCRIPTOR_CATALOG)

    df = io_data.load_all()
    print(
        f"Loaded {len(df)} pairs | proteins={sorted(df[PROTEIN_COL].unique())} "
        f"| relevance={{1:{int((df[TARGET_COL] == 1).sum())}, 0:{int((df[TARGET_COL] == 0).sum())}}}"
    )

    all_rows = []
    top_features = {}
    for mode in AGG_MODES:
        rows, importance = _run_mode(df, mode)
        all_rows.extend(rows)
        top_features[mode] = importance.head(10)["feature"].tolist()
        fold = pd.DataFrame([r for r in rows if r["split"] != "oof_all"])
        print(f"\n[{mode}] per-split mean:")
        print(fold[METRIC_COLS].mean().round(4).to_string())

    results = pd.DataFrame(all_rows)
    results.to_csv(OUTPUT_DIR / "metrics.csv", index=False)
    (OUTPUT_DIR / "top_features.json").write_text(json.dumps(top_features, indent=2))
    print(f"\nSaved metrics to {OUTPUT_DIR / 'metrics.csv'}")


if __name__ == "__main__":
    main()
