import json
from pathlib import Path

import numpy as np
import pandas as pd

import explain
import features
import io_data
import model
from config import AGG_MODES, OUTPUT_DIR, PROTEIN_COL, TARGET_COL

METRIC_COLS = ["auroc", "auprc", "f1", "balanced_accuracy", "accuracy"]
RESULTS_DIR = OUTPUT_DIR / "cross_protein"


def _write_analysis(folder: Path, metrics: dict, importance: pd.DataFrame) -> None:
    lines = [
        f"trained_protein: {metrics['trained_protein']}",
        f"test_protein:    {metrics['test_protein']}",
        f"mode:            {metrics['mode']}",
        "",
        f"n={metrics['n']} positives={metrics['positives']}",
        f"AUROC={metrics['auroc']:.4f}  AUPRC={metrics['auprc']:.4f}",
        f"F1={metrics['f1']:.4f}  balanced_accuracy={metrics['balanced_accuracy']:.4f}"
        f"  accuracy={metrics['accuracy']:.4f}",
        f"tn={metrics['tn']} fp={metrics['fp']} fn={metrics['fn']} tp={metrics['tp']}",
        "",
        "Top-15 features by mean|SHAP|:",
    ]
    for i, row in importance.head(15).iterrows():
        lines.append(f"  {i + 1:>2}. {row['feature']} ({row['mean_abs_shap']:.5f})")
    (folder / "analysis.txt").write_text("\n".join(lines) + "\n")


def _evaluate_target(
    clf, X, y, mask, mode, train_protein, test_protein, feature_names, folder
) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    metrics = model.evaluate(clf, X[mask], y[mask])
    metrics.pop("proba")
    record = {
        "mode": mode,
        "trained_protein": train_protein,
        "test_protein": test_protein,
        **metrics,
    }
    (folder / "metrics.json").write_text(json.dumps(record, indent=2))

    importance = explain.explain_model(
        clf, X[mask], feature_names, folder, top_dependence=3, max_rows=2000
    )
    importance.head(30).to_csv(folder / "top30_shap.csv", index=False)
    _write_analysis(folder, record, importance)
    return record


def run(df: pd.DataFrame, mode: str) -> list[dict]:
    X, feature_names = features.build_features(df, mode)
    y = df[TARGET_COL].to_numpy()
    proteins = df[PROTEIN_COL].to_numpy()
    others = sorted(np.unique(proteins))

    rows = []
    for train_protein in others:
        train_mask = proteins == train_protein
        rest_mask = ~train_mask
        clf = model.train_xgb(X[train_mask], y[train_mask])

        train_dir = RESULTS_DIR / mode / f"train_{train_protein}"
        targets = [(q, proteins == q) for q in others if q != train_protein]
        targets.append(("rest", rest_mask))
        for test_protein, mask in targets:
            folder = train_dir / f"test_{test_protein}"
            rows.append(
                _evaluate_target(
                    clf, X, y, mask, mode, train_protein, test_protein,
                    feature_names, folder,
                )
            )
            print(f"  [{mode}] train={train_protein} test={test_protein}", flush=True)
    return rows


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = io_data.load_all()
    print(f"Loaded {len(df)} pairs | proteins={sorted(df[PROTEIN_COL].unique())}")

    all_rows = []
    for mode in AGG_MODES:
        rows = run(df, mode)
        all_rows.extend(rows)

    results = pd.DataFrame(all_rows)
    results = results[
        ["mode", "trained_protein", "test_protein", "n", "positives"] + METRIC_COLS
    ]
    results.to_csv(RESULTS_DIR / "summary.csv", index=False)

    rest = results[results.test_protein == "rest"]
    pivot = rest.pivot_table(index="trained_protein", columns="mode", values="auroc")
    print("\nAUROC (test=rest) by trained_protein x mode:")
    print(pivot.round(3).to_string())
    print(f"\nSaved per-pair folders under {RESULTS_DIR}")


if __name__ == "__main__":
    main()
