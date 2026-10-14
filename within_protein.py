import json
from pathlib import Path

import numpy as np
import pandas as pd

import explain
import features
import io_data
import model
import similarity
from config import (
    AGG_MODES,
    FRAGMENT_A_COL,
    FRAGMENT_B_COL,
    OUTPUT_DIR,
    PROTEIN_COL,
    TARGET_COL,
)

METRIC_COLS = ["auroc", "auprc", "f1", "balanced_accuracy", "accuracy"]
RESULTS_DIR = OUTPUT_DIR / "within_protein"


def _overlap_clusters(df: pd.DataFrame, train_idx, test_idx, clusters) -> int:
    a = df[FRAGMENT_A_COL].map(clusters).to_numpy()
    b = df[FRAGMENT_B_COL].map(clusters).to_numpy()
    train_clusters = set(a[train_idx]) | set(b[train_idx])
    test_clusters = set(a[test_idx]) | set(b[test_idx])
    return len(train_clusters & test_clusters)


def _write_analysis(folder: Path, record: dict, importance: pd.DataFrame) -> None:
    lines = [
        f"protein: {record['protein']}",
        f"mode:    {record['mode']}",
        "",
        f"train n={record['n_train']} (pos={record['train_positives']})",
        f"test  n={record['n_test']} (pos={record['test_positives']})"
        f"  dropped={record['n_dropped']}",
        f"fragment clusters: total={record['n_clusters']}"
        f" test={record['n_test_clusters']} overlap={record['overlap_clusters']}",
        "",
        f"AUROC={record['auroc']:.4f}  AUPRC={record['auprc']:.4f}",
        f"F1={record['f1']:.4f}  balanced_accuracy={record['balanced_accuracy']:.4f}"
        f"  accuracy={record['accuracy']:.4f}",
        f"tn={record['tn']} fp={record['fp']} fn={record['fn']} tp={record['tp']}",
        "",
        "Top-15 features by mean|SHAP|:",
    ]
    for i, row in importance.head(15).iterrows():
        lines.append(f"  {i + 1:>2}. {row['feature']} ({row['mean_abs_shap']:.5f})")
    (folder / "analysis.txt").write_text("\n".join(lines) + "\n")


def run(df: pd.DataFrame, mode: str) -> list[dict]:
    rows = []
    for protein, group in df.groupby(PROTEIN_COL):
        group = group.reset_index(drop=True)
        split = similarity.fragment_disjoint_split(group)
        train_idx, test_idx = split["train_idx"], split["test_idx"]

        X, feature_names = features.build_features(group, mode)
        y = group[TARGET_COL].to_numpy()

        clf = model.train_xgb(X[train_idx], y[train_idx])
        metrics = model.evaluate(clf, X[test_idx], y[test_idx])
        metrics.pop("proba")

        folder = RESULTS_DIR / mode / protein
        folder.mkdir(parents=True, exist_ok=True)

        record = {
            "mode": mode,
            "protein": protein,
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "n_dropped": int(len(split["dropped_idx"])),
            "train_positives": int((y[train_idx] == 1).sum()),
            "test_positives": int((y[test_idx] == 1).sum()),
            "n_clusters": int(split["n_clusters"]),
            "n_test_clusters": int(split["n_test_clusters"]),
            "overlap_clusters": _overlap_clusters(
                group, train_idx, test_idx, split["cluster_ids"]
            ),
            **metrics,
        }
        (folder / "metrics.json").write_text(json.dumps(record, indent=2))

        importance = explain.explain_model(clf, X[test_idx], feature_names, folder)
        importance.head(30).to_csv(folder / "top30_shap.csv", index=False)
        _write_analysis(folder, record, importance)

        rows.append(record)
        print(
            f"  [{mode}] {protein} AUROC={record['auroc']:.4f}"
            f" AUPRC={record['auprc']:.4f}",
            flush=True,
        )
    return rows


def _cluster_stats(df: pd.DataFrame) -> pd.DataFrame:
    stats = []
    for protein, group in df.groupby(PROTEIN_COL):
        group = group.reset_index(drop=True)
        split = similarity.fragment_disjoint_split(group)
        n = len(group)
        stats.append(
            {
                "protein": protein,
                "n_rows": n,
                "unique_fragments": len(split["cluster_ids"]),
                "n_clusters": split["n_clusters"],
                "n_test_clusters": split["n_test_clusters"],
                "n_train": len(split["train_idx"]),
                "n_test": len(split["test_idx"]),
                "n_dropped": len(split["dropped_idx"]),
                "test_fraction": len(split["test_idx"]) / n,
                "train_fraction": len(split["train_idx"]) / n,
                "dropped_fraction": len(split["dropped_idx"]) / n,
            }
        )
    return pd.DataFrame(stats)


def _comparison(results: pd.DataFrame) -> pd.DataFrame:
    cross_path = OUTPUT_DIR / "cross_protein" / "summary.csv"
    if not cross_path.exists():
        return pd.DataFrame()
    cross = pd.read_csv(cross_path)
    cross = cross[cross["test_protein"] != "rest"]
    reference = (
        cross.groupby(["mode", "test_protein"])["auroc"]
        .mean()
        .reset_index()
        .rename(columns={"test_protein": "protein", "auroc": "cross_protein_auroc"})
    )
    return results.merge(reference, on=["mode", "protein"], how="left")


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = io_data.load_all()
    print(f"Loaded {len(df)} pairs | proteins={sorted(df[PROTEIN_COL].unique())}")

    all_rows = []
    for mode in AGG_MODES:
        all_rows.extend(run(df, mode))

    results = pd.DataFrame(all_rows)
    results = results[
        [
            "mode", "protein", "n_train", "n_test", "n_dropped",
            "train_positives", "test_positives", "n_clusters",
            "n_test_clusters", "overlap_clusters",
        ] + METRIC_COLS
    ]
    results.to_csv(RESULTS_DIR / "summary.csv", index=False)
    _cluster_stats(df).to_csv(RESULTS_DIR / "cluster_stats.csv", index=False)

    comparison = _comparison(results)
    if not comparison.empty:
        comparison.to_csv(RESULTS_DIR / "comparison.csv", index=False)

    pivot = results.pivot_table(index="protein", columns="mode", values="auroc")
    print("\nAUROC (fragment-disjoint 80/20) by protein x mode:")
    print(pivot.round(3).to_string())
    print(f"\nSaved results under {RESULTS_DIR}")


if __name__ == "__main__":
    main()
