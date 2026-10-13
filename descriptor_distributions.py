from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from category_summary import category
from config import AGG_MODES, OUTPUT_DIR, PROTEIN_COL, TARGET_COL
from features import build_features
from io_data import discover_proteins, load_protein

OUT_DIR = OUTPUT_DIR / "distributions"
QUANTILES = [0.10, 0.25, 0.50, 0.75, 0.90]


def bh_fdr(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg critical q-values for a vector of p-values."""
    valid = np.isfinite(p)
    q = np.full_like(p, np.nan, dtype=float)
    pv = p[valid]
    n = pv.size
    order = np.argsort(pv)
    ranked = pv[order]
    q[order] = np.minimum.accumulate(ranked * n / np.arange(1, n + 1))
    return np.clip(q, 0.0, 1.0)


def association_rows(features: pd.DataFrame, y: np.ndarray) -> list[dict]:
    rows = []
    for col in features.columns:
        v = features[col].to_numpy(dtype=float)
        mask = ~np.isnan(v)
        if mask.sum() < 2 or np.unique(v[mask]).size < 2:
            rows.append(
                {
                    "feature": col,
                    "direction": 0,
                    "class0_mean": np.nanmean(v[mask & (y == 0)]),
                    "class1_mean": np.nanmean(v[mask & (y == 1)]),
                    "point_biserial_r": 0.0,
                    "spearman_r": 0.0,
                    "auc": 0.5,
                    "p": 1.0,
                }
            )
            continue
        vv = v[mask]
        yy = y[mask]
        n1 = int(yy.sum())
        n0 = int(len(yy) - n1)
        pb = stats.pointbiserialr(vv, yy)
        rho = stats.spearmanr(vv, yy)
        u = stats.mannwhitneyu(vv[yy == 1], vv[yy == 0], alternative="two-sided")
        auc = float(u.statistic) / (n1 * n0)
        rows.append(
            {
                "feature": col,
                "direction": int(np.nanmean(vv[yy == 1]) > np.nanmean(vv[yy == 0])),
                "class0_mean": np.nanmean(vv[yy == 0]),
                "class1_mean": np.nanmean(vv[yy == 1]),
                "point_biserial_r": float(pb.statistic),
                "spearman_r": float(rho.statistic),
                "auc": auc,
                "p": float(u.pvalue),
            }
        )
    return rows


def build_mode_features(protein: str, mode: str) -> pd.DataFrame:
    df = load_protein(protein)
    X, names = build_features(df, mode)
    out = pd.DataFrame(X, columns=names)
    out[TARGET_COL] = df[TARGET_COL].to_numpy(dtype=int)
    return out


def distribution_rows(features: pd.DataFrame, y: np.ndarray) -> list[dict]:
    rows = []
    for col in features.columns:
        v = features[col].to_numpy(dtype=float)
        for cls, label in ((1, "class1"), (0, "class0")):
            sel = v[y == cls]
            sel = sel[~np.isnan(sel)]
            if sel.size == 0 or np.allclose(sel, sel[0]):
                qs = [np.nan] * len(QUANTILES)
            else:
                qs = np.quantile(sel, QUANTILES).tolist()
            rows.append(
                {
                    "feature": col,
                    "class": label,
                    "n": sel.size,
                    "mean": sel.mean() if sel.size else np.nan,
                    "sd": sel.std(ddof=1) if sel.size > 1 else np.nan,
                    "min": sel.min() if sel.size else np.nan,
                    "q10": qs[0],
                    "q25": qs[1],
                    "median": qs[2],
                    "q75": qs[3],
                    "q90": qs[4],
                    "max": sel.max() if sel.size else np.nan,
                }
            )
    return rows


def summarize_mode(mode: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    proteins = discover_proteins()
    assoc_recs = []
    dist_recs = []
    per_feature = {}
    for protein in proteins:
        ft = build_mode_features(protein, mode)
        y = ft[TARGET_COL].to_numpy(dtype=int)
        feats = ft.drop(columns=TARGET_COL)
        for row in association_rows(feats, y):
            assoc_recs.append({"protein": protein, **row})
        for row in distribution_rows(feats, y):
            dist_recs.append({"protein": protein, **row})
        per_feature[protein] = ft

    pooled = pd.concat(
        [ft.assign(**{PROTEIN_COL: protein}) for protein, ft in per_feature.items()],
        ignore_index=True,
    )
    pooled_y = pooled[TARGET_COL].to_numpy(dtype=int)
    pooled_feats = pooled.drop(columns=[TARGET_COL, PROTEIN_COL])
    assoc_recs += [{"protein": "pooled", **row} for row in association_rows(pooled_feats, pooled_y)]
    dist_recs += [{"protein": "pooled", **row} for row in distribution_rows(pooled_feats, pooled_y)]

    assoc = pd.DataFrame(assoc_recs)
    assoc["q"] = bh_fdr(assoc["p"].to_numpy())
    assoc = assoc.sort_values(["protein", "point_biserial_r"], ascending=[True, False]).reset_index(drop=True)
    dist = pd.DataFrame(dist_recs).reset_index(drop=True)
    return assoc, dist, pooled


def category_rollup(assoc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cat, g in assoc.groupby(assoc["feature"].map(category)):
        pooled = g[g["protein"] == "pooled"]
        per_prot = g[g["protein"] != "pooled"]
        signif = per_prot[per_prot["q"] < 0.05]
        top = pooled.reindex(pooled["point_biserial_r"].abs().sort_values(ascending=False).index).iloc[0]
        rows.append(
            {
                "category": cat,
                "n_desc": g["feature"].nunique(),
                "abs_r_mean_pooled": pooled["point_biserial_r"].abs().mean(),
                "abs_rho_mean_pooled": pooled["spearman_r"].abs().mean(),
                "frac_signif_pooled": (pooled["q"] < 0.05).mean(),
                "frac_proteins_with_signif": signif["protein"].nunique() / per_prot["protein"].nunique(),
                "top_desc": top["feature"],
                "top_desc_abs_r": abs(top["point_biserial_r"]),
            }
        )
    return pd.DataFrame(rows).sort_values("abs_r_mean_pooled", ascending=False).reset_index(drop=True)


def _md_table(table: pd.DataFrame, float_cols: list[str]) -> str:
    t = table.astype(object)
    for c in float_cols:
        if c in t:
            t[c] = table[c].map(lambda v: f"{v:.3f}")
    header = "| " + " | ".join(t.columns) + " |"
    sep = "|" + "|".join(["---"] * len(t.columns)) + "|"
    body = t.apply(lambda r: "| " + " | ".join(map(str, r)) + " |", axis=1)
    return "\n".join([header, sep] + body.tolist())


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summaries = []
    for mode in AGG_MODES:
        assoc, dist, pooled = summarize_mode(mode)
        assoc.to_csv(OUT_DIR / f"association_{mode}.csv", index=False)
        dist.to_csv(OUT_DIR / f"distributions_{mode}.csv", index=False)
        rollup = category_rollup(assoc)
        rollup.to_csv(OUT_DIR / f"category_rollup_{mode}.csv", index=False)
        summaries.append((mode, assoc, rollup))
        print(f"  [{mode}] {len(assoc)} association rows | {len(dist)} distribution rows")

    with open(OUT_DIR / "summary.md", "w") as fh:
        fh.write("# Model-free descriptor distribution analysis\n\n")
        fh.write(
            "Pair-level features (mean = shared level, absdiff = within-pair difference) "
            "compared between relevant (class 1) and irrelevant (class 0) pairs via "
            "point-biserial rho (linear), Spearman rho (rank) and Mann-Whitney AUC. "
            "q = BH-FDR across all tests in the per-mode table.\n\n"
        )
        for mode, assoc, rollup in summaries:
            pooled = assoc[assoc["protein"] == "pooled"].sort_values(
                "point_biserial_r", key=abs, ascending=False
            )
            cols = ["feature", "point_biserial_r", "spearman_r", "auc", "q"]
            fh.write(f"## {mode}\n\n### Top +/- descriptors (pooled, by |point-biserial r|)\n\n")
            fh.write(_md_table(pooled[cols].head(10), ["point_biserial_r", "spearman_r", "auc", "q"]) + "\n\n")
            fh.write("### Top + descriptors\n\n")
            fh.write(_md_table(pooled[pooled["direction"] == 1][cols].head(5), ["point_biserial_r", "spearman_r", "auc", "q"]) + "\n\n")
            fh.write("### Top - descriptors\n\n")
            fh.write(_md_table(pooled[pooled["direction"] == 0][cols].head(5), ["point_biserial_r", "spearman_r", "auc", "q"]) + "\n\n")
            fh.write("### Category rollup (pooled rows)\n\n")
            rc = rollup[["category", "n_desc", "abs_r_mean_pooled", "frac_signif_pooled", "top_desc"]]
            fh.write(_md_table(rc, ["abs_r_mean_pooled"]) + "\n\n")
    print(f"Saved distribution tables to {OUT_DIR}")


if __name__ == "__main__":
    main()