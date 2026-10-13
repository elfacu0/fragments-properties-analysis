from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import AGG_MODES, PROTEIN_COL, TARGET_COL
from descriptor_distributions import OUT_DIR, summarize_mode

PROTEIN_CSV_COL = "protein"
TOP_K = 12
N_TOP_TABLE = 20


def top_pooled(assoc: pd.DataFrame, k: int) -> pd.DataFrame:
    pooled = assoc[assoc[PROTEIN_CSV_COL] == "pooled"].copy()
    pooled["abs_r"] = pooled["point_biserial_r"].abs()
    return pooled.sort_values("abs_r", ascending=False).head(k)


def ecdf_pipeline(mode: str, assoc: pd.DataFrame) -> Path:
    _, _, pooled = summarize_mode(mode)
    y = pooled[TARGET_COL].to_numpy(dtype=int)
    x = pooled.drop(columns=[PROTEIN_COL, TARGET_COL])

    top = top_pooled(assoc, TOP_K)
    probs = np.linspace(0.0, 1.0, 500)
    nrows, ncols = 3, 4
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.1 * ncols, 2.6 * nrows))

    for ax, (_, row) in zip(axes.ravel(), top.iterrows()):
        vals = x[row["feature"]].to_numpy(dtype=float)
        for cls, color, label in ((1, "#d62728", "relevant"), (0, "#1f77b4", "irrelevant")):
            sel = np.sort(vals[y == cls])
            sel = sel[~np.isnan(sel)]
            if sel.size:
                ax.step(np.quantile(sel, probs), probs, where="post", color=color, lw=1.1, label=label)
        ax.set_title(row["feature"], fontsize=8)
        ax.annotate(
            f"r={row['point_biserial_r']:.3f}  AUC={row['auc']:.3f}",
            xy=(0.02, 0.88),
            xycoords="axes fraction",
            fontsize=7,
            va="top",
        )
        ax.tick_params(labelsize=6)
    axes[0, 0].legend(fontsize=7, frameon=False, loc="lower right")
    for ax in axes[-1, :]:
        ax.set_xlabel("descriptor value", fontsize=7)
    for ax in axes[:, 0]:
        ax.set_ylabel("cumulative fraction", fontsize=7)
    fig.suptitle(f"Pooled class ECDFs — top {TOP_K} by |point-biserial r| ({mode})", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = OUT_DIR / f"ecdf_{mode}_top{TOP_K}.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def _med_label(vals: np.ndarray) -> str:
    if not np.isfinite(vals[0]):
        return "n/a"
    return f"{vals[0]:.3g} ({vals[1]:.3g}–{vals[2]:.3g})"


def _sign_flips(feature: str, assoc: pd.DataFrame, pooled: pd.DataFrame) -> str:
    pool_sign = np.sign(pooled.loc[pooled["feature"] == feature, "point_biserial_r"].iloc[0])
    per_prot = assoc[assoc[PROTEIN_CSV_COL] != "pooled"]
    sub = per_prot[per_prot["feature"] == feature]["point_biserial_r"]
    flips = [int(np.sign(v) != pool_sign) for v in sub if np.isfinite(v) and v != 0]
    return f"{sum(flips)}/{len(flips)}" if flips else "0/0"


def write_top_table(mode: str, assoc: pd.DataFrame) -> None:
    dist = pd.read_csv(OUT_DIR / f"distributions_{mode}.csv")
    dist = dist[dist[PROTEIN_CSV_COL] == "pooled"]
    med = dist.pivot(index="feature", columns="class", values=["median", "q25", "q75"])
    med.columns = med.columns.map("_".join)
    pooled = assoc[assoc[PROTEIN_CSV_COL] == "pooled"]
    pooled["abs_r"] = pooled["point_biserial_r"].abs()

    pooled_rows = []
    for _, r in pooled.sort_values("abs_r", ascending=False).head(N_TOP_TABLE).iterrows():
        row0 = med.loc[r["feature"], ["median_class0", "q25_class0", "q75_class0"]].to_numpy()
        row1 = med.loc[r["feature"], ["median_class1", "q25_class1", "q75_class1"]].to_numpy()
        pooled_rows.append(
            {
                "feature": r["feature"],
                "dir": "+" if r["direction"] else "−",
                "class0": _med_label(row0),
                "class1": _med_label(row1),
                "point_biserial_r": r["point_biserial_r"],
                "spearman_r": r["spearman_r"],
                "auc": r["auc"],
                "q": r["q"],
                "sign_flips": _sign_flips(r["feature"], assoc, pooled),
            }
        )
    table = pd.DataFrame(pooled_rows)
    out = OUT_DIR / f"top_descriptors_{mode}.md"
    with open(out, "w") as fh:
        fh.write(f"# Top descriptors by |point-biserial r| — pooled ({mode})\n\n")
        fh.write(
            "Median (q25–q75) per class; dir +/- = relevant pairs higher/lower; "
            "sign_flips = proteins (of 5) whose r disagrees with pooled sign.\n\n"
        )
        fh.write(_md_table(table) + "\n")


def _md_table(table: pd.DataFrame) -> str:
    t = table.astype(object)
    for c in ("point_biserial_r", "spearman_r", "auc", "q"):
        t[c] = table[c].map(lambda v: f"{v:.3f}")
    header = "| " + " | ".join(t.columns) + " |"
    sep = "|" + "|".join(["---"] * len(t.columns)) + "|"
    body = t.apply(lambda row: "| " + " | ".join(map(str, row)) + " |", axis=1)
    return "\n".join([header, sep] + body.tolist())


def main() -> None:
    for mode in AGG_MODES:
        assoc = pd.read_csv(OUT_DIR / f"association_{mode}.csv")
        write_top_table(mode, assoc)
        print(f"  [{mode}] top_descriptors_{mode}.md")
        if mode != "both":
            print(f"  [{mode}] {ecdf_pipeline(mode, assoc).name}")
    print(f"Saved ECDF grids + top-descriptor tables to {OUT_DIR}")


if __name__ == "__main__":
    main()