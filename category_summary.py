from pathlib import Path

import pandas as pd
from config import OUTPUT_DIR

RESULTS_DIR = OUTPUT_DIR / "cross_protein"
OUT_DIR = OUTPUT_DIR / "category_summary"
MODES = ["absdiff", "mean", "both"]


ESTATE_INDICES = {"MaxEStateIndex", "MinEStateIndex", "MaxAbsEStateIndex", "MinAbsEStateIndex"}
TOPOLOGY = {"BertzCT", "Ipc", "AvgIpc", "BalabanJ", "Phi"}
LIPOPHILICITY = {"MolLogP", "MolMR", "SPS"}
SIZE = {"MolWt", "HeavyAtomMolWt", "ExactMolWt", "HeavyAtomCount", "LabuteASA"}
HBOND_BASE = (
    "NumHDonors", "NumHAcceptors", "NumRotatable", "NumAmide", "NumSpiro",
    "NumBridgehead", "NumValenceElectrons", "NumRadicalElectrons",
    "NumAtomStereo", "NumUnspecified", "NHOHCount", "NOCount",
)
RING_BASE = ("NumAromatic", "NumAliphatic", "NumSaturated", "NumHetero", "RingCount")


def category(feature: str) -> str:
    base = feature.split("_", 1)[1] if feature.startswith(("absdiff_", "mean_")) else feature
    if base.startswith(("VSA_EState", "EState")) or base in ESTATE_INDICES:
        return "EState (electrotopological)"
    if base.startswith("PEOE_VSA"):
        return "PEOE-VSA (partial charge x surface)"
    if base.startswith("SMR_VSA"):
        return "SMR-VSA (polarizability x surface)"
    if base.startswith("SlogP_VSA"):
        return "SlogP-VSA (lipophilicity x surface)"
    if base.startswith("BCUT2D"):
        return "BCUT2D (graph eigenvalue descriptors)"
    if base.startswith("FpDensityMorgan"):
        return "Morgan fingerprint density"
    if base.startswith(("Kappa", "HallKierAlpha")):
        return "Kappa (shape/topology)"
    if base.startswith("Chi"):
        return "Chi (connectivity)"
    if base.startswith("fr_"):
        return "Functional-group/ring flags (fr_*)"
    if base.startswith(RING_BASE):
        return "Ring content counts"
    if base.startswith(HBOND_BASE):
        return "H-bond/rotatable/atom counts"
    if "PartialCharge" in base:
        return "Partial charges"
    if base in TOPOLOGY:
        return "Topological complexity (Bertz/Ipc/Balaban/Phi)"
    if base in LIPOPHILICITY:
        return "Lipophilicity (LogP/MR)"
    if base == "FractionCSP3":
        return "Saturation (FractionCSP3)"
    if base == "TPSA":
        return "Polarity (TPSA)"
    if base in SIZE:
        return "Size (MW/heavy atoms)"
    if base == "qed":
        return "Drug-likeness (qed)"
    raise ValueError(f"unmapped descriptor {feature!r}")


def shap_files(mode: str) -> list[Path]:
    return sorted(p for p in (RESULTS_DIR / mode).glob("train_*/test_*/shap_importance.csv"))


def summarize_mode(mode: str) -> pd.DataFrame:
    files = shap_files(mode)
    recs = []
    for fp in files:
        df = pd.read_csv(fp)
        total = df["mean_abs_shap"].sum()
        for rank, (feature, score) in enumerate(
            zip(df["feature"], df["mean_abs_shap"]), start=1
        ):
            recs.append(
                {
                    "run": fp.parts[-3] + "/" + fp.parts[-2],
                    "category": category(feature),
                    "feature": feature,
                    "rank": rank,
                    "prop": score / total,
                }
            )
    d = pd.DataFrame(recs)
    n_runs = len(files)

    rows = []
    for cat, g in d.groupby("category"):
        n_desc = g["feature"].nunique()
        n10 = g.loc[g["rank"] <= 10, "feature"].nunique()
        n25 = g.loc[g["rank"] <= 25, "feature"].nunique()
        slots10 = (g["rank"] <= 10).sum() / n_runs / 10 * 100
        slots25 = (g["rank"] <= 25).sum() / n_runs / 25 * 100
        weight = g["prop"].sum() / n_runs * 100
        rec25 = g.loc[g["rank"] <= 25, "run"].nunique() if n25 > 0 else 0
        rows.append(
            {
                "mode": mode,
                "category": cat,
                "n_desc_total": n_desc,
                "n_desc_top10_union": n10,
                "n_desc_top25_union": n25,
                "pct_top10_slots": slots10,
                "pct_top25_slots": slots25,
                "mean_weight_pct": weight,
                "mean_per_desc_weight_pct": weight / n_desc,
                f"runs_with_top25": rec25,
            }
        )

    return pd.DataFrame(rows).sort_values("mean_weight_pct", ascending=False).reset_index(drop=True)


VSA_BINS = {"PEOE_VSA": 14, "SlogP_VSA": 12, "SMR_VSA": 10, "EState_VSA": 11, "VSA_EState": 10}
BCUT2D_KEYS = ("MWHI", "MWLOW", "CHGHI", "CHGLO", "LOGPHI", "LOGPLOW", "MRHI", "MRLOW")


def bin_members(reps: list[str]) -> pd.DataFrame:
    rows = []
    for fam, n in VSA_BINS.items():
        for b in range(1, n + 1):
            for rep in reps:
                rows.append(
                    {
                        "family": fam,
                        "bin": b,
                        "representation": rep,
                        "descriptor": f"{rep}_{fam}{b}",
                    }
                )
    for key in BCUT2D_KEYS:
        for rep in reps:
            rows.append(
                {
                    "family": "BCUT2D (HI/LO extremes)",
                    "bin": None,
                    "representation": rep,
                    "descriptor": f"{rep}_BCUT2D_{key}",
                }
            )
    return pd.DataFrame(rows)


def summarize_bin_ranking(mode: str) -> pd.DataFrame:
    reps = ["mean", "absdiff"] if mode == "both" else [mode]
    files = shap_files(mode)
    recs = []
    for fp in files:
        df = pd.read_csv(fp)
        total = df["mean_abs_shap"].sum()
        for feature, score in zip(df["feature"], df["mean_abs_shap"]):
            rep = "absdiff" if feature.startswith("absdiff_") else "mean"
            recs.append({"representation": rep, "descriptor": feature, "prop": score / total})
    d = pd.DataFrame(recs)
    w = (
        d.groupby(["representation", "descriptor"])["prop"].mean().mul(100)
        .rename("weight_pct").reset_index()
    )
    table = bin_members(reps).merge(w, how="left", on=["representation", "descriptor"]).fillna({"weight_pct": 0.0})
    table["mode"] = mode
    table = table.sort_values(["family", "representation", "weight_pct"], ascending=[True, True, False])
    table["rank_in_family"] = table.groupby(["family", "representation"]).cumcount().add(1)
    return table[["mode", "family", "bin", "representation", "descriptor", "weight_pct", "rank_in_family"]]


def _md_table(summary: pd.DataFrame) -> str:
    float_cols = summary.select_dtypes(include="float").columns
    table = summary.astype(object)
    for c in float_cols:
        table[c] = summary[c].map(lambda v: f"{v:.2f}")
    header = "| " + " | ".join(table.columns) + " |"
    sep = "|" + "|".join(["---"] * len(table.columns)) + "|"
    body = table.apply(lambda r: "| " + " | ".join(map(str, r)) + " |", axis=1)
    return "\n".join([header, sep] + body.tolist())


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    combined = []
    for mode in MODES:
        summary = summarize_mode(mode)
        summary.to_csv(OUT_DIR / f"{mode}.csv", index=False)
        with open(OUT_DIR / f"{mode}.md", "w") as fh:
            fh.write(f"# Category summary — {mode}\n\n")
            fh.write(
                f"Based on SHAP importance across {len(shap_files(mode))} train->test runs. "
                "mean_weight_pct = mean within-run proportional SHAP share; "
                "mean_per_desc_weight_pct = that share divided by the number of the category's descriptors; "
                "runs_with_top25 = number of runs where the category has >=1 descriptor in the top-25.\n\n"
            )
            fh.write(_md_table(summary) + "\n")
        combined.append(summary)
        print(f"  [{mode}] saved")

    pd.concat(combined, ignore_index=True).to_csv(OUT_DIR / "all_modes.csv", index=False)
    for mode in MODES:
        summarize_bin_ranking(mode).to_csv(OUT_DIR / f"bin_ranking_{mode}.csv", index=False)
    print(f"Saved category tables to {OUT_DIR}")


if __name__ == "__main__":
    main()