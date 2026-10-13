from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
DESCRIPTOR_CATALOG = BASE_DIR / "RDKIT_DESCRIPTORS.txt"

POSITIVE_FILENAME = "positive_relevant_fragments.parquet"
NEGATIVE_FILENAME = "negative_relevant_fragments.parquet"

FRAGMENT_A_COL = "fragment_smiles_a"
FRAGMENT_B_COL = "fragment_smiles_b"
PROTEIN_COL = "protein_id"
PAIR_COL = "pair_id"
TARGET_COL = "relevant"

AGG_MODES = ["absdiff", "mean", "both"]

SEED = 42
N_SPLITS = 5

XGB_PARAMS = {
    "n_estimators": 400,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "reg_lambda": 1.0,
    "tree_method": "hist",
    "eval_metric": "logloss",
    "random_state": SEED,
    "n_jobs": 4,
}
