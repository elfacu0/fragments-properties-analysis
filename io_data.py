from pathlib import Path

import pandas as pd

from config import (
    DATA_DIR,
    FRAGMENT_A_COL,
    FRAGMENT_B_COL,
    NEGATIVE_FILENAME,
    PAIR_COL,
    POSITIVE_FILENAME,
    PROTEIN_COL,
    TARGET_COL,
)

KEEP_COLS = [PAIR_COL, PROTEIN_COL, FRAGMENT_A_COL, FRAGMENT_B_COL]


def discover_proteins(data_dir: Path = DATA_DIR) -> list[str]:
    data_dir = Path(data_dir)
    proteins = []
    for folder in sorted(data_dir.iterdir()):
        if not folder.is_dir():
            continue
        if (folder / POSITIVE_FILENAME).exists() and (folder / NEGATIVE_FILENAME).exists():
            proteins.append(folder.name)
    return proteins


def load_protein(protein: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    folder = Path(data_dir) / protein
    frames = []
    for filename, relevant in ((POSITIVE_FILENAME, 1), (NEGATIVE_FILENAME, 0)):
        path = folder / filename
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        df = df[KEEP_COLS].copy()
        df[PROTEIN_COL] = protein
        df[TARGET_COL] = relevant
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=KEEP_COLS + [TARGET_COL])
    return pd.concat(frames, ignore_index=True)


def load_all(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    proteins = discover_proteins(data_dir)
    if not proteins:
        raise FileNotFoundError(f"No protein folders found under {data_dir}")
    df = pd.concat([load_protein(p, data_dir) for p in proteins], ignore_index=True)
    df = df.dropna(subset=[FRAGMENT_A_COL, FRAGMENT_B_COL]).reset_index(drop=True)
    return df


if __name__ == "__main__":
    data = load_all()
    print(f"rows={len(data)} proteins={sorted(data[PROTEIN_COL].unique())}")
    print(data[TARGET_COL].value_counts().to_dict())
