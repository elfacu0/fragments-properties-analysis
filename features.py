import numpy as np
import pandas as pd

from config import FRAGMENT_A_COL, FRAGMENT_B_COL
from descriptors import descriptor_names, descriptors_for_smiles

VALID_MODES = ("absdiff", "mean", "both")


def _stack(smiles_list: list[str]) -> np.ndarray:
    return np.vstack([descriptors_for_smiles(s) for s in smiles_list])


def build_features(
    df: pd.DataFrame, mode: str = "absdiff"
) -> tuple[np.ndarray, list[str]]:
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")

    names = list(descriptor_names())
    a = _stack(df[FRAGMENT_A_COL].tolist())
    b = _stack(df[FRAGMENT_B_COL].tolist())

    absdiff = np.abs(a - b)
    mean = (a + b) / 2.0

    if mode == "absdiff":
        return absdiff, [f"absdiff_{n}" for n in names]
    if mode == "mean":
        return mean, [f"mean_{n}" for n in names]
    return (
        np.hstack([absdiff, mean]),
        [f"absdiff_{n}" for n in names] + [f"mean_{n}" for n in names],
    )
