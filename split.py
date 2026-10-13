from collections.abc import Iterator

import numpy as np
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

from config import N_SPLITS


def iter_splits(
    protein_ids: np.ndarray,
    pair_ids: np.ndarray,
    n_splits: int = N_SPLITS,
) -> Iterator[tuple[np.ndarray, np.ndarray, str]]:
    """Yield (train_idx, test_idx, name).

    With >=2 proteins: leave-one-protein-out (train on one protein, test on another).
    With a single protein: GroupKFold over pair_id so rows of the same pair
    (shared by positive and negative fragments) never leak across folds.
    """
    protein_ids = np.asarray(protein_ids)
    pair_ids = np.asarray(pair_ids)
    proteins = np.unique(protein_ids)

    if len(proteins) >= 2:
        splitter = LeaveOneGroupOut()
        for train_idx, test_idx in splitter.split(protein_ids, groups=protein_ids):
            held_out = sorted(set(protein_ids[test_idx]))
            yield train_idx, test_idx, f"test:{'+'.join(held_out)}"
        return

    n_splits = max(2, min(n_splits, len(np.unique(pair_ids))))
    splitter = GroupKFold(n_splits=n_splits)
    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(protein_ids, groups=pair_ids)
    ):
        yield train_idx, test_idx, f"fold{fold}:groupkfold:{proteins[0]}"
