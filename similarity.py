from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from config import FRAGMENT_A_COL, FRAGMENT_B_COL, SEED

MORGAN_RADIUS = 2
MORGAN_NBITS = 2048
MORGAN_TAU = 0.8
TEST_FRACTION = 0.2

_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(
    radius=MORGAN_RADIUS, fpSize=MORGAN_NBITS
)


def _fingerprint(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    return None if mol is None else _GENERATOR.GetFingerprint(mol)


def _find(parent: list[int], x: int) -> int:
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _union(parent: list[int], a: int, b: int) -> None:
    ra, rb = _find(parent, a), _find(parent, b)
    if ra != rb:
        parent[ra] = rb


def fragment_clusters(smiles: list[str], tau: float = MORGAN_TAU) -> dict[str, int]:
    """Group near-identical fragments (Morgan ECFP4 Tanimoto >= tau) via union-find.

    Unparseable SMILES become their own node (matched only by exact string).
    """
    smiles = list(dict.fromkeys(smiles))
    index = {s: i for i, s in enumerate(smiles)}
    fingerprints = [_fingerprint(s) for s in smiles]
    valid = [i for i, fp in enumerate(fingerprints) if fp is not None]

    parent = list(range(len(smiles)))
    for pos, i in enumerate(valid):
        others = valid[pos + 1 :]
        if not others:
            break
        sims = DataStructs.BulkTanimotoSimilarity(
            fingerprints[i], [fingerprints[j] for j in others]
        )
        for offset, sim in enumerate(sims):
            if sim >= tau:
                _union(parent, i, others[offset])

    return {s: _find(parent, index[s]) for s in smiles}


def _cluster_ids(df: pd.DataFrame, clusters: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    a = df[FRAGMENT_A_COL].map(clusters).to_numpy()
    b = df[FRAGMENT_B_COL].map(clusters).to_numpy()
    return a, b


def fragment_disjoint_split(
    df: pd.DataFrame,
    tau: float = MORGAN_TAU,
    test_frac: float = TEST_FRACTION,
    seed: int = SEED,
) -> dict:
    """Split rows so train and test share no fragment cluster.

    Whole fragment clusters are assigned to the test side until the fraction of
    test rows (both fragments in test clusters) reaches test_frac. Train rows
    have both fragments in train clusters; straddling rows are dropped.
    """
    smiles = pd.unique(
        pd.concat([df[FRAGMENT_A_COL], df[FRAGMENT_B_COL]]).dropna()
    ).tolist()
    clusters = fragment_clusters(smiles, tau=tau)
    a, b = _cluster_ids(df, clusters)

    all_clusters = np.array(sorted(set(clusters.values())))
    order = np.random.default_rng(seed).permutation(len(all_clusters))

    target = test_frac * len(df)
    test_members: set[int] = set()
    in_test_a = np.zeros(len(df), dtype=bool)
    in_test_b = np.zeros(len(df), dtype=bool)
    test_count = 0
    for cluster in all_clusters[order]:
        test_members.add(int(cluster))
        in_test_a |= a == cluster
        in_test_b |= b == cluster
        test_count = int(np.sum(in_test_a & in_test_b))
        if test_count >= target:
            break

    test_mask = in_test_a & in_test_b
    train_mask = ~np.isin(a, list(test_members)) & ~np.isin(b, list(test_members))
    dropped_mask = ~test_mask & ~train_mask

    return {
        "train_idx": np.flatnonzero(train_mask),
        "test_idx": np.flatnonzero(test_mask),
        "dropped_idx": np.flatnonzero(dropped_mask),
        "n_clusters": len(all_clusters),
        "n_test_clusters": len(test_members),
        "cluster_ids": clusters,
    }


if __name__ == "__main__":
    import io_data
    from config import PROTEIN_COL

    df = io_data.load_all()
    for protein, group in df.groupby(PROTEIN_COL):
        split = fragment_disjoint_split(group)
        n = len(group)
        print(
            f"{protein}: frags={len(split['cluster_ids'])} "
            f"clusters={split['n_clusters']} test={len(split['test_idx'])}"
            f" ({len(split['test_idx'])/n:.1%}) train={len(split['train_idx'])}"
            f" ({len(split['train_idx'])/n:.1%}) dropped={len(split['dropped_idx'])}"
            f" ({len(split['dropped_idx'])/n:.1%})"
        )
