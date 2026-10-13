from functools import lru_cache
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

REFERENCE_SMILES = "CCO"
NAN = float("nan")


@lru_cache(maxsize=1)
def descriptor_names() -> tuple[str, ...]:
    ref = Chem.MolFromSmiles(REFERENCE_SMILES)
    return tuple(Descriptors.CalcMolDescriptors(ref).keys())


@lru_cache(maxsize=None)
def _descriptor_dict(smiles: str) -> dict[str, float]:
    names = descriptor_names()
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return {name: NAN for name in names}
    try:
        values = Descriptors.CalcMolDescriptors(mol)
    except Exception:
        return {name: NAN for name in names}
    return {name: float(values.get(name, NAN)) for name in names}


def descriptors_for_smiles(smiles: str) -> np.ndarray:
    values = _descriptor_dict(smiles)
    return np.array([values[name] for name in descriptor_names()], dtype=float)


def n_descriptors() -> int:
    return len(descriptor_names())


def write_descriptor_catalog(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = descriptor_names()
    lines = [
        "RDKit 2D molecular descriptors used for fragment pair representation.",
        "Source: rdkit.Chem.Descriptors.CalcMolDescriptors",
        f"Total: {len(names)} descriptors.",
        "",
    ]
    for i, name in enumerate(names, start=1):
        lines.append(f"{i:>3}. {name}")
    path.write_text("\n".join(lines) + "\n")
    return path


if __name__ == "__main__":
    from config import DESCRIPTOR_CATALOG

    out = write_descriptor_catalog(DESCRIPTOR_CATALOG)
    print(f"{n_descriptors()} descriptors written to {out}")
