"""Molecular standardization, functional-group + Morgan featurization, scaffolds, and alerts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, FilterCatalog, Fragments, QED, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

_LARGEST_FRAG = rdMolStandardize.LargestFragmentChooser()
_UNCHARGER = rdMolStandardize.Uncharger()
_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

FRAGMENT_FUNCS = sorted(
    [(name, fn) for name, fn in Fragments.__dict__.items() if name.startswith("fr_") and callable(fn)],
    key=lambda x: x[0],
)

PHYSCHEM_NAMES = [
    "MolWt",
    "MolLogP",
    "TPSA",
    "NumHDonors",
    "NumHAcceptors",
    "NumRotatableBonds",
    "RingCount",
    "NumAromaticRings",
    "FractionCSP3",
    "HeavyAtomCount",
    "QED",
]

_PAINS_PARAMS = FilterCatalog.FilterCatalogParams()
_PAINS_PARAMS.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
_PAINS_CATALOG = FilterCatalog.FilterCatalog(_PAINS_PARAMS)

_BRENK_PARAMS = FilterCatalog.FilterCatalogParams()
_BRENK_PARAMS.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
_BRENK_CATALOG = FilterCatalog.FilterCatalog(_BRENK_PARAMS)


@dataclass
class StandardizedMol:
    canonical_smiles: str
    mol: Chem.Mol
    scaffold: str
    mw: float
    qed: float
    pains_count: int
    brenk_count: int


def standardize_smiles(
    smiles: str,
    min_mw: float = 100.0,
    max_mw: float = 900.0,
    compute_alerts: bool = False,
) -> StandardizedMol | None:
    """Parse, salt-strip, neutralize, and validate an organic small molecule."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    smi_str = smiles.strip()
    mol = Chem.MolFromSmiles(smi_str)
    if mol is None:
        return None
    try:
        if "." in smi_str:
            mol = _LARGEST_FRAG.choose(mol)
        if any(atom.GetFormalCharge() != 0 for atom in mol.GetAtoms()):
            mol = _UNCHARGER.uncharge(mol)
        Chem.SanitizeMol(mol)
    except Exception:
        return None

    # Require at least one carbon atom and organic small-molecule mass range
    if not any(atom.GetAtomicNum() == 6 for atom in mol.GetAtoms()):
        return None
    mw = float(Descriptors.MolWt(mol))
    if mw < min_mw or mw > max_mw:
        return None

    can_smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    mol_clean = Chem.MolFromSmiles(can_smi)
    if mol_clean is None:
        return None

    try:
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol_clean)
    except Exception:
        scaffold = ""
    if not scaffold:
        scaffold = can_smi

    if compute_alerts:
        pains_count = len(_PAINS_CATALOG.GetMatches(mol_clean))
        brenk_count = len(_BRENK_CATALOG.GetMatches(mol_clean))
        qed_val = float(QED.qed(mol_clean))
    else:
        pains_count = 0
        brenk_count = 0
        qed_val = 0.0

    return StandardizedMol(
        canonical_smiles=can_smi,
        mol=mol_clean,
        scaffold=scaffold,
        mw=mw,
        qed=qed_val,
        pains_count=pains_count,
        brenk_count=brenk_count,
    )


def compute_interpretable_features(mols: Iterable[Chem.Mol]) -> pd.DataFrame:
    """Compute physicochemical properties + ~85 RDKit functional-group counts."""
    rows: list[dict[str, float]] = []
    for mol in mols:
        row: dict[str, float] = {
            "MolWt": float(Descriptors.MolWt(mol)),
            "MolLogP": float(Descriptors.MolLogP(mol)),
            "TPSA": float(Descriptors.TPSA(mol)),
            "NumHDonors": float(Descriptors.NumHDonors(mol)),
            "NumHAcceptors": float(Descriptors.NumHAcceptors(mol)),
            "NumRotatableBonds": float(Descriptors.NumRotatableBonds(mol)),
            "RingCount": float(Descriptors.RingCount(mol)),
            "NumAromaticRings": float(Descriptors.NumAromaticRings(mol)),
            "FractionCSP3": float(Descriptors.FractionCSP3(mol)),
            "HeavyAtomCount": float(mol.GetNumHeavyAtoms()),
            "QED": float(QED.qed(mol)),
        }
        for name, fn in FRAGMENT_FUNCS:
            row[name] = float(fn(mol))
        rows.append(row)
    return pd.DataFrame(rows)


def compute_morgan_matrix(mols: Iterable[Chem.Mol]) -> tuple[np.ndarray, list]:
    """Compute 2048-bit ECFP4 Morgan fingerprint matrix and RDKit ExplicitBitVect list."""
    fps = [_MORGAN_GEN.GetFingerprint(mol) for mol in mols]
    arr = np.zeros((len(fps), 2048), dtype=np.uint8)
    for i, fp in enumerate(fps):
        DataStructs.ConvertToNumpyArray(fp, arr[i])
    return arr, fps


def featurize_smiles_list(smiles_list: Iterable[str]) -> tuple[pd.DataFrame, np.ndarray, list]:
    """Compute interpretable descriptors + Morgan fingerprints for validated canonical SMILES."""
    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    if any(m is None for m in mols):
        raise ValueError("Invalid SMILES encountered in featurize_smiles_list.")
    df_interp = compute_interpretable_features(mols)
    fp_arr, fp_objs = compute_morgan_matrix(mols)
    return df_interp, fp_arr, fp_objs
