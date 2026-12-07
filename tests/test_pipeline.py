"""Unit tests for molecular standardization, featurization, and output integrity."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from featurizer import featurize_smiles_list, standardize_smiles

ROOT = Path(__file__).resolve().parents[1]


def test_standardize_smiles_strips_salts_and_rejects_inorganics() -> None:
    # Gefitinib hydrochloride salt should match neutral gefitinib canonical SMILES
    salt = standardize_smiles("COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1.Cl")
    parent = standardize_smiles("COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1")
    assert salt is not None and parent is not None
    assert salt.canonical_smiles == parent.canonical_smiles
    assert standardize_smiles("[Na+].[Cl-]") is None
    assert standardize_smiles("not_a_smiles") is None


def test_acyclic_molecule_scaffold_fallback() -> None:
    # Acyclic molecule should fall back to canonical SMILES instead of empty string
    std = standardize_smiles("CCCCCCCCCC(=O)O")
    assert std is not None
    assert std.scaffold == std.canonical_smiles


def test_featurize_smiles_shapes() -> None:
    smiles = [
        "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
        "C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1",
    ]
    df_interp, fp_arr, fp_objs = featurize_smiles_list(smiles)
    assert len(df_interp) == 2
    assert "fr_aniline" in df_interp.columns
    assert "TPSA" in df_interp.columns
    assert fp_arr.shape == (2, 2048)
    assert len(fp_objs) == 2


def test_curated_datasets_and_reports_exist() -> None:
    for rel in [
        "data/curated/egfr_curated.csv",
        "data/curated/herg_curated.csv",
        "data/curated/approved_drugs_curated.csv",
        "reports/scaffold_benchmark_metrics.csv",
        "reports/positive_controls.csv",
        "reports/top_repurposing_candidates.csv",
    ]:
        path = ROOT / rel
        assert path.exists(), f"Missing expected repository artifact: {rel}"
        df = pd.read_csv(path)
        assert len(df) > 0
