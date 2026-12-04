"""Curate ChEMBL EGFR, hERG, and approved drug datasets into clean ML-ready tables."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from featurizer import standardize_smiles


def curate_target_activities(
    raw_json_path: Path,
    target_name: str,
    pic50_cutoff: float,
    ambiguity_std_max: float = 1.0,
) -> pd.DataFrame:
    """Clean raw ChEMBL IC50 JSON records into deduplicated binary + pIC50 compounds."""
    with open(raw_json_path, "r", encoding="utf-8") as f:
        records: list[dict[str, Any]] = json.load(f)

    parsed_rows: list[dict[str, Any]] = []
    smi_cache: dict[str, Any] = {}
    for rec in records:
        rel = (rec.get("standard_relation") or "").strip()
        # Use exact IC50 measurements ('='), plus unambiguous strong actives ('<' below cutoff)
        # or unambiguous weak inactives ('>' above cutoff) where helpful, while avoiding noisy bounds.
        nm_val = rec.get("normalized_value_nM")
        smi = rec.get("canonical_smiles")
        if nm_val is None or not isinstance(smi, str):
            continue
        try:
            nm = float(nm_val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(nm) or nm <= 0.0:
            continue

        pic50 = 9.0 - math.log10(nm)
        if rel == "=":
            pass
        elif rel in {"<", "<="} and pic50 >= pic50_cutoff + 0.3:
            pass
        elif rel in {">", ">="} and pic50 <= pic50_cutoff - 0.3:
            pass
        else:
            continue

        # Filter obvious assay artifacts / extreme values
        if pic50 < 2.0 or pic50 > 12.0:
            continue

        if smi not in smi_cache:
            smi_cache[smi] = standardize_smiles(smi)
        std = smi_cache[smi]
        if std is None:
            continue

        parsed_rows.append(
            {
                "canonical_smiles": std.canonical_smiles,
                "scaffold": std.scaffold,
                "molecule_chembl_id": rec.get("molecule_chembl_id", ""),
                "pic50": pic50,
                "mw": std.mw,
                "qed": std.qed,
                "pains_count": std.pains_count,
                "brenk_count": std.brenk_count,
            }
        )

    df_raw = pd.DataFrame(parsed_rows)
    if df_raw.empty:
        raise RuntimeError(f"No valid curated rows produced for {target_name} from {raw_json_path}")

    agg = (
        df_raw.groupby("canonical_smiles", as_index=False)
        .agg(
            scaffold=("scaffold", "first"),
            molecule_chembl_id=("molecule_chembl_id", "first"),
            pic50_median=("pic50", "median"),
            pic50_std=("pic50", "std"),
            n_measurements=("pic50", "count"),
            mw=("mw", "first"),
            qed=("qed", "first"),
            pains_count=("pains_count", "first"),
            brenk_count=("brenk_count", "first"),
        )
    )
    agg["pic50_std"] = agg["pic50_std"].fillna(0.0)
    # Remove replicate measurements with excessive inter-assay conflict
    agg = agg[agg["pic50_std"] <= ambiguity_std_max].copy()
    agg["active"] = (agg["pic50_median"] >= pic50_cutoff).astype(int)
    agg["target"] = target_name

    n_pos = int(agg["active"].sum())
    n_tot = len(agg)
    print(
        f"[{target_name}] Raw rows={len(records)} -> valid={len(df_raw)} -> "
        f"unique={n_tot} | positives={n_pos} ({100.0 * n_pos / n_tot:.1f}%)"
    )
    return agg.reset_index(drop=True)


def curate_approved_drugs(raw_json_path: Path) -> pd.DataFrame:
    """Clean ChEMBL max_phase=4 molecules into a deduplicated small-molecule screening library."""
    with open(raw_json_path, "r", encoding="utf-8") as f:
        records: list[dict[str, Any]] = json.load(f)

    rows: list[dict[str, Any]] = []
    for rec in records:
        structs = rec.get("molecule_structures") or {}
        smi = structs.get("canonical_smiles")
        if not isinstance(smi, str):
            continue
        std = standardize_smiles(smi, compute_alerts=True)
        if std is None:
            continue

        rows.append(
            {
                "canonical_smiles": std.canonical_smiles,
                "scaffold": std.scaffold,
                "molecule_chembl_id": rec.get("molecule_chembl_id", ""),
                "pref_name": rec.get("pref_name") or rec.get("molecule_chembl_id", ""),
                "molecule_type": rec.get("molecule_type", ""),
                "first_approval": rec.get("first_approval"),
                "oral": rec.get("oral"),
                "black_box_warning": rec.get("black_box_warning"),
                "mw": std.mw,
                "qed": std.qed,
                "pains_count": std.pains_count,
                "brenk_count": std.brenk_count,
            }
        )

    df = pd.DataFrame(rows)
    df = df.sort_values(by=["pref_name", "molecule_chembl_id"]).drop_duplicates(
        subset=["canonical_smiles"], keep="first"
    )
    print(f"[approved_drugs] Raw={len(records)} -> curated small molecules={len(df)}")
    return df.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate ChEMBL raw JSONs into CSV datasets.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/curated"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    df_egfr = curate_target_activities(
        args.raw_dir / "egfr_chembl203_ic50.json",
        target_name="EGFR_CHEMBL203",
        pic50_cutoff=6.0,  # <= 1 uM
    )
    df_egfr.to_csv(args.out_dir / "egfr_curated.csv", index=False)

    df_herg = curate_target_activities(
        args.raw_dir / "herg_chembl240_ic50.json",
        target_name="hERG_CHEMBL240",
        pic50_cutoff=5.0,  # <= 10 uM cardiotoxicity risk threshold
    )
    df_herg.to_csv(args.out_dir / "herg_curated.csv", index=False)

    df_drugs = curate_approved_drugs(args.raw_dir / "approved_drugs_maxphase4.json")
    df_drugs.to_csv(args.out_dir / "approved_drugs_curated.csv", index=False)


if __name__ == "__main__":
    main()
