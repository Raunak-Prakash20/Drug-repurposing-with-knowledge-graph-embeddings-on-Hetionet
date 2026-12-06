"""Screen ChEMBL approved drugs (max_phase=4) for safe EGFR repurposing candidates."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Draw, rdFingerprintGenerator

from featurizer import featurize_smiles_list

KNOWN_EGFR_DRUG_NAMES = {
    "GEFITINIB",
    "ERLOTINIB",
    "AFATINIB",
    "OSIMERTINIB",
    "LAPATINIB",
    "DACOMITINIB",
    "VANDETANIB",
    "NERATINIB",
    "BRIGATINIB",
    "MOBOCERTINIB",
    "LAZERTINIB",
    "ICOTINIB",
    "OLMUTINIB",
    "TUCATINIB",
}


def compute_max_tanimoto(query_fps: list, ref_smiles: list[str]) -> np.ndarray:
    """Compute max ECFP4 Tanimoto similarity of each query molecule to reference actives."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ref_fps = []
    for s in ref_smiles:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            ref_fps.append(gen.GetFingerprint(m))

    sims = np.zeros(len(query_fps), dtype=np.float32)
    for i, qfp in enumerate(query_fps):
        if ref_fps:
            sims[i] = max(DataStructs.BulkTanimotoSimilarity(qfp, ref_fps))
    return sims


def plot_repurposing_landscape(df_scores: pd.DataFrame, out_path: Path) -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 180,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )
    fig, ax = plt.subplots(figsize=(8.6, 5.8), layout="constrained")

    novel = df_scores[~df_scores["in_egfr_train"]]
    known = df_scores[df_scores["in_egfr_train"]]

    ax.scatter(
        novel["egfr_prob"],
        1.0 - novel["herg_prob"],
        c=novel["max_tanimoto_egfr_active"],
        cmap="viridis",
        alpha=0.55,
        s=22,
        label="Approved drugs (not in EGFR train)",
    )
    ax.scatter(
        known["egfr_prob"],
        1.0 - known["herg_prob"],
        color="#d62728",
        marker="^",
        s=42,
        alpha=0.85,
        label="In EGFR ChEMBL set (positive/negative controls)",
    )

    top_novel = novel[
        (novel["egfr_prob"] >= 0.50)
        & (novel["pains_count"] == 0)
        & (novel["brenk_count"] == 0)
        & (novel["herg_prob"] < 0.5)
        & (novel["max_tanimoto_egfr_active"] >= 0.25)
        & (~novel["is_known_egfr_drug_name"])
    ].head(7)

    offsets = [
        (16, 10),
        (18, 22),
        (-65, 26),
        (22, -14),
        (-70, -24),
        (18, -32),
        (14, -46),
    ]
    for idx, (_, row) in enumerate(top_novel.iterrows()):
        dx, dy = offsets[idx % len(offsets)]
        ax.annotate(
            str(row["pref_name"])[:18],
            (row["egfr_prob"], 1.0 - row["herg_prob"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8,
            fontweight="bold",
            arrowprops={"arrowstyle": "-", "lw": 0.7, "color": "#444444", "alpha": 0.75},
        )

    ax.axvline(0.5, color="gray", linestyle="--", lw=1, alpha=0.6)
    ax.axhline(0.5, color="gray", linestyle="--", lw=1, alpha=0.6)
    ax.set_xlabel("Predicted EGFR Activity Probability P(active)")
    ax.set_ylabel("Predicted hERG Cardiac Safety  1 - P(hERG blocker)")
    ax.set_title("Approved Drug Repurposing Landscape: EGFR Efficacy vs. hERG Safety")
    cbar = fig.colorbar(ax.collections[0], ax=ax)
    cbar.set_label("Max Tanimoto Similarity to Known EGFR Actives")
    ax.legend(loc="lower left", fontsize=8, frameon=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def render_candidate_grid(
    novel: pd.DataFrame,
    grid_png: Path,
    reports_dir: Path,
    draw_script: Path | None = None,
) -> None:
    """Render a 2D chemical structure grid of top repurposing hits."""
    top12 = novel.head(12).copy()
    top12["label"] = [
        f"{str(r['pref_name'])[:16]} | EGFR={r['egfr_prob']:.2f} hERG={r['herg_prob']:.2f}"
        for _, r in top12.iterrows()
    ]
    grid_png.parent.mkdir(parents=True, exist_ok=True)

    if draw_script is not None and draw_script.exists():
        grid_csv = reports_dir / "top12_for_grid.csv"
        top12.to_csv(grid_csv, index=False)
        cmd = [
            sys.executable,
            str(draw_script),
            "--input_csv",
            str(grid_csv),
            "--smiles_col",
            "canonical_smiles",
            "--name_col",
            "label",
            "--mols_per_row",
            "4",
            "--output",
            str(grid_png),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            print(f"[grid] Saved 2D structure grid -> {grid_png}")
            return

    mols = [Chem.MolFromSmiles(s) for s in top12["canonical_smiles"]]
    img = Draw.MolsToGridImage(
        mols,
        molsPerRow=4,
        subImgSize=(360, 280),
        legends=top12["label"].tolist(),
    )
    img.save(str(grid_png))
    print(f"[grid] Saved 2D structure grid -> {grid_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Screen approved drugs for EGFR repurposing.")
    parser.add_argument("--curated-dir", type=Path, default=Path("data/curated"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument(
        "--draw-script",
        type=Path,
        default=Path(os.environ["RDKIT_DRAW_SCRIPT"]) if "RDKIT_DRAW_SCRIPT" in os.environ else None,
        help="Optional path to external draw_molecules.py renderer.",
    )
    args = parser.parse_args()

    egfr_bundle = joblib.load(args.models_dir / "egfr_model.joblib")
    herg_bundle = joblib.load(args.models_dir / "herg_model.joblib")
    df_drugs = pd.read_csv(args.curated_dir / "approved_drugs_curated.csv")

    df_interp, fp_arr, fp_objs = featurize_smiles_list(df_drugs["canonical_smiles"].tolist())
    X_hybrid = np.hstack([df_interp.to_numpy(dtype=np.float32), fp_arr.astype(np.float32)])

    egfr_prob = egfr_bundle["pipeline"].predict_proba(X_hybrid)[:, 1]
    herg_prob = herg_bundle["pipeline"].predict_proba(X_hybrid)[:, 1]
    max_tan = compute_max_tanimoto(fp_objs, egfr_bundle["active_smiles"])

    egfr_train_smiles = set(egfr_bundle["all_smiles"])
    herg_train_smiles = set(herg_bundle["all_smiles"])

    df_out = df_drugs.copy()
    df_out["egfr_prob"] = egfr_prob
    df_out["herg_prob"] = herg_prob
    df_out["herg_safety_score"] = 1.0 - herg_prob
    df_out["repurposing_score"] = df_out["egfr_prob"] * df_out["herg_safety_score"]
    df_out["max_tanimoto_egfr_active"] = max_tan
    df_out["in_egfr_train"] = df_out["canonical_smiles"].isin(egfr_train_smiles)
    df_out["in_herg_train"] = df_out["canonical_smiles"].isin(herg_train_smiles)
    df_out["is_known_egfr_drug_name"] = (
        df_out["pref_name"].astype(str).str.upper().isin(KNOWN_EGFR_DRUG_NAMES)
    )

    df_out = df_out.sort_values("repurposing_score", ascending=False).reset_index(drop=True)
    df_out.to_csv(args.reports_dir / "approved_drug_scores.csv", index=False)

    pos_controls = df_out[df_out["is_known_egfr_drug_name"]].sort_values(
        "egfr_prob", ascending=False
    )
    pos_controls.to_csv(args.reports_dir / "positive_controls.csv", index=False)

    novel = df_out[
        (~df_out["in_egfr_train"])
        & (~df_out["is_known_egfr_drug_name"])
        & (df_out["egfr_prob"] >= 0.50)
        & (df_out["herg_prob"] < 0.50)
        & (df_out["pains_count"] == 0)
        & (df_out["brenk_count"] == 0)
        & (df_out["max_tanimoto_egfr_active"] >= 0.25)
    ].copy()
    novel.to_csv(args.reports_dir / "top_repurposing_candidates.csv", index=False)

    print(f"[repurpose] Scored {len(df_out)} approved drugs.")
    print(f"[repurpose] Known EGFR control drugs found: {len(pos_controls)}")
    print(f"[repurpose] Clean novel repurposing candidates passing all filters: {len(novel)}")

    plot_repurposing_landscape(
        df_out, args.reports_dir / "figures" / "repurposing_landscape.png"
    )
    if not novel.empty:
        render_candidate_grid(
            novel=novel,
            grid_png=args.reports_dir / "figures" / "top_repurposing_candidates_grid.png",
            reports_dir=args.reports_dir,
            draw_script=args.draw_script,
        )


if __name__ == "__main__":
    main()
