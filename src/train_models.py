"""Scaffold-split QSAR benchmarking, feature ablation, SHAP attribution, and model persistence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from featurizer import featurize_smiles_list

PALETTE = {
    "LogisticRegression": "#1f77b4",
    "RandomForest": "#2ca02c",
    "LightGBM": "#d62728",
    "MLP_NeuralNet": "#9467bd",
}


def set_pub_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 180,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )


def build_feature_matrix(
    df_interp: pd.DataFrame, fp_arr: np.ndarray, mode: str
) -> tuple[np.ndarray, list[str]]:
    """Construct feature matrix for a chosen ablation mode."""
    interp_cols = list(df_interp.columns)
    if mode == "fg_physchem":
        return df_interp.to_numpy(dtype=np.float32), interp_cols
    if mode == "morgan_fp":
        fp_cols = [f"FP_{i}" for i in range(fp_arr.shape[1])]
        return fp_arr.astype(np.float32), fp_cols
    if mode == "hybrid":
        fp_cols = [f"FP_{i}" for i in range(fp_arr.shape[1])]
        X = np.hstack([df_interp.to_numpy(dtype=np.float32), fp_arr.astype(np.float32)])
        return X, interp_cols + fp_cols
    raise ValueError(f"Unknown feature mode: {mode}")


def make_estimator(model_name: str, scale_continuous: bool = True, pos_weight: float = 1.0):
    """Instantiate a classifier pipeline."""
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_continuous or model_name in {"LogisticRegression", "MLP_NeuralNet"}:
        steps.append(("scaler", StandardScaler()))

    if model_name == "LogisticRegression":
        clf = LogisticRegression(
            C=0.2, max_iter=1500, class_weight="balanced", random_state=42
        )
    elif model_name == "RandomForest":
        clf = RandomForestClassifier(
            n_estimators=400,
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        )
    elif model_name == "LightGBM":
        clf = LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.85,
            colsample_bytree=0.8,
            scale_pos_weight=pos_weight,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
    elif model_name == "MLP_NeuralNet":
        clf = MLPClassifier(
            hidden_layer_sizes=(256, 64),
            alpha=1e-3,
            learning_rate_init=1e-3,
            early_stopping=True,
            validation_fraction=0.1,
            max_iter=150,
            random_state=42,
        )
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    steps.append(("clf", clf))
    return Pipeline(steps)


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
    }


def plot_benchmark(
    target_label: str,
    y_test: np.ndarray,
    roc_data: dict[str, np.ndarray],
    metrics_df: pd.DataFrame,
    out_path: Path,
) -> None:
    set_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), layout="constrained")

    # 1. ROC curves
    ax = axes[0]
    for name, probs in roc_data.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc_val = roc_auc_score(y_test, probs)
        ax.plot(fpr, tpr, lw=2, color=PALETTE[name], label=f"{name} (AUC={auc_val:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{target_label}: Scaffold-Holdout ROC")
    ax.legend(fontsize=8, frameon=False, loc="lower right")

    # 2. PR curves
    ax = axes[1]
    baseline = float(np.mean(y_test))
    for name, probs in roc_data.items():
        prec, rec, _ = precision_recall_curve(y_test, probs)
        ap_val = average_precision_score(y_test, probs)
        ax.plot(rec, prec, lw=2, color=PALETTE[name], label=f"{name} (AP={ap_val:.3f})")
    ax.axhline(baseline, color="k", linestyle="--", lw=1, alpha=0.5, label=f"Chance ({baseline:.2f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"{target_label}: Precision-Recall")
    ax.legend(fontsize=8, frameon=False, loc="lower left")

    # 3. Feature ablation comparison (ROC-AUC)
    ax = axes[2]
    ablation = metrics_df[metrics_df["model"] == "LightGBM_ablation"]
    if not ablation.empty:
        bars = ax.bar(
            ablation["feature_set"],
            ablation["roc_auc"],
            color=["#7f7f7f", "#17becf", "#d62728"],
            width=0.55,
        )
        ax.set_ylim(0.5, 1.02)
        ax.set_ylabel("Scaffold-Holdout ROC-AUC")
        ax.set_title(f"{target_label}: Feature Ablation")
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_interpretable_shap(
    target_label: str,
    df_interp: pd.DataFrame,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    out_path: Path,
) -> pd.DataFrame:
    """Fit LightGBM on interpretable functional-group + physchem descriptors and plot SHAP drivers."""
    set_pub_style()
    X = df_interp.to_numpy(dtype=np.float32)
    cols = list(df_interp.columns)

    neg = int((y[train_idx] == 0).sum())
    pos = max(int((y[train_idx] == 1).sum()), 1)
    model = LGBMClassifier(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        scale_pos_weight=neg / pos,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X[train_idx], y[train_idx])

    sample_idx = test_idx[: min(600, len(test_idx))]
    X_sample = X[sample_idx]
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_sample)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    elif isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
        shap_vals = shap_vals[:, :, 1]

    mean_abs = np.abs(shap_vals).mean(axis=0)
    # Directional correlation between feature value and SHAP contribution
    corr_dir = []
    for j in range(X_sample.shape[1]):
        xj = X_sample[:, j]
        sj = shap_vals[:, j]
        if np.std(xj) < 1e-9 or np.std(sj) < 1e-9:
            corr_dir.append(0.0)
        else:
            corr_dir.append(float(np.corrcoef(xj, sj)[0, 1]))

    top_df = (
        pd.DataFrame(
            {
                "feature": cols,
                "mean_abs_shap": mean_abs,
                "direction_corr": corr_dir,
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .head(18)
        .iloc[::-1]
    )

    colors = ["#1f77b4" if c >= 0 else "#d62728" for c in top_df["direction_corr"]]
    fig, ax = plt.subplots(figsize=(8.2, 5.8), layout="constrained")
    ax.barh(top_df["feature"], top_df["mean_abs_shap"], color=colors)
    ax.set_xlabel("Mean |SHAP value| (impact on predicted log-odds)")
    ax.set_title(
        f"{target_label}: Top Functional Group & Property Drivers\n"
        "(Blue = higher feature increases activity/risk, Red = decreases)"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return top_df.iloc[::-1].reset_index(drop=True)


def train_for_target(
    curated_csv: Path,
    target_key: str,
    target_label: str,
    models_dir: Path,
    reports_dir: Path,
) -> dict[str, Any]:
    df = pd.read_csv(curated_csv)
    smiles = df["canonical_smiles"].tolist()
    y = df["active"].to_numpy(dtype=int)
    scaffolds = df["scaffold"].to_numpy()

    print(f"\n=== Featurizing {target_label} ({len(df)} molecules) ===")
    df_interp, fp_arr, _ = featurize_smiles_list(smiles)

    # Scaffold-grouped 5-fold CV; fold 0 serves as unseen-scaffold holdout test set
    sgkf = StratifiedGroupKFold(n_splits=5)
    splits = list(sgkf.split(np.zeros(len(y)), y, groups=scaffolds))
    train_idx, test_idx = splits[0]

    n_train_scaf = len(set(scaffolds[train_idx]))
    n_test_scaf = len(set(scaffolds[test_idx]))
    print(
        f"[{target_label}] Scaffold split: train={len(train_idx)} ({n_train_scaf} scaffolds), "
        f"test={len(test_idx)} ({n_test_scaf} unseen scaffolds)"
    )

    X_hybrid, hybrid_cols = build_feature_matrix(df_interp, fp_arr, "hybrid")
    neg = int((y[train_idx] == 0).sum())
    pos = max(int((y[train_idx] == 1).sum()), 1)
    pos_weight = neg / pos

    benchmark_rows: list[dict[str, Any]] = []
    roc_preds: dict[str, np.ndarray] = {}

    for model_name in ["LogisticRegression", "RandomForest", "LightGBM", "MLP_NeuralNet"]:
        pipe = make_estimator(model_name, pos_weight=pos_weight)
        pipe.fit(X_hybrid[train_idx], y[train_idx])
        probs = pipe.predict_proba(X_hybrid[test_idx])[:, 1]
        roc_preds[model_name] = probs
        m = evaluate_predictions(y[test_idx], probs)
        benchmark_rows.append(
            {
                "target": target_label,
                "model": model_name,
                "feature_set": "hybrid",
                **m,
            }
        )
        print(
            f"  [{model_name:18s}] ROC-AUC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f} | "
            f"F1={m['f1']:.4f} | MCC={m['mcc']:.4f}"
        )

    # Feature representation ablation using LightGBM
    for mode in ["fg_physchem", "morgan_fp", "hybrid"]:
        X_mode, _ = build_feature_matrix(df_interp, fp_arr, mode)
        pipe = make_estimator("LightGBM", pos_weight=pos_weight)
        pipe.fit(X_mode[train_idx], y[train_idx])
        probs = pipe.predict_proba(X_mode[test_idx])[:, 1]
        m = evaluate_predictions(y[test_idx], probs)
        benchmark_rows.append(
            {
                "target": target_label,
                "model": "LightGBM_ablation",
                "feature_set": mode,
                **m,
            }
        )

    # 5-fold scaffold CV on winning family (select best ROC-AUC among the 4 hybrid models)
    hybrid_df = pd.DataFrame([r for r in benchmark_rows if r["model"] != "LightGBM_ablation"])
    best_model_name = hybrid_df.sort_values("roc_auc", ascending=False).iloc[0]["model"]

    cv_aucs = []
    cv_prs = []
    for fold_tr, fold_te in splits:
        neg_f = int((y[fold_tr] == 0).sum())
        pos_f = max(int((y[fold_tr] == 1).sum()), 1)
        p_fold = make_estimator(best_model_name, pos_weight=neg_f / pos_f)
        p_fold.fit(X_hybrid[fold_tr], y[fold_tr])
        pr_fold = p_fold.predict_proba(X_hybrid[fold_te])[:, 1]
        cv_aucs.append(roc_auc_score(y[fold_te], pr_fold))
        cv_prs.append(average_precision_score(y[fold_te], pr_fold))

    print(
        f"[{target_label}] Winner: {best_model_name} | 5-Fold Scaffold CV "
        f"ROC-AUC={np.mean(cv_aucs):.4f} +/- {np.std(cv_aucs):.4f}, "
        f"PR-AUC={np.mean(cv_prs):.4f} +/- {np.std(cv_prs):.4f}"
    )

    # Refit winning architecture on 100% of curated data for downstream repurposing screen
    neg_all = int((y == 0).sum())
    pos_all = max(int((y == 1).sum()), 1)
    prod_model = make_estimator(best_model_name, pos_weight=neg_all / pos_all)
    prod_model.fit(X_hybrid, y)

    metrics_df = pd.DataFrame(benchmark_rows)
    fig_dir = reports_dir / "figures"
    plot_benchmark(
        target_label=target_label,
        y_test=y[test_idx],
        roc_data=roc_preds,
        metrics_df=metrics_df,
        out_path=fig_dir / f"{target_key}_scaffold_benchmark.png",
    )
    shap_df = plot_interpretable_shap(
        target_label=target_label,
        df_interp=df_interp,
        y=y,
        train_idx=train_idx,
        test_idx=test_idx,
        out_path=fig_dir / f"{target_key}_functional_group_drivers.png",
    )
    shap_df.to_csv(reports_dir / f"{target_key}_top_shap_drivers.csv", index=False)

    models_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": prod_model,
        "best_model_name": best_model_name,
        "target_key": target_key,
        "target_label": target_label,
        "interp_cols": list(df_interp.columns),
        "feature_cols": hybrid_cols,
        "n_molecules": len(df),
        "n_positives": int(y.sum()),
        "cv_roc_auc_mean": float(np.mean(cv_aucs)),
        "cv_roc_auc_std": float(np.std(cv_aucs)),
        "cv_pr_auc_mean": float(np.mean(cv_prs)),
        "cv_pr_auc_std": float(np.std(cv_prs)),
        "active_smiles": [s for s, lbl in zip(smiles, y) if lbl == 1],
        "all_smiles": smiles,
    }
    joblib.dump(bundle, models_dir / f"{target_key}_model.joblib")
    return {
        "metrics_df": metrics_df,
        "summary": {
            "target": target_label,
            "n_molecules": len(df),
            "n_positives": int(y.sum()),
            "positive_rate": float(np.mean(y)),
            "best_model": best_model_name,
            "holdout_roc_auc": float(hybrid_df.sort_values("roc_auc", ascending=False).iloc[0]["roc_auc"]),
            "holdout_pr_auc": float(hybrid_df.sort_values("roc_auc", ascending=False).iloc[0]["pr_auc"]),
            "cv_roc_auc_mean": float(np.mean(cv_aucs)),
            "cv_roc_auc_std": float(np.std(cv_aucs)),
            "cv_pr_auc_mean": float(np.mean(cv_prs)),
            "cv_pr_auc_std": float(np.std(cv_prs)),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and benchmark scaffold-split EGFR and hERG models.")
    parser.add_argument("--curated-dir", type=Path, default=Path("data/curated"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    args.reports_dir.mkdir(parents=True, exist_ok=True)

    egfr_res = train_for_target(
        curated_csv=args.curated_dir / "egfr_curated.csv",
        target_key="egfr",
        target_label="EGFR (CHEMBL203)",
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
    )
    herg_res = train_for_target(
        curated_csv=args.curated_dir / "herg_curated.csv",
        target_key="herg",
        target_label="hERG (CHEMBL240)",
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
    )

    all_metrics = pd.concat([egfr_res["metrics_df"], herg_res["metrics_df"]], ignore_index=True)
    all_metrics.to_csv(args.reports_dir / "scaffold_benchmark_metrics.csv", index=False)

    summary = {
        "egfr": egfr_res["summary"],
        "herg": herg_res["summary"],
    }
    with open(args.reports_dir / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved benchmark metrics and training summary to reports/.")


if __name__ == "__main__":
    main()
