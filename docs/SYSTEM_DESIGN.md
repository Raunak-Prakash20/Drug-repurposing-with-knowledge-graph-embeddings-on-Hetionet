# System Design & Architecture

This document describes the end-to-end software and machine learning architecture for the **Dual-Objective Precision Oncology Drug Repurposing Pipeline (`EGFR` + `hERG` Safety)**.

---

## 1. High-Level Architecture & Data Flow

```mermaid
flowchart LR
    A["ChEMBL REST API (EGFR, hERG, max_phase=4)"] --> B["Stage 1: Ingestion (src/fetch_chembl.py)"]
    B --> C["data/raw/*.json (Cached paginated JSON)"]
    C --> D["Stage 2: Curation & Standardization (src/curate_and_featurize.py)"]
    D --> E["data/curated/*.csv (Canonical SMILES, scaffolds, labels)"]
    E --> F["Stage 3: Featurization & Training (src/featurizer.py + src/train_models.py)"]
    F --> G["models/*.joblib (Production RF bundles + active SMILES)"]
    F --> H["Benchmark & SHAP Plots (reports/figures/)"]
    E --> I["Stage 4: Repurposing Screen (src/repurpose_screen.py)"]
    G --> I
    I --> J["Ranked Candidates & Visuals (reports/top_repurposing_candidates.csv)"]
```

---

## 2. Core Components & Data Contracts

### Stage 1 — Rate-Limited Ingestion (`src/fetch_chembl.py`)
- **Responsibility:** Paginate through ChEMBL endpoints (`activity` for `CHEMBL203` and `CHEMBL240`, `molecule` for `max_phase=4`) and normalize heterogeneous concentration units (`pM`, `nM`, `uM`, `mM`, `M`) into `normalized_value_nM`.
- **Reliability & Portability:** Supports an optional external `chembl_api.py` (`--chembl-script` / `CHEMBL_API_SCRIPT`) and falls back cleanly to `polite_http.HttpClient` with a `5.0 QPS` rate limit, exponential retry handling, per-page disk caching (`data/raw/_pages/`), and full-corpus caching (`data/raw/*.json`).

### Stage 2 — Chemical Standardization & Assay Curation (`src/curate_and_featurize.py`, `src/featurizer.py`)
- **Standardization Contract (`standardize_smiles`):**
  1. Salt/solvent stripping via `LargestFragmentChooser` (applied selectively when `"."` appears in the SMILES).
  2. Charge neutralization via `Uncharger` (applied selectively when any atom has non-zero formal charge).
  3. Organic small-molecule filter: requires carbon presence and $100 \le \text{MW} \le 900\ \text{Da}$.
  4. Canonicalization (`isomericSmiles=False`) and **Bemis–Murcko scaffold** extraction, falling back to `canonical_smiles` for acyclic molecules so unrelated linear compounds are never grouped under an empty scaffold key `""`.
- **Assay Deduplication & Ambiguity Filtering (`curate_target_activities`):**
  - Retains exact `=` measurements plus unambiguous censored bounds (`<`/`<=` well above potency cutoff; `>`/`>=` well below cutoff).
  - Aggregates replicates per `canonical_smiles` using **median $\text{pIC}_{50}$** and discards noisy compounds with inter-assay $\text{pIC}_{50}\ \text{SD} > 1.0$.
  - Labels: $\text{EGFR}$ active at $\text{pIC}_{50} \ge 6.0$ ($\le 1\ \mu\text{M}$); $\text{hERG}$ blocker risk at $\text{pIC}_{50} \ge 5.0$ ($\le 10\ \mu\text{M}$).
- **Performance Optimization:** Raw SMILES caching + skipping PAINS/Brenk catalog matching on the ~45k training records (running full `FilterCatalog` checks on the 2,066 approved drugs) yields an ~19× speedup in curation runtime.

### Stage 3 — Featurization, Leakage-Free Validation & Persistence (`src/train_models.py`)
- **Hybrid Feature Representation (2,144 dims):**
  - **Interpretable block (96 features):** 11 RDKit physicochemical/drug-likeness descriptors (`MolWt`, `MolLogP`, `TPSA`, `NumHDonors`, `NumHAcceptors`, `NumRotatableBonds`, `RingCount`, `NumAromaticRings`, `FractionCSP3`, `HeavyAtomCount`, `QED`) + 85 `rdkit.Chem.Fragments` functional-group counts (`fr_*`).
  - **Structural block (2,048 bits):** Radius-2 Morgan / ECFP4 circular fingerprints.
- **Validation Strategy:**
  - 5-fold **`StratifiedGroupKFold`** grouped by `scaffold` guarantees **zero scaffold leakage** between training and evaluation sets (855 unseen EGFR scaffolds and 1,309 unseen hERG scaffolds in the holdout fold).
  - Evaluates four model families (`LogisticRegression`, `RandomForest`, `LightGBM`, `MLP_NeuralNet`) with class-imbalance weighting (`balanced` / `scale_pos_weight`) across ROC-AUC, PR-AUC, F1, and MCC, plus a 3-way feature ablation (`fg_physchem`, `morgan_fp`, `hybrid`).
- **Explainability & Serialization:**
  - Runs `shap.TreeExplainer` on the interpretable `fg_physchem` model so every feature attribution bar maps to an explicit medicinal-chemistry motif rather than an opaque fingerprint bit hash.
  - Selects the top-performing model family by unseen-scaffold ROC-AUC, runs full 5-fold scaffold CV, and refits on 100% of curated data into a self-contained `.joblib` bundle (`pipeline`, `feature_cols`, `active_smiles`, `all_smiles`, CV metrics).

### Stage 4 — Dual-Objective Repurposing Screen (`src/repurpose_screen.py`)
- **Scoring & Ranking:** Computes $P(\text{EGFR active})$ and $P(\text{hERG blocker})$ across all 2,066 curated approved drugs and derives:
  $$\text{Repurposing Score} = P(\text{EGFR active}) \times \bigl(1 - P(\text{hERG blocker})\bigr)$$
- **Safety & Applicability-Domain Gates:**
  1. Exclude compounds present in EGFR training data (`~in_egfr_train`) and known EGFR-class drugs (`~is_known_egfr_drug_name`).
  2. Efficacy threshold: $P(\text{EGFR}) \ge 0.50$.
  3. Cardiotoxicity safety threshold: $P(\text{hERG}) < 0.50$.
  4. Medicinal chemistry hygiene: `pains_count == 0` and `brenk_count == 0`.
  5. Applicability domain: max ECFP4 Tanimoto similarity $\ge 0.25$ to known EGFR actives.
- **Validation Gate:** Independently verifies recovery of known EGFR/HER approved inhibitors (`reports/positive_controls.csv`).

---

## 3. Key Architectural Tradeoffs

| Design Choice | Alternative Considered | Rationale |
| :--- | :--- | :--- |
| **Scaffold-grouped CV (`StratifiedGroupKFold`)** | Random 70/30 split | Random splits leak congeneric analogues across train/test and overestimate generalization; scaffold splits measure true prospective transfer. |
| **Tabular RF / LightGBM on Hybrid Features** | End-to-end GNN (`chemprop`) | On ~12k single-protein ChEMBL endpoints, Random Forest + ECFP4 + functional groups trains in minutes on CPU, beats MLP (`0.899` vs `0.893` EGFR ROC-AUC), and gives direct SHAP chemical interpretability. |
| **Dual-model screening (`EGFR` + `hERG`)** | Single-target efficacy ranking | Predicting binding alone surfaces cardiotoxic/promiscuous hits; joint safety scoring prioritizes clinically viable candidates. |
| **Versioning `data/curated/` & `reports/`, ignoring `data/raw/` & `models/*.joblib`** | Committing `.joblib` binaries | `herg_model.joblib` (105 MB) exceeds GitHub's 100 MB limit; versioning lightweight curated CSVs (4.4 MB) keeps the repo cloneable and reproducible in ~3–5 minutes via `python run_pipeline.py`. |

---

## 4. Production & MLOps Extension Path (Translational Deployment)

To evolve this research pipeline into a production screening service (e.g., within **M42 UAE** translational oncology / `IROS` workflows):
1. **3D Structure-Based Confirmation:** Pipe `top_repurposing_candidates.csv` into automated AutoDock Vina / `smina` docking against wild-type and mutant EGFR structures (e.g., `T790M`, `C797S`).
2. **Multi-Endpoint ADMET Panel:** Add parallel models for CYP3A4/CYP2D6 inhibition, hepatotoxicity (DILI), and solubility alongside `hERG`.
3. **Artifact & Experiment Tracking:** Store `.joblib` model bundles in object storage / MLflow Model Registry with ChEMBL release tags and automated drift checks when new ChEMBL versions are ingested.
4. **Pharmacogenomic Integration:** Cross-reference candidate pathways and mutant-EGFR selectivity against regional biomarker prevalence from population genomic cohorts.
