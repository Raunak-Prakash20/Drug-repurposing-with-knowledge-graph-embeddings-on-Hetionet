# Dual-Objective Precision Oncology Drug Repurposing (`EGFR` + `hERG` Safety)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![RDKit](https://img.shields.io/badge/RDKit-Cheminformatics-007396)
![scikit-learn](https://img.shields.io/badge/scikit--learn-LightGBM-F7931E)
![ChEMBL](https://img.shields.io/badge/Data-ChEMBL%20(CC%20BY--SA%203.0)-008B8B)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

A reproducible, leakage-free machine learning pipeline that predicts **EGFR (`CHEMBL203`)** kinase inhibition alongside **hERG (`CHEMBL240`)** potassium-channel cardiotoxicity risk, then screens **2,066 ChEMBL-approved small-molecule drugs (`max_phase = 4`)** to identify safe drug-repurposing candidates for precision oncology.

![How It Works Walkthrough](reports/figures/pipeline_demo.gif)

---

## System Design & Architecture

```mermaid
flowchart LR
    subgraph Data["1. Ingestion & Curation"]
        A["ChEMBL REST API (5 QPS)"] --> B["fetch_chembl.py (Paginated Cache)"]
        B --> C["curate_and_featurize.py (Salt Strip & Median pIC50)"]
    end

    subgraph Features["2. Hybrid Featurization (2,144 dims)"]
        C --> D["featurizer.py: 11 PhysChem + 85 fr_* Groups + 2,048 ECFP4 Bits + Murcko Scaffolds"]
    end

    subgraph Modeling["3. Scaffold-Split ML & XAI"]
        D --> E["train_models.py: 5-Fold StratifiedGroupKFold"]
        E --> F["EGFR RandomForest (0.927 CV AUC)"]
        E --> G["hERG RandomForest (0.859 CV AUC)"]
        E --> H["SHAP TreeExplainer (Interpretable Drivers)"]
    end

    subgraph Screening["4. Dual-Objective Repurposing"]
        C --> I["2,066 Approved Drugs (max_phase = 4)"]
        F --> J["repurpose_screen.py"]
        G --> J
        I --> J
        J --> K["Multi-Gate Filter: P(EGFR) >= 0.50, P(hERG) < 0.50, PAINS/Brenk = 0, Tanimoto >= 0.25"]
        K --> L["7 Clean Novel Candidates + 12/13 Positive Controls"]
    end
```

> Full architectural contracts, tradeoffs, and MLOps scaling roadmap: [docs/SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md)

---

## Key Highlights

- **Curated ChEMBL Scale:** **11,783** unique standardized EGFR compounds (from 26,600 raw $IC_{50}$ records) and **12,043** unique hERG compounds (from 19,130 raw $IC_{50}$ records).
- **Leakage-Free Scaffold Validation:** Evaluated via 5-fold **StratifiedGroupKFold** grouped by **Bemis–Murcko scaffolds** so structurally related analogues never leak across train and test splits.
  - **EGFR (`CHEMBL203`) RandomForest:** 5-fold scaffold CV **ROC-AUC = 0.9265 ± 0.0178**, **PR-AUC = 0.9619 ± 0.0091** (Holdout: **0.8992 ROC-AUC**, **0.9492 PR-AUC** across 855 unseen scaffolds).
  - **hERG (`CHEMBL240`) RandomForest:** 5-fold scaffold CV **ROC-AUC = 0.8593 ± 0.0040**, **PR-AUC = 0.8705 ± 0.0049** (Holdout: **0.8569 ROC-AUC**, **0.8715 PR-AUC** across 1,309 unseen scaffolds).
- **Prospective Control Recovery:** Screens 2,066 approved small molecules and recovers **12 of 13** approved EGFR/HER drugs (`0.617–0.999`), including **6 approved EGFR drugs absent from the EGFR training set** (lapatinib `0.999`, mobocertinib `0.990`, neratinib `0.964`, gefitinib `0.954`, osimertinib `0.950`, erlotinib `0.806`).
- **7 Clean Novel Repurposing Candidates:** Filtered for zero PAINS/Brenk alerts, low predicted hERG cardiotoxicity ($P(\text{hERG}) < 0.50$), and Tanimoto applicability domain ($\ge 0.25$).

---

## Visual Overview

### Approved-Drug Repurposing Landscape (`EGFR` Efficacy vs. `hERG` Cardiac Safety)
![Approved Drug Repurposing Landscape](reports/figures/repurposing_landscape.png)

### Top 7 Clean Novel Repurposing Candidates
![Top Repurposing Candidates 2D Grid](reports/figures/top_repurposing_candidates_grid.png)

| Rank | Drug Name | ChEMBL ID | Approved | $P(\text{EGFR})$ | $P(\text{hERG})$ | Composite Score | Max Tanimoto | Medicinal Chemistry Note |
| :---: | :--- | :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| 1 | **AVATROMBOPAG** | `CHEMBL2103883` | 2018 | **0.622** | 0.360 | **0.398** | 0.252 | TPO agonist; low predicted hERG risk (carries acidic carboxylate) |
| 2 | **ENCORAFENIB** | `CHEMBL3301612` | 2018 | **0.550** | 0.313 | **0.378** | 0.308 | BRAF inhibitor (aminopyrimidine hinge motif; paired clinically with anti-EGFR) |
| 3 | **AVANAFIL** | `CHEMBL1963681` | 2011 | **0.504** | **0.311** | **0.347** | 0.327 | Non-oncology PDE5 inhibitor sharing a chloro-benzylamino-pyrimidine core |
| 4 | **PRALSETINIB** | `CHEMBL4582651` | 2020 | **0.517** | 0.347 | **0.338** | 0.269 | RET kinase inhibitor with aminopyrimidine-pyrazole hinge binder |
| 5 | **IDELALISIB** | `CHEMBL2216870` | 2014 | **0.508** | 0.375 | **0.317** | 0.296 | PI3K$\delta$ inhibitor with a fluorinated quinazolinone-purine scaffold |
| 6 | **BELUMOSUDIL** | `CHEMBL2005186` | 2021 | **0.506** | 0.375 | **0.316** | 0.417 | ROCK2 inhibitor built on an **anilino-quinazoline** core |
| 7 | **ABEMACICLIB** | `CHEMBL3301610` | 2017 | **0.557** | 0.461 | **0.301** | **0.524** | Breast-cancer CDK4/6 inhibitor (highest Tanimoto overlap with EGFR actives) |

### Mechanistic Interpretability (SHAP Functional-Group Drivers)
| EGFR (`CHEMBL203`) Drivers | hERG (`CHEMBL240`) Liability Drivers |
| :---: | :---: |
| ![EGFR SHAP Drivers](reports/figures/egfr_functional_group_drivers.png) | ![hERG SHAP Drivers](reports/figures/herg_functional_group_drivers.png) |

---

## Repository Structure

```text
.
├── .github/workflows/ci.yml          # Automated pytest CI across Python 3.11 & 3.12
├── docs/
│   └── SYSTEM_DESIGN.md              # Architecture diagram, data contracts & design tradeoffs
├── data/
│   ├── curated/                      # Standardized, deduplicated ML-ready ChEMBL CSVs
│   └── raw/                          # Ignored raw ChEMBL API caches (populated by fetch_chembl.py)
├── models/                           # Serialized .joblib bundles (generated by train_models.py)
├── reports/
│   ├── REPURPOSING_REPORT.md         # Full scientific report & benchmark tables
│   ├── figures/                      # High-DPI ROC/PR, SHAP, landscape, and 2D structure grid PNGs
│   ├── approved_drug_scores.csv      # All 2,066 scored approved drugs
│   ├── positive_controls.csv         # Validation across 13 approved EGFR/HER inhibitors
│   ├── top_repurposing_candidates.csv# 7 clean novel candidates passing all safety/AD filters
│   └── scaffold_benchmark_metrics.csv# Full holdout & feature ablation metrics
├── src/
│   ├── fetch_chembl.py               # Paginated ChEMBL downloader (EGFR, hERG, max_phase=4)
│   ├── featurizer.py                 # RDKit standardization, fr_* functional groups, Morgan FP, scaffolds
│   ├── curate_and_featurize.py       # Unit normalization (nM -> pIC50), deduplication, alert checks
│   ├── train_models.py               # Scaffold-CV benchmarking, ablation, SHAP plots, .joblib export
│   └── repurpose_screen.py           # Approved-drug scoring, Tanimoto AD, landscape & grid plots
├── tests/test_pipeline.py            # Unit and artifact integrity tests
├── run_pipeline.py                   # Single-command pipeline runner
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Quickstart

```bash
git clone <your-repo-url>
cd "Drug-Target interaction and repurposing"
pip install -r requirements.txt
```

### Run Using Included Curated Datasets (`~3–5 min`)
`data/curated/` includes the standardized ChEMBL CSVs so you can retrain models and regenerate all screening outputs immediately:

```bash
python run_pipeline.py
```

### Rebuild Completely from Live ChEMBL API (`~15 min`)
```bash
python run_pipeline.py --from-raw
```

### Run Tests
```bash
pytest -v
```

---

## Detailed Report, System Design & Licenses

- **System Design & Architecture:** [docs/SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md)
- **Full Scientific Analysis:** [reports/REPURPOSING_REPORT.md](reports/REPURPOSING_REPORT.md)
- **Code License:** MIT ([LICENSE](LICENSE))
- **Data Attribution:** ChEMBL Database (EMBL-EBI), licensed under **CC BY-SA 3.0** — https://chembl.gitbook.io/chembl-interface-documentation/about.
- **Cheminformatics & ML:** RDKit (BSD 3-Clause), scikit-learn (BSD 3-Clause), LightGBM (MIT), SHAP (MIT).
