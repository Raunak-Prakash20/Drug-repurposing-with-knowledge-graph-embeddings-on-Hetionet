# Dual-Objective Precision Oncology Drug Repurposing Report (`EGFR` + `hERG` Safety)

## 1. Executive Summary & Strategic Context

This project implements a leakage-free, dual-objective machine learning pipeline for **precision oncology drug repurposing**: predicting **Epidermal Growth Factor Receptor (`EGFR`, `CHEMBL203`)** inhibition alongside **hERG (`CHEMBL240`)** potassium-channel cardiotoxicity risk across **2,066 ChEMBL-approved small-molecule drugs (`max_phase = 4`)**.

Aligned with **M42 UAE’s** translational oncology, clinical trial (`IROS`), and AI-driven therapeutics strategy, the pipeline upgrades classical "functional-group count + random-split accuracy" workflows to medicinal-chemistry-grade standards:
- **Bemis–Murcko scaffold splitting** (`StratifiedGroupKFold`) to prevent structural analogue leakage across train and test sets.
- **Hybrid interpretable + structural representation** combining RDKit functional-group counts (`fr_*`), physicochemical/drug-likeness properties, and 2048-bit ECFP4 Morgan fingerprints.
- **SHAP mechanistic attribution** explaining the chemical motifs driving both efficacy (`EGFR`) and off-target cardiac liability (`hERG`).
- **Multi-criteria approved-drug triage** requiring clean PAINS/Brenk alert profiles, applicability-domain similarity ($\text{Tanimoto} \ge 0.25$), and low predicted hERG risk ($P(\text{hERG blocker}) < 0.50$).

---

## 2. Dataset Curation Summary

All datasets were retrieved from **ChEMBL (EMBL-EBI, CC BY-SA 3.0)**, standardized via salt-stripping, charge neutralization, and canonical SMILES deduplication, and filtered for unambiguous quantitative $\text{IC}_{50}$ measurements (excluding replicates with inter-assay $\text{pIC}_{50}$ standard deviation $> 1.0$).

| Dataset | Raw ChEMBL Records | Valid Measurements | Unique Standardized Compounds | Positive Class Cutoff | Positive Count (%) |
| :--- | ---: | ---: | ---: | :---: | ---: |
| **EGFR (`CHEMBL203`)** | 26,600 | 23,571 | **11,783** | $\text{pIC}_{50} \ge 6.0$ ($\le 1\ \mu\text{M}$) | 7,797 (**66.2%**) |
| **hERG (`CHEMBL240`)** | 19,130 | 15,279 | **12,043** | $\text{pIC}_{50} \ge 5.0$ ($\le 10\ \mu\text{M}$) | 6,223 (**51.7%**) |
| **Approved Drugs (`max_phase=4`)** | 4,225 | — | **2,066** | Small molecules ($100\text{–}900\ \text{Da}$) | Screening library |

---

## 3. Scaffold-Split Model Benchmarking

Models were evaluated on unseen chemical scaffolds using a 5-fold **StratifiedGroupKFold** split grouped by Bemis–Murcko scaffold (Holdout Fold 0: **2,354 molecules across 855 unseen scaffolds** for EGFR; **2,409 molecules across 1,309 unseen scaffolds** for hERG).

### 3.1 Holdout Benchmark (Hybrid Features: Functional Groups + PhysChem + Morgan FP)

| Target | Model | ROC-AUC | PR-AUC | Balanced Acc | Accuracy | F1 | MCC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **EGFR (`CHEMBL203`)** | **RandomForest** | **0.8992** | **0.9492** | 0.7989 | 0.8224 | 0.8666 | **0.6012** |
| EGFR (`CHEMBL203`) | LightGBM | 0.8980 | 0.9458 | **0.7991** | 0.8195 | 0.8634 | 0.5973 |
| EGFR (`CHEMBL203`) | MLP Neural Net | 0.8925 | 0.9401 | 0.7925 | **0.8250** | **0.8710** | 0.6011 |
| EGFR (`CHEMBL203`) | Logistic Regression | 0.8386 | 0.9018 | 0.7627 | 0.7863 | 0.8381 | 0.5240 |
| **hERG (`CHEMBL240`)** | **RandomForest** | **0.8569** | **0.8715** | **0.7861** | **0.7854** | **0.7863** | **0.5721** |
| hERG (`CHEMBL240`) | LightGBM | 0.8513 | 0.8660 | 0.7769 | 0.7767 | 0.7809 | 0.5535 |
| hERG (`CHEMBL240`) | MLP Neural Net | 0.8261 | 0.8436 | 0.7537 | 0.7534 | 0.7577 | 0.5071 |
| hERG (`CHEMBL240`) | Logistic Regression | 0.7700 | 0.7769 | 0.7069 | 0.7069 | 0.7139 | 0.4136 |

### 3.2 Full 5-Fold Scaffold Cross-Validation (Winning Architecture: `RandomForest`)
- **EGFR (`CHEMBL203`)**: $\text{ROC-AUC} = \mathbf{0.9265 \pm 0.0178}$, $\text{PR-AUC} = \mathbf{0.9619 \pm 0.0091}$
- **hERG (`CHEMBL240`)**: $\text{ROC-AUC} = \mathbf{0.8593 \pm 0.0040}$, $\text{PR-AUC} = \mathbf{0.8705 \pm 0.0049}$

### 3.3 Feature Representation Ablation (`LightGBM` on Unseen-Scaffold Holdout)

| Target | Feature Set | ROC-AUC | PR-AUC | MCC |
| :--- | :--- | ---: | ---: | ---: |
| **EGFR** | Functional Groups + PhysChem (`fg_physchem`) | 0.8569 | 0.9230 | 0.5192 |
| **EGFR** | Morgan ECFP4 Fingerprints (`morgan_fp`) | **0.8988** | 0.9455 | **0.6150** |
| **EGFR** | Hybrid (`fg_physchem + morgan_fp`) | 0.8980 | **0.9458** | 0.5973 |
| **hERG** | Functional Groups + PhysChem (`fg_physchem`) | 0.8230 | 0.8325 | 0.4860 |
| **hERG** | Morgan ECFP4 Fingerprints (`morgan_fp`) | 0.8407 | 0.8564 | 0.5338 |
| **hERG** | Hybrid (`fg_physchem + morgan_fp`) | **0.8513** | **0.8660** | **0.5535** |

Adding 2048-bit Morgan substructures to functional-group counts improves unseen-scaffold ROC-AUC by **+0.041** on EGFR and **+0.028** on hERG, while combining both gives the strongest overall dual-target profile.

![EGFR Scaffold Benchmark](figures/egfr_scaffold_benchmark.png)

![hERG Scaffold Benchmark](figures/herg_scaffold_benchmark.png)

---

## 4. Mechanistic Interpretability (SHAP Functional-Group Drivers)

SHAP TreeExplainer analysis on the interpretable descriptor models recovers textbook medicinal-chemistry structure–activity relationships:

- **EGFR (`CHEMBL203`) Activity Drivers:** Strongest positive contributors are **`fr_aniline`** ($\text{mean }|\text{SHAP}| = 0.436$, $r = +0.77$), **`fr_hdrzine`** ($0.301$), **`MolWt`** ($0.286$, $r = +0.72$), **`NumRotatableBonds`** ($0.273$), **`fr_Ar_N`** (aromatic nitrogen heterocycles, $0.214$, $r = +0.46$), **`fr_halogen`** ($0.185$, $r = +0.85$), and **`fr_bicyclic`** ($0.158$, $r = +0.57$)—directly reflecting the canonical **4-anilinoquinazoline / aminopyrimidine ATP-hinge pharmacophore** of clinical EGFR inhibitors.
- **hERG (`CHEMBL240`) Liability Drivers:** Risk decreases sharply with higher **`TPSA`** ($\text{mean }|\text{SHAP}| = 0.639$, $r = -0.94$), **`fr_C_O`** ($0.194$, $r = -0.91$), and carboxylic acids (**`fr_COO`**, $0.160$, $r = -0.96$), while risk rises with higher **`MolLogP`** ($0.341$, $r = +0.83$), **`fr_piperdine`** ($0.186$, $r = +0.91$), and **`fr_benzene`** ($0.161$, $r = +0.72$). This aligns with established hERG channel pharmacology (lipophilic basic amines with low polar surface area promote channel blockade).

![EGFR Functional Group Drivers](figures/egfr_functional_group_drivers.png)

![hERG Functional Group Drivers](figures/herg_functional_group_drivers.png)

---

## 5. Approved-Drug Positive Control Validation

Screening all **2,066** approved small-molecule drugs recovered **12 of 13** approved EGFR/HER-family kinase inhibitors above the 0.50 EGFR probability threshold—including **6 drugs that were completely absent from the EGFR training set** (`in_egfr_train = False`), providing an independent prospective sanity check:

| Approved Drug | ChEMBL ID | In EGFR Train? | $P(\text{EGFR Active})$ | $P(\text{hERG Blocker})$ | Max Tanimoto to Active |
| :--- | :--- | :---: | ---: | ---: | ---: |
| **LAPATINIB** | `CHEMBL554` | No | **0.9988** | 0.4543 | 0.873 |
| **MOBOCERTINIB** | `CHEMBL4650319` | No | **0.9898** | 0.4695 | 0.895 |
| **BRIGATINIB** | `CHEMBL3545311` | Yes | **0.9817** | 0.6546 | 1.000 |
| **LAZERTINIB** | `CHEMBL4558324` | Yes | **0.9660** | 0.4834 | 1.000 |
| **DACOMITINIB** | `CHEMBL2105719` | Yes | **0.9638** | 0.6947 | 1.000 |
| **NERATINIB** | `CHEMBL180022` | No | **0.9638** | 0.4402 | 0.857 |
| **GEFITINIB** | `CHEMBL939` | No | **0.9542** | 0.8057 | 0.919 |
| **OSIMERTINIB** | `CHEMBL3353410` | No | **0.9496** | **0.3379** | 1.000 |
| **AFATINIB** | `CHEMBL1173655` | Yes | **0.9432** | 0.6944 | 1.000 |
| **OLMUTINIB** | `CHEMBL3786343` | Yes | **0.8099** | 0.5942 | 1.000 |
| **ERLOTINIB** | `CHEMBL553` | No | **0.8061** | **0.3829** | 0.904 |
| **VANDETANIB** | `CHEMBL24828` | Yes | **0.6174** | 0.7224 | 1.000 |
| TUCATINIB *(HER2-selective)* | `CHEMBL3989868` | Yes | 0.3295 | 0.4625 | 0.516 |

Notably, the hERG model also separates lower-QT-risk third-generation **osimertinib** ($P(\text{hERG}) = 0.338$) from higher-QT-liability **vandetanib** ($0.722$, black-box QT prolongation warning) and **gefitinib** ($0.806$).

---

## 6. Top Safe Novel Drug-Repurposing Candidates

Filtering out all EGFR training compounds and known EGFR-class drugs, and requiring $P(\text{EGFR}) \ge 0.50$, $P(\text{hERG}) < 0.50$, **zero PAINS/Brenk alerts**, and applicability-domain similarity ($\text{Tanimoto} \ge 0.25$) surfaces **7 high-priority approved drugs**:

| Rank | Drug Name | ChEMBL ID | Approved Year | $P(\text{EGFR})$ | $P(\text{hERG})$ | Repurposing Score | Max Tanimoto | QED | Medicinal Chemistry Rationale |
| :---: | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | **AVATROMBOPAG** | `CHEMBL2103883` | 2018 | **0.622** | 0.360 | **0.398** | 0.252 | 0.296 | TPO receptor agonist; halogenated chloropyridine-thiazole amide with low hERG risk (carries acidic carboxylate) |
| 2 | **ENCORAFENIB** | `CHEMBL3301612` | 2018 | **0.550** | 0.313 | **0.378** | 0.308 | 0.372 | BRAF kinase inhibitor (aminopyrimidine hinge motif; clinically paired with EGFR blockade in *BRAF*-mutant CRC) |
| 3 | **AVANAFIL** | `CHEMBL1963681` | 2011 | **0.504** | **0.311** | **0.347** | 0.327 | 0.420 | Non-oncology PDE5 inhibitor sharing a chloro-benzylamino-pyrimidine core with EGFR kinase scaffolds |
| 4 | **PRALSETINIB** | `CHEMBL4582651` | 2020 | **0.517** | 0.347 | **0.338** | 0.269 | 0.307 | RET kinase inhibitor with aminopyrimidine-pyrazole hinge binder |
| 5 | **IDELALISIB** | `CHEMBL2216870` | 2014 | **0.508** | 0.375 | **0.317** | 0.296 | **0.453** | PI3K$\delta$ inhibitor featuring a fluorinated quinazolinone-purine hinge-binding scaffold |
| 6 | **BELUMOSUDIL** | `CHEMBL2005186` | 2021 | **0.506** | 0.375 | **0.316** | 0.417 | 0.327 | ROCK2 inhibitor built directly on an **anilino-quinazoline** core closely homologous to 1st-gen EGFR inhibitors |
| 7 | **ABEMACICLIB** | `CHEMBL3301610` | 2017 | **0.557** | 0.461 | **0.301** | **0.524** | 0.381 | Breast-cancer CDK4/6 inhibitor with a fluorinated 2-aminopyrimidine scaffold (highest structural overlap with EGFR actives) |

![Repurposing Landscape](figures/repurposing_landscape.png)

![Top Repurposing Candidates 2D Structures](figures/top_repurposing_candidates_grid.png)

---

## 7. Next Validation Steps (Recommended for Translational Follow-Up)
1. **3D Structure-Based Docking:** Dock the 7 candidates into wild-type and mutant EGFR kinase domains (e.g., PDB `1M17` erlotinib-bound / `4WKQ` / `T790M`) using AutoDock Vina / `smina` to verify ATP-pocket hinge hydrogen bonding.
2. **Selectivity & Mutant Profiling:** Extend the pipeline to EGFR double/triple mutants (`T790M`, `C797S`) and compare against M42 oncology genomic biomarker cohorts (e.g., NSCLC and breast cancer).
3. **Experimental Assay Confirmation:** Validate top non-oncology and cross-kinase repurposing hits (**belumosudil**, **avanafil**, **abemaciclib**, **encorafenib**) in biochemical EGFR kinase assays and hERG patch-clamp follow-ups.
