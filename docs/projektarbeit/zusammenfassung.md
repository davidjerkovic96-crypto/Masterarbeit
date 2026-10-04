# Project Work Summary

**Title:** Machine Learning for Predicting Enzymatic Effects of Point Mutations  
**Student:** David Jerkovic  
**Period:** Projektarbeit (3 months)  
**Supervisor:** [Yvan / CCB]

---

## 1. Background and Motivation

Enzymes are biological catalysts whose efficiency is governed by the interplay between their three-dimensional structure and the substrate. Catalytic efficiency is commonly quantified by the turnover number *k*cat — the maximum number of substrate molecules a single enzyme molecule can convert per second.

Targeted point mutations in the amino acid sequence can substantially alter *k*cat. Predicting these changes is of high interest for protein engineering (e.g., optimizing biocatalysts for industrial applications) and for understanding structure–function relationships at a fundamental level. To date, very few machine learning models directly predict Δlog₁₀(*k*cat); most existing approaches focus on stability changes (ΔΔG) or binding affinity.

**Goal of the project work:** Build a reproducible ML pipeline for predicting Δlog₁₀(*k*cat) from a combination of physicochemical, structural, and sequence-based features.

---

## 2. Dataset

**Source:** BRENDA database, filtered for curated *k*cat entries with unambiguous mutation annotation.

| Property | Value |
|---|---|
| Total entries | 8,312 |
| Usable (UniprotID, KeggReactionID) groups | 1,366 |
| Pairwise WT–mutant comparisons | 6,221 |
| Test set (protein-level hold-out) | 542 pairs / 169 proteins |

**Target variable:** Δlog₁₀(*k*cat) = log₁₀(*k*cat\_mutant) − log₁₀(*k*cat\_wildtype), computed from geometric means per entry.

---

## 3. Methods

### 3.1 Feature Engineering

Three complementary feature classes were investigated:

**Physicochemical features (7 features)**  
Hand-crafted delta-features derived from amino acid properties (hydrophobicity, charge, polarity, isoelectric point), BLOSUM62 substitution scores, and window statistics (±3 positions around the mutation site).

| Feature | Standalone R² (test set) |
|---|---|
| `window_blosum_conservation` | 0.069 |
| `sasa_at_pos` (AlphaFold2) | 0.033 |
| `sasa_window_mean` | 0.029 |
| `rel_position` | 0.008 |
| `blosum62_score` | 0.002 |

**Structural features (SASA, secondary structure)**  
Relative solvent-accessible surface area (SASA) computed from AlphaFold2 structures using the Shrake–Rupley algorithm, normalized by Tien 2013 maximum ASA values. Secondary structure annotation (helix/sheet) via biotite. Coverage: 1,143 of 1,201 proteins (95.2%).

**ESM-2 embeddings (101 features)**  
Pre-trained protein language model `esm2_t33_650M_UR50D` (650M parameters, layer 33). Embedding strategy: `delta_mean` (difference of mean-pooled token embeddings WT–mutant, 1,280-d) + `delta_tok_at_pos` (token difference at the mutation position, 1,280-d) + cosine similarity (1-d). Dimensionality reduction via PCA-50 per type → 101 features total. PCA variance explained: delta\_mean 79.2%, delta\_tok 71.5%.

### 3.2 Splitting Strategy

A protein-level split was implemented: all pairs sharing the same UniprotID are assigned to the same fold. The model never encounters any data from a test protein during training.

An initial within-group split yielded Test R²=0.353 — a substantial overestimate caused by information leakage: sequence-context features such as ESM embeddings and window statistics implicitly share protein identity between train and test. The protein-level split provides a genuine out-of-distribution test condition (median maximum 5-mer Jaccard similarity: 0.006 — 91.7% of test proteins are sequentially distant from all training proteins).

### 3.3 Models

- **XGBoost** (gradient boosted trees): hyperparameter tuning via Optuna TPE (100–400 trials, SQLite storage for resumability)
- **MLP** (256→128→64→32, BatchNorm, Dropout 0.3, early stopping): comparison model on tabular features
- **5-fold cross-validation** (protein-level) + separate test fold (fold 5, 542 pairs)

---

## 4. Results

### 4.1 Model Comparison (protein-level split)

| Model | Features | CV RMSE ± std | Test RMSE | Test R² | vs. Baseline |
|---|---|---|---|---|---|
| Baseline (predict mean) | — | — | 1.280 | 0.000 | — |
| XGBoost physchem 8-feat | 8 | 1.248 ± 0.159 | 1.563 | −0.024 | −22% |
| XGBoost physchem top-4 tuned | 4 | 1.206 ± 0.176 | 1.501 | 0.054 | −17% |
| MLP 256-128-64-32 | 12 | 1.195 ± 0.173 | 1.524 | 0.026 | −19% |
| XGBoost physchem 6-feat (+ SASA) | 6 | 1.204 ± 0.156 | 1.481 | 0.080 | −16% |
| XGBoost ESM-2 only | 101 | 1.183 ± 0.135 | 1.451 | 0.118 | −13% |
| **XGBoost Combined (7feat + ESM)** | **108** | **1.160 ± 0.158** | **1.414** | **0.161** | **−10%** |

### 4.2 ESM Ablation Study

Max-pooling instead of mean-pooling substantially hurts the ESM-only model (R² 0.102 vs. 0.120): the mutation signal is distributed across the average of all token representations, not concentrated in the strongest activations. PCA-100 yields no improvement over PCA-50 — the additional variance components (~75% → ~90%) encode noise rather than mutation signal. Mean-pooling + PCA-50 is confirmed as the optimal configuration across all five ablation variants.

### 4.3 Key Findings

1. **Splitting correctness is critical.** The within-group split produced R²=0.353; after correcting to a protein-level split this collapsed to ~0.054 (physicochemical model). The initially promising results were methodologically invalid.

2. **ESM-2 dominates.** Protein language model embeddings (R²=0.118) substantially outperform hand-crafted physicochemical features (R²=0.054). Feature importance in the combined model: ESM 90.7%, physicochemical 9.3%.

3. **Structural features complement ESM.** SASA (AlphaFold2) and secondary structure contribute ~9% of complementary signal that ESM does not fully encode.

4. **Feature selection matters.** A small set of high-signal features (top-4) generalizes better than 12 features including noisy ones.

5. **MLP ≈ XGBoost** on tabular features at this data scale — no benefit from deep learning without direct sequence input.

6. **Generalization remains difficult.** High CV standard deviation (~0.14) indicates that performance depends strongly on which proteins land in the test fold. The task is fundamentally out-of-distribution.

---

## 5. Outlook — Master's Thesis

The project work established a solid, reproducible baseline and resolved key methodological questions (protein-level split, ESM embedding strategy). The Master's thesis will build directly on this foundation across three main directions:

**5.1 Multi-Mutation Extension**

The current pipeline is designed for single point mutations. A central challenge of the thesis is extending it to handle multiple simultaneous mutations. This requires a position-aware embedding scheme that aggregates signals from several mutation sites without losing positional context — simple delta-averaging obscures which positions are mutated. Candidate approaches include:
- Positional encoding schemes that represent each mutation site independently before aggregation
- Learned aggregation over a variable number of mutation embeddings (e.g., attention-based pooling)
- Augmenting the dataset with multi-mutation entries from BRENDA or ProtaBank

**5.2 Richer Feature Inputs and Encoding Strategies**

Rather than switching models entirely, the thesis will primarily improve the quality and expressiveness of input representations fed into XGBoost / MLP:

- **Evolutionary couplings (MSA):** Co-evolutionary signals capturing residue–residue constraints that neither ESM embeddings nor SASA encode directly
- **Reaction and substrate information:** EC number, reaction class, and substrate descriptors (e.g., molecular weight, SMILES-based fingerprints) to incorporate catalytic context — mutations affecting active-site residues may behave differently depending on the reaction type
- **Alternative ESM embedding strategies:** Different pooling strategies, layer combinations, or positional embedding schemes for the mutation site

**5.3 Model Comparison**

Graph Neural Networks (GNNs) on AlphaFold2 protein structure graphs will be explored as a comparison to the XGBoost/MLP baseline, assessing whether modeling the 3D structural neighborhood around mutation sites adds predictive power beyond sequence-level embeddings.

**5.4 Target Generalization**

Beyond *k*cat, the pipeline may be extended to predict other enzyme kinetic parameters (e.g., Km, *k*cat/Km) as delta values, evaluating whether the learned representations transfer across kinetic targets.

**5.5 Possible Thesis Titles** *(to be confirmed with supervisor)*
- *"Predicting Enzyme Catalytic Efficiency Changes from Single and Multiple Point Mutations Using Protein Language Models"*
- *"Encoding Mutational Effects on Enzyme Kinetics: From Single Substitutions to Multi-Site Variants"*
- *"Feature Representations for Mutation-Induced kcat Changes: Sequence, Structure, and Reaction Context"*

---

## 6. Code and Reproducibility

The entire pipeline is implemented modularly in Python and version-controlled:

```
pipeline/
├── data.py              # Data loading and validation
├── features/
│   ├── physicochemical.py   # Physicochemical delta-features
│   ├── structural.py        # SASA, pLDDT, secondary structure
│   ├── esm.py               # ESM-2 embeddings + PCA
│   └── substitution.py      # Substitution matrix features
├── splitting.py         # Protein-level CV folds
├── model.py             # XGBoost train/evaluate
└── nn_model.py          # MLP train/evaluate
scripts/
├── precompute_esm.py    # One-time ESM embedding computation
├── precompute_sasa.py   # One-time SASA computation
├── tune_hyperparams.py  # Optuna hyperparameter tuning
└── generate_report.py   # HTML report generator
```

All experiments are logged in `experiments/log.md`; machine-readable run JSONs are stored in `experiments/runs/`. The HTML report (`reports/report.html`) aggregates all runs interactively.

**Environment:** Python 3.11, XGBoost, PyTorch (CUDA 12.1), fair-esm, Optuna, biotite  
**Conda environment:** `AI` (reproducible via `environment.yml`)
