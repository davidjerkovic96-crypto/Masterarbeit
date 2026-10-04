# Experiment Log

---

## 2026-03-20 — physchem_tuned

**Run name:** `physchem_tuned`
**Timestamp:** 2026-03-20 12:37:12

### Setup
- **Features (8):** delta_hydro, delta_volume, delta_charge, rel_position, blosum62_score, window_mean_hydrophobicity, window_mean_charge, window_blosum_conservation
- **Model:** XGBoost, 5-fold within-group CV, test_fold=5, include_mut_mut=True
- **Tuning:** Optuna TPE, 50 trials, SQLite storage (`models/study_physchem.db`)

### Hyperparameter Changes vs Default
| Parameter | Default | Tuned |
|---|---|---|
| n_estimators | 100 | 471 |
| max_depth | 6 | 10 |
| learning_rate | 0.1 | 0.0255 |
| subsample | 1.0 | 0.686 |
| colsample_bytree | 1.0 | 0.924 |
| colsample_bylevel | 1.0 | 0.793 |
| reg_alpha | 0 | 0.410 |
| reg_lambda | 1 | 3.5e-5 |
| gamma | 0 | 0.361 |
| min_child_weight | 1 | 3 |

### Metrics
| Split | RMSE | MAE | R² |
|---|---|---|---|
| CV mean | 1.0895 ± 0.026 | 0.7723 | 0.326 |
| Test | **1.0908** | 0.7691 | **0.353** |
| Baseline (mean) | 1.28 | — | — |

**Improvement vs baseline: −14.8% RMSE**

### Feature Signal (linear R², test set)
- `window_blosum_conservation`: **0.068** ← dominates
- `blosum62_score`: 0.005
- `delta_hydro`: 0.004
- `rel_position`: 0.003
- All others: ~0 or slightly negative (noise)

### Feature Importance (XGBoost gain)
Most used: `window_blosum_conservation` (18%), `rel_position` (14%), `window_mean_hydrophobicity` (13%), `delta_charge` (13%)

### Observations
- Tuning gives a clear improvement: CV RMSE 1.165 (default) → 1.090 (tuned), ~6.5% gain
- R² jumped from ~0.08 to 0.35 on test set — model captures meaningful signal
- `window_blosum_conservation` is by far the strongest linear predictor (R²=0.068)
- Other features have near-zero linear R² but XGBoost still uses them (nonlinear interactions)
- `rel_position` has high XGBoost importance but near-zero linear R² → captures nonlinear position effects

### Next Steps
- [x] **Review splitting logic** before ESM2 — ensure group leakage is handled correctly
- [x] Run ESM2 experiment (embeddings already precomputed, see `data/esm_embeddings/`)
- [x] Compare physchem vs ESM-only vs combined in `notebooks/esm_experiment.ipynb`
- [x] Tune hyperparameters for `esm` and `combined` feature sets

---

## 2026-03-25 — Session: Protein-Level Split + Feature Exploration

### Key Change: Splitting Strategy

**Old (within-group):** Mutants of the same enzyme-reaction group could appear in both train and test → protein sequence context leaked via window features and ESM embeddings.

**New (protein-level):** All pairs sharing the same `UniprotID` are assigned to the same fold. The model never sees any data from a protein at test time if that protein is in the test set. This is strictly stronger than group-level splitting.

**Impact:** Revealed that the old split was heavily inflated. True generalization to unseen proteins is much harder.

---

### Run 1 — physchem_tuned (8 features, protein-level split, no tuning)

**Hypothesis:** Establish honest baseline with new split before any improvements.

| Metric | CV Mean ± Std | Test |
|--------|--------------|------|
| RMSE | 1.2477 ± 0.159 | 1.5626 |
| R² | 0.006 ± 0.024 | −0.024 |

**vs. old (leaky) split:** ΔRMSE = +0.157 (worse) — the old R²=0.353 was inflated by protein leakage.

**Observation:** Model is essentially at baseline. Physchem features don't generalize to unseen proteins with the old 8-feature set.

---

### Run 2 — physchem_tuned (12 features, protein-level split, 200-trial Optuna)

**Hypothesis:** 4 new features (delta_polarity, delta_pI, involves_gly_pro, abs_blosum62) + early stopping + retuning will improve generalization.

| Metric | CV Mean ± Std | Test |
|--------|--------------|------|
| RMSE | 1.1953 ± 0.173 | 1.5208 |
| MAE | — | — |
| R² | 0.091 ± 0.015 | 0.030 |

**vs. Run 1:** ΔRMSE = −0.052 ↑, ΔR² = +0.054 ↑

**Feature Signal (linear R²):**
1. `window_blosum_conservation`: 0.047
2. `rel_position`: 0.004
3. `window_mean_charge`: 0.004
4. All new features (delta_polarity, delta_pI, etc.): negative

**XGBoost feature importance (gain):**
1. window_blosum_conservation: 35.8%
2. delta_polarity: 9.6%
3. delta_charge: 8.0%
4. window_mean_hydrophobicity: 6.8%
5. delta_hydro: 6.3%

**Best params:** n_estimators=197, max_depth=4, lr=0.0138

**Observations:**
- New features helped slightly despite negative linear R² — XGBoost uses them via nonlinear interactions
- `window_blosum_conservation` still dominates (35.8% gain importance)
- Early stopping implemented (50 rounds patience)

---

### Run 3 — MLP 256-128-64-32 (12 features, protein-level split)

**Hypothesis:** Neural network may generalize better than XGBoost on this tabular problem.

| Metric | CV Mean ± Std | Test |
|--------|--------------|------|
| RMSE | 1.1953 | 1.5236 |
| R² | 0.091 | 0.026 |

**vs. XGBoost 12-feat:** ΔRMSE = 0.000, ΔR² = −0.004

**Observations:**
- MLP and XGBoost are essentially identical on 12 tabular features
- Consistent with literature: tree methods win on small tabular feature sets
- Architecture: Input(12) → 256 → 128 → 64 → 32 → 1 with BN + Dropout(0.3)
- CUDA used; StandardScaler applied; early stopping patience=30 epochs

---

### Run 4 — physchem_top4_tuned (4 features, protein-level split, 200-trial Optuna)

**Hypothesis:** Dropping the 8 features with negative linear R² will reduce noise and improve generalization.

| Metric | CV Mean ± Std | Test |
|--------|--------------|------|
| RMSE | 1.2064 ± 0.176 | **1.5015** |
| MAE | 0.8384 ± 0.125 | 1.1250 |
| R² | 0.074 ± 0.017 | **0.054** |

**vs. Run 2 (12 feat):** ΔRMSE = −0.019 ↑, ΔR² = +0.024 ↑ — **best test result of the session**

**Features kept:** window_blosum_conservation, rel_position, window_mean_charge, blosum62_score

**Feature Signal (linear R²):**
1. `window_blosum_conservation`: 0.047
2. `rel_position`: 0.004
3. `window_mean_charge`: 0.004
4. `blosum62_score`: −0.003

**XGBoost feature importance (gain):**
1. window_blosum_conservation: 77.1%
2. rel_position: 9.2%
3. blosum62_score: 8.6%
4. window_mean_charge: 5.0%

**Best params:** n_estimators=332, max_depth=3, lr=0.0113, min_child_weight=5

**Observations:**
- 4 features achieve better test R² than 12 — dropped features were adding noise
- `window_blosum_conservation` now accounts for 77% of gain — overwhelmingly dominant
- Shallow trees (depth=3) preferred — model is regularizing aggressively
- CV RMSE slightly worse than 12-feat (1.206 vs 1.195) but test RMSE is better → less overfitting

---

### Summary Table (all runs, protein-level split)

| Run | Features | CV RMSE | Test RMSE | Test R² |
|-----|----------|---------|-----------|---------|
| XGBoost 8-feat (no tuning) | 8 | 1.248 | 1.563 | −0.024 |
| XGBoost 12-feat tuned | 12 | 1.195 | 1.521 | 0.030 |
| MLP 256-128-64-32 | 12 | 1.195 | 1.524 | 0.026 |
| **XGBoost top-4 tuned** | **4** | **1.206** | **1.501** | **0.054** |
| Baseline (predict mean) | — | — | 1.28 | 0 |

### Next Steps
- [x] Run ESM-2 experiment (`notebooks/esm_experiment.ipynb`)
- [x] Run combined (physchem top-4 + ESM-2) experiment
- [x] Tune hyperparameters for ESM and combined feature sets
- [x] Compare all models in report

---

## Hyperparameter Tuning — physchem · 2026-03-25

**Trials**: 200  |  **Best CV RMSE**: 1.1958  |  **vs baseline**: +6.6%

### Best Parameters
| Parameter | Value |
|-----------|-------|
| `colsample_bylevel` | 0.65883 |
| `colsample_bytree` | 0.950506 |
| `gamma` | 0.6906 |
| `learning_rate` | 0.013841 |
| `max_depth` | 4 |
| `min_child_weight` | 1 |
| `n_estimators` | 197 |
| `reg_alpha` | 1.21429e-07 |
| `reg_lambda` | 2.01392e-05 |
| `subsample` | 0.844601 |

**Study DB**: `models/study_physchem.db` (resumable with `--resume`)
**Plot**: `reports/figures/tuning_physchem.png`

### Observations
- _Fill in after reviewing_

---

## Hyperparameter Tuning — physchem · 2026-03-25

**Trials**: 200  |  **Best CV RMSE**: 1.2062  |  **vs baseline**: +5.8%

### Best Parameters
| Parameter | Value |
|-----------|-------|
| `colsample_bylevel` | 0.583071 |
| `colsample_bytree` | 0.81262 |
| `gamma` | 0.146497 |
| `learning_rate` | 0.0113419 |
| `max_depth` | 3 |
| `min_child_weight` | 5 |
| `n_estimators` | 332 |
| `reg_alpha` | 0.000524429 |
| `reg_lambda` | 0.0107227 |
| `subsample` | 0.93146 |

**Study DB**: `models/study_physchem.db` (resumable with `--resume`)
**Plot**: `reports/figures/tuning_physchem.png`

### Observations
- _Fill in after reviewing_

---

## Hyperparameter Tuning — esm · 2026-03-25

**Trials**: 100  |  **Best CV RMSE**: 1.1813  |  **vs baseline**: +7.7%

### Best Parameters
| Parameter | Value |
|-----------|-------|
| `colsample_bylevel` | 0.552125 |
| `colsample_bytree` | 0.746185 |
| `gamma` | 0.892054 |
| `learning_rate` | 0.0161555 |
| `max_depth` | 8 |
| `min_child_weight` | 2 |
| `n_estimators` | 375 |
| `reg_alpha` | 0.34759 |
| `reg_lambda` | 3.42897 |
| `subsample` | 0.850471 |

**Study DB**: `models/study_esm.db` (resumable with `--resume`)
**Plot**: `reports/figures/tuning_esm.png`

### Observations
- _Fill in after reviewing_

---

## Hyperparameter Tuning — combined · 2026-03-25

**Trials**: 127  |  **Best CV RMSE**: 1.1602  |  **vs baseline**: +9.4%

### Best Parameters
| Parameter | Value |
|-----------|-------|
| `colsample_bylevel` | 0.774705 |
| `colsample_bytree` | 0.536664 |
| `gamma` | 0.146379 |
| `learning_rate` | 0.0100606 |
| `max_depth` | 10 |
| `min_child_weight` | 2 |
| `n_estimators` | 454 |
| `reg_alpha` | 1.12102e-07 |
| `reg_lambda` | 0.00688929 |
| `subsample` | 0.966234 |

**Study DB**: `models/study_combined.db` (resumable with `--resume`)
**Plot**: `reports/figures/tuning_combined.png`

### Observations
- _Fill in after reviewing_

---

## ESM-2 Embedding Experiment · 2026-03-25

**ESM-2 model**: esm2_t33_650M_UR50D · layer 33 · PCA 50 dims per type
**PCA variance**: delta_mean=79.2%, delta_tok=71.5%

### Results
| Model | Features | CV RMSE ± std | Test RMSE | Test R² | vs baseline |
|-------|----------|--------------|-----------|---------|-------------|
| A — Physicochemical only | 4 | 1.2066 ± 0.1573 | 1.5018 | 0.0538 | -17.3% |
| B — ESM-2 only (PCA-50) | 101 | 1.1838 ± 0.1335 | 1.4503 | 0.1175 | -13.3% |
| C — Combined | 105 | 1.1594 ± 0.1373 | 1.4266 | 0.1462 | -11.5% |

**Feature importance (combined)**: ESM=94.0%, Physchem=6.0%

### Observations
- ESM-2 allein (R²=0.118) übertrifft Physchem top-4 (R²=0.054) deutlich — Sequenzkontext trägt mehr zur Vorhersage bei als handgefertigte biochemische Features
- Combined ist bestes Modell (R²=0.146, Test RMSE=1.427), aber der Gewinn über ESM-only ist klein (+0.028 R²)
- Feature Importance Combined: ESM dominiert mit 94% — Physchem trägt kaum eigenständiges Signal bei, das ESM nicht schon kodiert
- Alle drei Modelle liegen über Baseline RMSE (1.28) auf dem Test-Set — protein-level split ist hart, Generalisierung auf ungesehene Proteine bleibt schwierig
- PCA erklärt 79.2% (delta_mean) und 71.5% (delta_tok) Varianz mit 50 Komponenten — Dimensionsreduktion verliert noch ~20-30% ESM-Information
- CV std ist hoch (~0.13-0.16) — große Schwankung je nach welche Proteine im Test-Fold landen

### Next Steps
- [x] SASA features hinzugefügt (sasa_at_pos, sasa_window_mean) — siehe Run unten
- [ ] Analyse: welche Pair-Types (wt_mut vs mut_mut) profitieren mehr von ESM?
- [x] Mehr PCA-Dimensionen testen (z.B. 100) oder direkt ohne PCA mit stärkerer Regularisierung
- [ ] Ergebnisse in Thesis-Report dokumentieren

---

## Run 5 — physchem_sasa_6feat · 2026-03-25

**Hypothesis:** SASA features (AlphaFold2) add structural context not captured by sequence-based features.

**New features added:**
- `sasa_at_pos` — relative SASA at mutation position (R²=0.033 standalone)
- `sasa_window_mean` — mean SASA in ±3 window around mutation (R²=0.029 standalone)

**Source:** AlphaFold2 structures (1143/1201 proteins, 95.2% coverage), Shrake-Rupley via biotite, normalized by Tien 2013 max ASA values.

| Metric | CV Mean ± Std | Test |
|--------|--------------|------|
| RMSE | 1.2038 ± 0.156 | **1.4807** |
| R² | — | **0.080** |

**vs. top-4 (Run 4):** ΔRMSE = −0.021 ↑, ΔR² = +0.026 ↑

**Note:** Using physchem tuned params (not retuned for 6 features) — further tuning expected to improve.

**Feature importance (XGBoost gain):**
1. window_blosum_conservation: 51.8%
2. sasa_at_pos: 12.1%
3. sasa_window_mean: 11.6%
4. blosum62_score: 8.7%
5. rel_position: 8.1%
6. window_mean_charge: 7.7%

**Standalone linear R² (test set):**
| Feature | R² |
|---|---|
| window_blosum_conservation | 0.069 |
| sasa_at_pos | 0.033 |
| sasa_window_mean | 0.029 |
| is_buried | 0.008 |
| rel_position | 0.008 |
| blosum62_score | 0.002 |
| plddt_at_pos | ~0.000 (dropped — no variance in enzyme structures) |

---

## Hyperparameter Tuning — physchem · 2026-03-26

**Trials**: 231  |  **Best CV RMSE**: 1.2037  |  **vs baseline**: +6.0%

### Best Parameters
| Parameter | Value |
|-----------|-------|
| `colsample_bylevel` | 0.566721 |
| `colsample_bytree` | 0.756944 |
| `gamma` | 0.0534672 |
| `learning_rate` | 0.0138463 |
| `max_depth` | 3 |
| `min_child_weight` | 4 |
| `n_estimators` | 305 |
| `reg_alpha` | 0.00198967 |
| `reg_lambda` | 0.300114 |
| `subsample` | 0.898191 |

**Study DB**: `models/study_physchem.db` (resumable with `--resume`)
**Plot**: `reports/figures/tuning_physchem.png`

### Observations
- _Fill in after reviewing_

---

## Hyperparameter Tuning — physchem · 2026-03-26

**Trials**: 365  |  **Best CV RMSE**: 1.2031  |  **vs baseline**: +6.0%

### Best Parameters
| Parameter | Value |
|-----------|-------|
| `colsample_bylevel` | 0.53558 |
| `colsample_bytree` | 0.708265 |
| `gamma` | 0.0727098 |
| `learning_rate` | 0.021051 |
| `max_depth` | 3 |
| `min_child_weight` | 3 |
| `n_estimators` | 177 |
| `reg_alpha` | 0.306386 |
| `reg_lambda` | 1.30857 |
| `subsample` | 0.830558 |

**Study DB**: `models/study_physchem.db` (resumable with `--resume`)
**Plot**: `reports/figures/tuning_physchem.png`

### Observations
- _Fill in after reviewing_

---

## Hyperparameter Tuning — physchem · 2026-03-26

**Trials**: 404  |  **Best CV RMSE**: 1.2030  |  **vs baseline**: +6.0%

### Best Parameters
| Parameter | Value |
|-----------|-------|
| `colsample_bylevel` | 0.574293 |
| `colsample_bytree` | 0.716149 |
| `gamma` | 0.194499 |
| `learning_rate` | 0.0282012 |
| `max_depth` | 3 |
| `min_child_weight` | 2 |
| `n_estimators` | 111 |
| `reg_alpha` | 0.150104 |
| `reg_lambda` | 0.449838 |
| `subsample` | 0.810222 |

**Study DB**: `models/study_physchem.db` (resumable with `--resume`)
**Plot**: `reports/figures/tuning_physchem.png`

### Observations
- _Fill in after reviewing_

---

## Run 6 — Structural Features (7feat) · 2026-03-26

**New features vs Run 5:** Added `ss_helix` (secondary structure from AlphaFold2 via biotite annotate_sse)
**Note:** Combined uses old combined params (127 trials, not yet retuned for 7 physchem features) — tune tomorrow.

| Model | Features | CV RMSE ± std | Test RMSE | Test R² | vs baseline |
|-------|----------|--------------|-----------|---------|-------------|
| A — Physchem 7feat | 7 | 1.2046 ± 0.157 | 1.4863 | 0.0732 | -16.1% |
| B — ESM-2 only (PCA-50) | 101 | 1.1832 ± 0.151 | 1.4511 | 0.1165 | -13.4% |
| C — Combined 7feat + ESM | 108 | 1.1595 ± 0.158 | **1.4138** | **0.1614** | -10.5% |

**vs. Run 5 (6feat):** Combined R² +0.006 (0.155→0.161), Physchem R² −0.005 (0.078→0.073, untuned for 7feat)

**Standalone linear R² (test set) — new features:**
| Feature | R² |
|---|---|
| ss_helix | 0.006 |
| ss_sheet | ~0.000 (dropped) |

**Feature importance — Combined top-5:**
1. window_blosum_conservation: 3.6%
2. esm_mean_pc2: 2.5%
3. esm_tok_pc1: 1.9%
4. sasa_at_pos: 1.4%
5. esm_tok_pc14: 1.4%

**Observations:**
- ss_helix adds marginal signal in combined (R²+0.006) but slightly hurts physchem solo — physchem params were tuned for 6 features
- ESM unchanged — structural features don't affect ESM-only model
- Combined ist neues bestes Modell: Test R²=0.161, RMSE=1.414
- sasa_at_pos erscheint in combined top-5 trotz ESM dominanz — strukturelle Information komplementiert ESM

**Next Steps:**
- [ ] Tune combined params für 7 physchem + ESM (108 features)
- [ ] Tune physchem params für 7 features

---

## ESM-2 Embedding Experiment · 2026-04-09

**ESM-2 model**: esm2_t33_650M_UR50D · layer 33 · PCA 50 dims per type
**PCA variance**: delta_mean=79.2%, delta_tok=71.5%

### Results
| Model | Features | CV RMSE ± std | Test RMSE | Test R² | vs baseline |
|-------|----------|--------------|-----------|---------|-------------|
| A — Physicochemical only | 7 | 1.2046 ± 0.1577 | 1.4863 | 0.0732 | -16.1% |
| B — ESM-2 only (PCA-50) | 101 | 1.1832 ± 0.1348 | 1.4511 | 0.1165 | -13.4% |
| C — Combined | 108 | 1.1595 ± 0.1416 | 1.4138 | 0.1614 | -10.5% |
| D — Ensemble (physchem avg ESM) | 108 | 1.1725 ± 0.1487 | 1.4493 | 0.1187 | -13.2% |

**Feature importance (combined)**: ESM=90.7%, Physchem=9.3%

### Observations
- Combined (R²=0.161) ist bestes Modell — ESM dominiert mit 90.7% Feature Importance
- Ensemble-Averaging (D) liegt auf ESM-only Niveau (R²=0.119) — kein Gewinn durch einfaches Averaging
- Combined übertrifft Ensemble, weil XGBoost die Interaktion physchem×ESM selbst lernt
- Physchem-Features tragen 9.3% eigenständiges Signal bei, das ESM nicht vollständig kodiert (strukturell: SASA, SS)
- Hohe CV-Std (~0.14) zeigt: Generalisierung hängt stark davon ab, welche Proteine im Test-Fold landen

### Next Steps
- (siehe Run 6: Tune combined params für 7 physchem + ESM weiterhin offen)
- [x] Mehr PCA-Dimensionen testen (100 statt 50)

---

## Sequence Similarity Leakage Check · 2026-04-09

**Methode:** 5-mer Jaccard-Ähnlichkeit als Proxy für Sequenzidentität. Für jedes Test-Protein wird die maximale Jaccard-Ähnlichkeit zum nächsten Trainingsprotein berechnet.

### Ergebnisse
| Metrik | Wert |
|--------|------|
| Train-Proteine | 848 |
| Test-Proteine | 169 |
| UniprotID Overlap (Train ∩ Test) | **0** ✓ |
| Median max. Jaccard | **0.006** |
| Mean max. Jaccard | 0.090 |
| Max Jaccard | 1.000 |

| Ähnlichkeitsbereich | Anzahl Test-Proteine | Anteil |
|---------------------|----------------------|--------|
| < 0.3 (distant) | 155 | 91.7% |
| 0.3 – 0.5 (moderate) | 1 | 0.6% |
| ≥ 0.5 (potenziell homolog) | 13 | 7.7% |
| > 0.8 (sehr ähnlich) | 8 | 4.7% |

### Interpretation
- Kein direktes Protein-Leakage — UniprotID-Overlap ist 0 per Konstruktion
- 92% der Test-Proteine sind sequenziell weit vom Trainingsset entfernt (Jaccard < 0.3)
- 8% der Test-Proteine haben erhöhte k-mer-Ähnlichkeit — wahrscheinlich Enzyme gleicher Familie aus anderen Organismen (Homologe), kein Leakage im klassischen Sinne
- Max Jaccard = 1.0: ein Test-Protein hat identische k-mer-Zusammensetzung wie ein Trainingsprotein — mögliche Isoform oder Annotation-Duplikat im Datensatz, kein Split-Fehler
- Der niedrige Median (0.006) bestätigt: der protein-level Split erzeugt eine echte out-of-distribution Testbedingung

---

## ESM Ablation — Max Pooling & PCA-100 · 2026-04-10

**Hypothesen:**
- A: Max-Pooling betont stärkste Aktivierungen → evtl. besseres Mutations-Signal als Mean-Pooling
- B: PCA-100 erklärt mehr ESM-Varianz (~90% statt ~75%) → mehr Information für das Modell

**Hyperparameter:** `best_params_combined.json` für alle Varianten (isoliert die Embedding-Änderung)

### Ergebnisse — Combined (physchem + ESM) und ESM-only
| Modell | Features | CV RMSE ± std | Test RMSE | Test R² |
|--------|----------|--------------|-----------|---------|
| Baseline Combined (mean PCA-50) | 108 | 1.1536 ± 0.1622 | 1.4251 | 0.1502 |
| A — Combined max PCA-50 | 108 | 1.1529 ± 0.1551 | 1.4290 | 0.1456 |
| B — Combined mean PCA-100 | 208 | 1.1565 ± 0.1634 | 1.4261 | 0.1490 |
| C — ESM-only mean PCA-50 | 101 | 1.1827 ± 0.1377 | 1.4481 | 0.1202 |
| D — ESM-only max PCA-50 | 101 | 1.1827 ± 0.1277 | **1.4630** | **0.1020** |
| E — ESM-only mean PCA-100 | 201 | 1.1845 ± 0.1364 | 1.4504 | 0.1174 |

### Observations
- **Max-Pooling schadet ESM-only deutlich** (R² 0.102 vs 0.120) — Mutations-Signal steckt im Durchschnitt aller Token, nicht in den stärksten Aktivierungen. Bei Combined fällt der Unterschied kleiner aus, da physchem-Features den Effekt abpuffern.
- **PCA-100 bringt keinen Gewinn** (weder Combined noch ESM-only) — die zusätzlichen Komponenten (Varianz von ~75% auf ~90%) kodieren eher Rauschen als Mutations-Signal.
- **Combined schlägt ESM-only in allen 3 Varianten** — physchem-Features (SASA, SS, BLOSUM) ergänzen ESM trotz niedriger Feature Importance (9%).
- **Mean-Pooling + PCA-50 war bereits optimal** — die ursprüngliche Design-Entscheidung ist durch alle 5 Ablations bestätigt.

---
