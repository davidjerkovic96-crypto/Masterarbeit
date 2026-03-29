# Experiment-Übersicht

> Zuletzt aktualisiert: 2026-03-29 | Details in `experiments/log.md` | Aktualisieren via `/thesis experiment_overview`

## Chronologie

| Datum | Run | Features | Test RMSE | Test R² | Kernbeobachtung |
|-------|-----|----------|-----------|---------|-----------------|
| 2026-03-20 | physchem_tuned (within-group split) | 8 | 1.091 | 0.353 | Baseline — aufgebläht durch leaky split |
| 2026-03-25 | physchem 8feat (protein-level) | 8 | 1.563 | −0.024 | Ehrliche Baseline: Physchem generalisiert kaum |
| 2026-03-25 | physchem 12feat tuned | 12 | 1.521 | 0.030 | Neue Features helfen minimal |
| 2026-03-25 | MLP 256-128-64-32 | 12 | 1.524 | 0.026 | MLP ≈ XGBoost auf tabellarischen Features |
| 2026-03-25 | physchem top-4 tuned | 4 | 1.501 | 0.054 | Feature-Selektion: weniger ist mehr |
| 2026-03-25 | ESM-2 only | 101 | 1.450 | 0.118 | ESM deutlich besser als Physchem |
| 2026-03-25 | Combined 7feat+ESM | 105 | 1.427 | 0.146 | Combined bestes Modell |
| 2026-03-26 | physchem + SASA | 6 | 1.481 | 0.080 | SASA bringt strukturellen Kontext |
| 2026-03-26 | Combined 7feat+ESM (structural) | 108 | 1.414 | 0.161 | **Aktuell bestes Modell** |

## Key Findings

1. **Splitting-Korrektheit ist entscheidend:** Within-group → protein-level Split deckt Informationsleckage auf (R²: 0.353 → ~0.073)
2. **ESM-2 dominiert:** Sequenzkontext schlägt handgefertigte biochemische Features klar
3. **Strukturfeatures helfen:** SASA und Secondary Structure tragen über ESM hinaus bei
4. **Feature-Selektion:** Weniger Features mit positivem Signal > viele Features mit Rauschen
5. **MLP ≈ XGBoost** auf diesem tabellarischen Feature-Set

## Offene Fragen / Nächste Schritte

- Hyperparameter-Tuning für Combined (7feat + ESM 108 Features)
- Analyse: Welche Pair-Types (wt_mut vs mut_mut) profitieren mehr von ESM?
- Mehr PCA-Dimensionen testen (z.B. 100 statt 50)
- Ensemble: Average-Prediction aus Physchem-Modell + ESM-Modell
