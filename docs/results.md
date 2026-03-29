# Finale Ergebnisse

> Stand: 2026-03-26 | Aktualisieren via `/thesis results` nach neuen Runs

## Modellvergleich (protein-level split)

| Modell | Feature-Set | Features | CV RMSE ± std | Test RMSE | Test R² |
|--------|-------------|----------|--------------|-----------|---------|
| Baseline (predict mean) | — | 0 | — | 1.280 | 0.000 |
| XGBoost | Physchem top-4 | 4 | 1.206 ± 0.176 | 1.501 | 0.054 |
| XGBoost | Physchem 7feat | 7 | 1.205 ± 0.157 | 1.486 | 0.073 |
| MLP 256-128-64-32 | Physchem 12feat | 12 | — | 1.524 | 0.026 |
| XGBoost | ESM-2 only | 101 | 1.183 ± 0.134 | 1.451 | 0.117 |
| **XGBoost** | **Combined 7feat+ESM** | **108** | **1.160 ± 0.158** | **1.414** | **0.161** |

## Feature-Importance (Combined, bestes Modell)

- ESM-2 Features: **~94%**
- Physchem Features: **~6%**

Stärkste Einzelfeatures: esm_mean_pc2, esm_tok_pc1, window_blosum_conservation, sasa_at_pos

## Interpretation

R²=0.161 bedeutet: Das Modell erklärt 16.1% der Varianz in Δlog₁₀(kcat) für **ungesehene Proteine**.

Die Aufgabe ist inhärent schwierig:
- Enzymaktivität hängt von Substratkonzentration, Puffer, Temperatur ab
- BRENDA-Datensatz hat hohe Messungenauigkeiten zwischen Labors
- Einzelne Punktmutationen haben oft entfernten oder indirekten Effekt auf aktives Zentrum

ESM-2 lernt implizit evolutionäre Constraints und funktionelle Regionen — das erklärt die Dominanz gegenüber handgefertigten Features.
