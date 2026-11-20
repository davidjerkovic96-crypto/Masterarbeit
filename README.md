# kcat-Mutationsvorhersage (Masterarbeit)

Vorhersage, wie Aminosäure-Punktmutationen die katalytische Aktivität von Enzymen verändern.

**Zielgröße:** `delta_log10kcat` = log₁₀(kcat_Mutante) − log₁₀(kcat_Wildtyp)
**Datensatz:** `data/df_kcat_final.pkl` — 8 312 Einträge → 6 221 WT–Mutante-Paare aus 1 366 (UniprotID, Reaktion)-Gruppen
**Split:** protein-level (alle Paare eines Proteins im selben Fold) — Folds 0–4 = CV, Fold 5 = Test (169 Proteine)

---

## Stand der Ergebnisse

Interaktives Ergebnis-Dashboard: `reports/dashboard.html` (im Browser öffnen). Vollständiges Experiment-Protokoll: `experiments/log.md`. Überblick (protein-level Split, Test-Set):

| Modell | Features | CV RMSE | Test RMSE | Test R² |
|---|---|---|---|---|
| Physchem + Struktur (XGBoost) | 7 | 1.205 | 1.486 | 0.073 |
| ESM-2 only (PCA-50) | 101 | 1.183 | 1.451 | 0.117 |
| **Combined (Physchem + ESM-2)** | **108** | **1.160** | **1.414** | **0.161** |

Wichtigste Erkenntnisse:
- Der frühere within-group Split war durch Protein-Leakage geschönt (R² 0.35 → ~0.0 nach Umstellung).
- ESM-2 liefert den größten Teil des Signals; Physchem/Struktur-Features ergänzen es messbar.
- Ablation: Mean-Pooling + PCA-50 ist optimal (Max-Pooling und PCA-100 bringen nichts).
- Leakage-Check (5-mer Jaccard): Median-Ähnlichkeit Test→Train = 0.006.

---

## Projektstruktur

```
pipeline/                    Kernlogik (wird von Notebooks & Skripten importiert)
  config.py                  zentrale Einstellungen (Features, Seed, Split)
  data.py                    1  Laden & Validieren der kcat-Werte
  features/
    classification.py        2  WT/Mutante erkennen, wt_aa / position / mut_aa
    numbering.py             2  Positionsversatz Annotation ↔ Sequenz je Protein korrigieren
    physicochemical.py       2a Paarbildung + Delta-Features
    substitution.py          2d BLOSUM62 + Sequenzfenster-Features
    structural.py            2b SASA, Sekundärstruktur (AlphaFold2)
    esm.py                   2c ESM-2 Embeddings (Delta mean/tok, cosine)
  splitting.py               3  protein-level CV-Folds
  model.py                   4  XGBoost: train_cv, train_final, evaluate
  nn_model.py                5  MLP-Variante

notebooks/
  main.ipynb                 Physchem-Pipeline (Orchestrierung)
  esm_experiment.ipynb       Physchem vs. ESM vs. Combined + Leakage-Check
  esm_ablation.ipynb         Max-Pooling / PCA-100 Ablation
  mutation_dataset.ipynb     ursprüngliches Notebook — nur Backup, nicht editieren

scripts/
  precompute_*.py            einmalige Vorberechnung (ESM, SASA, pLDDT, Sekundärstruktur)
  download_alphafold.py      AlphaFold2-Strukturen laden
  tune_hyperparams.py        Optuna-Tuning je Feature-Set
  train_nn.py                MLP trainieren
  run_combined.py            Combined-Modell (108 Merkmale) trainieren + Run-JSON schreiben
  eval_numbering_fix.py      A/B/C/D-Vergleich zur Nummerierungs-Korrektur
  build_dashboard.py         Ergebnis-Dashboard erzeugen (reports/dashboard.html)
  compute_dashboard_stats.py Daten-/Fold-/Diagnose-Statistiken fürs Dashboard
  compute_multimut_preview.py Vorschau Mehrfach-Mutanten (Kapitel 9 im Dashboard)
  generate_report.py         save_run_json() + alter HTML-Report
  generate_projektskizze.py  Projektskizze als .docx erzeugen

experiments/
  log.md                     Experiment-Log (nur lokal, nicht in Git)
  runs/                      ein JSON pro Run

reports/
  dashboard.html             Ergebnis-Dashboard (im Browser öffnen)
  dashboard_template.html    Layout des Dashboards
  dashboard_stats.json       Statistiken aus compute_dashboard_stats.py
  multimut_preview.json      Vorschau aus compute_multimut_preview.py
  report.html                alter Report (nicht mehr gepflegt)
  figures/                   alle Plots (Tuning, ESM-Vergleich, Ablation, Leakage)

docs/masterarbeit.md         gesamte Projektdoku, eine Datei (nur lokal, nicht in Git)
  projektarbeit/             Projektskizze (.docx)

archive/                     Altes / Einmal-Skripte — nicht Teil der Pipeline
data/, models/               nicht in Git (groß): Datensatz, Embeddings, Strukturen,
                             best_params_*.json, Optuna-DBs, ESM-Gewichte
```

---

## Typischer Workflow

```bash
conda activate AI

# Experiment laufen lassen
jupyter lab notebooks/esm_experiment.ipynb

# Hyperparameter tunen (speichert models/best_params_<set>.json)
python scripts/tune_hyperparams.py --feature-set combined --trials 100

# Dashboard aktualisieren → reports/dashboard.html
python scripts/build_dashboard.py
```

### Neues Feature hinzufügen
1. Funktion in passendem Modul unter `pipeline/features/` ergänzen (oder neues Modul anlegen).
2. Spaltennamen in `feature_cols` in `pipeline/config.py` eintragen.
3. Beschreibung in `FEATURE_DESCRIPTIONS` in `scripts/generate_report.py` ergänzen.
4. Run durchführen und in `experiments/log.md` dokumentieren.

---

## Einmalige Vorberechnung (nur bei neuem Rechner / neuen Daten)

```bash
python scripts/download_alphafold.py
python scripts/precompute_sasa.py
python scripts/precompute_plddt.py
python scripts/precompute_secondary_structure.py
python scripts/precompute_esm.py       # ~12 GB in data/esm_embeddings/
```

## Datenhinweise

- `Mutation` ist ein `frozenset`; Wildtyp = `frozenset()`, Punktmutation z. B. `R276A`.
- Paare: WT→Mutante (`wt_mut`) und Mutante→Mutante (`mut_mut`, über `include_mut_mut`).
