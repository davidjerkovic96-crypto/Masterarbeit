# kcat Mutation Prediction

Predicts how amino acid point mutations change enzyme catalytic activity.
**Target**: `delta_log10kcat` = log₁₀(kcat_mutant) − log₁₀(kcat_wildtype)

**Current run** (physicochemical + substitution features, XGBoost):
CV RMSE ≈ 1.12 · Test RMSE ≈ 1.20 · CV R² ≈ 0.15
(naive baseline — always predict mean — gives RMSE ≈ 1.28)

---

## Project layout

```
data/                     raw dataset (df_kcat_final.pkl, 8 312 entries)
notebooks/
  main.ipynb              thin orchestration — run this
  mutation_dataset.ipynb  original backup, do not edit
src/
  config.py               all settings in one CONFIG dict
  data.py                 load_dataset(), parse_and_validate_kcat()
  features/
    classification.py     classify_entries()  — WT vs mutant labelling
    physicochemical.py    build_pairs(), compute_delta_features()
    substitution.py       add_substitution_features()  — BLOSUM62 + window features
  splitting.py            build_within_group_cv_folds()
  model.py                train_cv(), train_final(), per_feature_r2()
scripts/
  generate_report.py      save_run_json(), generate_html_report()
reports/
  runs/                   one JSON file per experiment run
  report.html             auto-generated comparison report (open in browser)
models/                   save trained model files here
```

---

## Quickstart

```bash
# 1. Activate environment
conda activate AI

# 2. Open the notebook
cd notebooks/
jupyter lab main.ipynb
# Run all cells — report is written to reports/report.html
```

---

## How to run an experiment

1. **Edit `src/config.py`** — change `run_name`, hyperparameters, or `feature_cols`.
2. Run all cells in `notebooks/main.ipynb`.
3. Open `reports/report.html` — new run appears at the top of the comparison table.

Each run is saved as a JSON in `reports/runs/` and is preserved across re-runs.

---

## How to add new features

### Option A — add a column to `pairs_df`

Edit `src/features/physicochemical.py`:

```python
# In compute_delta_features(), add to the returned Series:
"my_new_feature": some_calculation(row),
```

Then add `"my_new_feature"` to `feature_cols` in `src/config.py`.

### Option B — add a new feature module

`src/features/substitution.py` is a real example of this pattern (BLOSUM62 + sequence window).
To add another module (e.g. ESM-2 embeddings):

1. Create `src/features/esm2.py` with `add_esm2_features(pairs_df) -> pd.DataFrame`.
2. Import and call it in `notebooks/main.ipynb` after the existing `add_substitution_features` line.
3. Add the new column names to `feature_cols` in `src/config.py`.
4. Add a description for each new column to `FEATURE_DESCRIPTIONS` in `scripts/generate_report.py`
   so the HTML report documents them automatically.

---

## How to change the model

`src/model.py` uses XGBoost. To swap or extend:

- Hyperparameters live in `CONFIG["model"]` in `src/config.py`.
- To use a different model, replace `_make_model()` in `src/model.py`.
  The rest of `train_cv` / `train_final` works with any sklearn-compatible estimator.
- `per_feature_r2()` is always linear regression — no need to change it.

---

## Data notes

- **`Mutation` column** is a `frozenset`. Wildtype = `frozenset()` (displays as `()`).
  Point mutations match `[A-Z]\d+[A-Z]`, e.g. `R276A`.
- **Splitting**: within-group round-robin. Each (UniprotID, KeggReactionID) group
  distributes its mutants evenly across 6 splits (folds 0–4 = CV, fold 5 = test).
  This prevents data leakage across the same enzyme–reaction pair.
- **1 366 usable groups** (have both WT and mutant) → **6 221 WT–mutant pairs**.
