"""
generate_report.py — save experiment runs as JSON and generate an HTML comparison report.
"""
import base64
import io
import json
import os
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RUNS_DIR = Path(__file__).parent.parent / "reports" / "runs"
REPORT_PATH = Path(__file__).parent.parent / "reports" / "report.html"

# Add an entry here whenever a new feature is created.
# The report's "Features used" card is built dynamically from this dict.
FEATURE_DESCRIPTIONS: dict[str, str] = {
    "delta_hydro": (
        "Change in amino acid hydrophobicity (Kyte &amp; Doolittle 1982). "
        "Hydrophobic residues prefer the protein core; hydrophilic ones face solvent. "
        "Sign: WT &minus; mutant."
    ),
    "delta_volume": (
        "Change in side-chain volume (&#197;<sup>3</sup>, Zamyatnin 1972). "
        "Large &rarr; small substitutions free up space; small &rarr; large may cause steric clash."
    ),
    "delta_charge": (
        "Change in net charge at pH&nbsp;7 (K,&nbsp;R&nbsp;=&nbsp;+1; D,&nbsp;E&nbsp;=&nbsp;&minus;1; "
        "H&nbsp;&approx;&nbsp;+0.1). Affects active-site electrostatics."
    ),
    "rel_position": (
        "Mutation position / sequence length, normalised to [0,&nbsp;1]. "
        "A weak positional proxy; residues near the active site tend to have larger effects."
    ),
    "blosum62_score": (
        "BLOSUM62 substitution score for the WT&rarr;mutant amino acid change. "
        "Negative values indicate evolutionarily disfavoured substitutions; "
        "0 is returned for synonymous mutations (WT&nbsp;=&nbsp;mut)."
    ),
    "window_mean_hydrophobicity": (
        "Mean Kyte-Doolittle hydrophobicity of the &plusmn;3 residue window around the "
        "mutation site (excluding the site itself). Captures the local hydrophobic environment."
    ),
    "window_mean_charge": (
        "Mean charge of the &plusmn;3 residue window (+1&nbsp;for R/K, &minus;1&nbsp;for D/E, "
        "0 otherwise). Reflects the local electrostatic context of the mutation."
    ),
    "window_blosum_conservation": (
        "Mean BLOSUM62 diagonal score (aa&rarr;aa self-substitution) for the &plusmn;3 window. "
        "Higher values indicate a more evolutionarily conserved neighbourhood, "
        "which often correlates with functional importance."
    ),
}


# ---------------------------------------------------------------------------
# Save a single run
# ---------------------------------------------------------------------------

def save_run_json(config: dict, cv_results: list, test_metrics: dict,
                  final_model, per_feat_r2: dict) -> Path:
    """Persist one experiment run as a timestamped JSON file.

    Parameters
    ----------
    config       : CONFIG dict from src/config.py
    cv_results   : list of per-fold dicts returned by train_cv()
    test_metrics : dict returned by train_final()
    final_model  : fitted XGBRegressor (used to extract feature importances)
    per_feat_r2  : dict returned by per_feature_r2()

    Returns the path of the written JSON file.
    """
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    run_name = config.get("run_name", "unnamed")
    filename = RUNS_DIR / f"{timestamp}_{run_name}.json"

    cv_df = pd.DataFrame(cv_results)
    cv_summary = {
        "per_fold": cv_results,
        "mean": {col: float(cv_df[col].mean()) for col in ["rmse", "mae", "r2"]},
        "std":  {col: float(cv_df[col].std())  for col in ["rmse", "mae", "r2"]},
    }

    # XGBoost feature importances (gain)
    feature_importance = {}
    if hasattr(final_model, "feature_importances_"):
        feature_cols = config.get("feature_cols", [])
        for feat, imp in zip(feature_cols, final_model.feature_importances_):
            feature_importance[feat] = float(imp)

    payload = {
        "run_name": run_name,
        "timestamp": timestamp,
        "config": {
            "feature_cols": config.get("feature_cols", []),
            "model": config.get("model", {}),
            "seed": config.get("seed"),
            "n_folds": config.get("n_folds"),
            "test_fold": config.get("test_fold"),
        },
        "cv_metrics": cv_summary,
        "test_metrics": test_metrics,
        "feature_importance": feature_importance,
        "per_feature_r2": per_feat_r2,
    }

    with open(filename, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"Run saved -> {filename}")
    return filename


# ---------------------------------------------------------------------------
# HTML report generation helpers
# ---------------------------------------------------------------------------

def _feature_card_html(feature_cols: list[str]) -> str:
    """Build the 'Features used in this run' card dynamically from FEATURE_DESCRIPTIONS."""
    rows = ""
    for feat in feature_cols:
        desc = FEATURE_DESCRIPTIONS.get(feat, "<em>No description registered.</em>")
        rows += f"      <tr><td>{feat}</td><td>{desc}</td></tr>\n"
    return (
        '<div class="info-card">\n'
        "    <h3>Features used in this run</h3>\n"
        "    <table>\n"
        f"{rows}"
        "    </table>\n"
        "  </div>"
    )


def _fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()


def _summary_table_html(runs: list[dict]) -> str:
    rows = []
    for r in runs:
        tm = r.get("test_metrics", {})
        cv = r.get("cv_metrics", {}).get("mean", {})
        rows.append({
            "Run": r.get("run_name", "?"),
            "Timestamp": r.get("timestamp", "?"),
            "Test RMSE": f"{tm.get('rmse', float('nan')):.4f}",
            "Test MAE":  f"{tm.get('mae',  float('nan')):.4f}",
            "Test R²":   f"{tm.get('r2',   float('nan')):.4f}",
            "CV RMSE":   f"{cv.get('rmse', float('nan')):.4f}",
            "CV MAE":    f"{cv.get('mae',  float('nan')):.4f}",
            "CV R²":     f"{cv.get('r2',   float('nan')):.4f}",
        })
    df = pd.DataFrame(rows)
    return df.to_html(index=False, border=0, classes="metrics-table")


def _bar_chart_b64(values: dict, title: str, xlabel: str) -> str:
    fig, ax = plt.subplots(figsize=(6, 3))
    keys = list(values.keys())
    vals = [values[k] for k in keys]
    bars = ax.barh(keys, vals, color="steelblue", edgecolor="black")
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    plt.tight_layout()
    b64 = _fig_to_base64(fig)
    plt.close(fig)
    return b64


def _trend_chart_b64(runs: list[dict]) -> str:
    if len(runs) < 2:
        return ""
    timestamps = [r.get("timestamp", "") for r in runs]
    test_rmse = [r.get("test_metrics", {}).get("rmse", np.nan) for r in runs]
    cv_rmse   = [r.get("cv_metrics", {}).get("mean", {}).get("rmse", np.nan) for r in runs]

    fig, ax = plt.subplots(figsize=(8, 3))
    x = range(len(runs))
    ax.plot(x, test_rmse, marker="o", label="Test RMSE")
    ax.plot(x, cv_rmse,   marker="s", label="CV RMSE (mean)")
    ax.set_xticks(list(x))
    ax.set_xticklabels([r.get("run_name", str(i)) for i, r in enumerate(runs)],
                       rotation=30, ha="right")
    ax.set_ylabel("RMSE")
    ax.set_title("RMSE across runs")
    ax.legend()
    plt.tight_layout()
    b64 = _fig_to_base64(fig)
    plt.close(fig)
    return b64


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def generate_html_report(output_path: str | Path = REPORT_PATH) -> Path:
    """Read all JSON runs and write a self-contained HTML report.

    Returns the path of the written HTML file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    run_files = sorted(RUNS_DIR.glob("*.json"), reverse=True)
    if not run_files:
        print("No run files found — nothing to report.")
        return output_path

    runs = []
    for f in run_files:
        with open(f) as fh:
            runs.append(json.load(fh))

    # Latest run for charts
    latest = runs[0]

    table_html = _summary_table_html(runs)

    latest_feature_cols = latest.get("config", {}).get("feature_cols", [])
    feature_card = _feature_card_html(latest_feature_cols)

    feat_imp = latest.get("feature_importance", {})
    feat_r2  = latest.get("per_feature_r2", {})

    feat_imp_b64 = _bar_chart_b64(feat_imp, "Feature Importance (gain) — latest run", "Importance") if feat_imp else ""
    feat_r2_b64  = _bar_chart_b64(feat_r2,  "Per-feature R² (linear) — latest run",   "R²")         if feat_r2  else ""
    trend_b64    = _trend_chart_b64(list(reversed(runs)))

    def img_tag(b64: str) -> str:
        return f'<img src="data:image/png;base64,{b64}" style="max-width:100%;">' if b64 else "<p><em>No data</em></p>"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Experiment Report</title>
<style>
  body {{ font-family: Arial, sans-serif; margin: 2rem auto; max-width: 1100px; background: #f8f9fa; color: #212529; }}
  h1, h2, h3 {{ color: #343a40; }}
  h2 {{ margin-top: 2rem; border-bottom: 2px solid #dee2e6; padding-bottom: 0.3rem; }}
  .metrics-table {{ border-collapse: collapse; width: 100%; margin-bottom: 1.5rem; background: #fff; font-size: 0.9rem; }}
  .metrics-table th, .metrics-table td {{ border: 1px solid #dee2e6; padding: 0.45rem 0.75rem; text-align: right; }}
  .metrics-table th {{ background: #495057; color: #fff; text-align: center; }}
  .metrics-table tr:nth-child(even) {{ background: #f2f2f2; }}
  .charts {{ display: flex; flex-wrap: wrap; gap: 1rem; }}
  .chart-box {{ background: #fff; padding: 1rem; border-radius: 4px; box-shadow: 0 1px 3px rgba(0,0,0,.15); }}
  .info-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin-bottom: 1.5rem; }}
  .info-card {{ background: #fff; border-radius: 4px; padding: 1rem 1.25rem; box-shadow: 0 1px 3px rgba(0,0,0,.12); }}
  .info-card h3 {{ margin: 0 0 0.6rem; font-size: 1rem; color: #495057; }}
  .info-card table {{ width: 100%; border-collapse: collapse; font-size: 0.875rem; }}
  .info-card td {{ padding: 0.25rem 0.4rem; vertical-align: top; }}
  .info-card td:first-child {{ font-weight: bold; white-space: nowrap; color: #343a40; width: 35%; }}
  .info-card td:last-child {{ color: #555; }}
  .info-card tr {{ border-bottom: 1px solid #f0f0f0; }}
  .tag {{ display: inline-block; background: #e9ecef; border-radius: 3px; padding: 0 5px; font-family: monospace; font-size: 0.85em; }}
  p.meta {{ color: #6c757d; font-size: 0.9rem; margin-bottom: 0.5rem; }}
</style>
</head>
<body>
<h1>kcat Mutation Prediction &mdash; Experiment Report</h1>
<p class="meta">Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")} &nbsp;|&nbsp; {len(runs)} run(s) found</p>

<h2>Background</h2>
<p>This project predicts how point mutations change enzyme catalytic activity (k<sub>cat</sub>).
The target is <strong>&#916;log&#8321;&#8320;(k<sub>cat</sub>) = log&#8321;&#8320;(k<sub>cat</sub><sup>mut</sup>) &minus; log&#8321;&#8320;(k<sub>cat</sub><sup>wt</sup>)</strong>.
Values near 0 mean the mutation has little effect; large negative values mean the mutation strongly reduces activity.</p>

<div class="info-grid">
  {feature_card}
  <div class="info-card">
    <h3>Metrics glossary</h3>
    <table>
      <tr><td>RMSE</td><td>Root Mean Squared Error. Same unit as the target (log&#8321;&#8320; k<sub>cat</sub>). Lower is better. Naive baseline (predict training mean): ~1.28.</td></tr>
      <tr><td>MAE</td><td>Mean Absolute Error. Average absolute deviation. More robust to outliers than RMSE. Lower is better.</td></tr>
      <tr><td>R&#178;</td><td>Coefficient of determination. Fraction of variance explained. 0 = no better than predicting the mean; 1 = perfect. Negative values are possible.</td></tr>
      <tr><td>CV RMSE</td><td>Cross-validation RMSE averaged across the 5 folds. Estimates generalisation without touching the test set.</td></tr>
      <tr><td>Test RMSE</td><td>RMSE on the held-out test fold (fold 5, ~542 samples). The definitive number for comparing runs.</td></tr>
      <tr><td>Feat. importance</td><td>XGBoost gain: average loss reduction when a feature is used to split. Higher = more useful to the tree ensemble.</td></tr>
      <tr><td>Per-feat. R&#178;</td><td>R&#178; of a univariate linear regression (one feature at a time) on the test set. Shows the standalone linear signal each feature carries.</td></tr>
    </table>
  </div>
</div>

<h2>Summary Table (newest first)</h2>
{table_html}

<h2>Charts &mdash; Latest Run: <em>{latest.get("run_name", "?")}</em></h2>
<div class="charts">
  <div class="chart-box">{img_tag(feat_imp_b64)}</div>
  <div class="chart-box">{img_tag(feat_r2_b64)}</div>
</div>

<h2>Metric Trend Across Runs</h2>
<div class="chart-box" style="display:inline-block;">
  {img_tag(trend_b64)}
</div>
</body>
</html>"""

    output_path.write_text(html, encoding="utf-8")
    print(f"Report written -> {output_path}")
    return output_path
