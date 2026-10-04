"""
generate_report.py — Experiment-Runs als JSON speichern und HTML-Bericht generieren.

Der HTML-Bericht enthaelt:
  - Uebersichts-Tab mit Run-Vergleich und Trend-Chart
  - Einen Tab pro Run (Metriken, Feature-Importance, CV-Details, Modell-Config)
  - Hyperparameter-Tuning-Tab (wenn best_params_*.json vorhanden)
  - Detaillierte Feature-Beschreibungen mit DE/EN-Umschalter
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


RUNS_DIR    = Path(__file__).parent.parent / "experiments" / "runs"
MODELS_DIR  = Path(__file__).parent.parent / "models"
REPORT_PATH = Path(__file__).parent.parent / "reports" / "report.html"


# ---------------------------------------------------------------------------
# Bilingual helper
# ---------------------------------------------------------------------------

def _bi(de: str, en: str) -> str:
    """Wrap text in language-toggle spans."""
    return f'<span class="de">{de}</span><span class="en">{en}</span>'


# ---------------------------------------------------------------------------
# Feature-Beschreibungen (zweisprachig)
# ---------------------------------------------------------------------------

FEATURE_DESCRIPTIONS: dict[str, dict] = {
    "delta_hydro": {
        "name":    "Δ Hydrophobizität",
        "name_en": "Δ Hydrophobicity",
        "desc": (
            "Änderung der Hydrophobizität zwischen Wildtyp- und Mutanten-Aminosäure "
            "(Kyte &amp; Doolittle, 1982). "
            "Hydrophobe Aminosäuren (z.&nbsp;B. Ile, Val, Leu) befinden sich bevorzugt im "
            "Proteininneren, hydrophile Reste (z.&nbsp;B. Asp, Glu, Lys) zeigen zur Lösung. "
            "Eine Mutation von hydrophob → hydrophil im Kernbereich destabilisiert oft die "
            "Tertiärstruktur und kann die Enzymaktivität stark reduzieren. "
            "Berechnung: Wert(WT) − Wert(Mutante)."
        ),
        "desc_en": (
            "Change in hydrophobicity between wildtype and mutant amino acid "
            "(Kyte &amp; Doolittle, 1982). "
            "Hydrophobic amino acids (e.g. Ile, Val, Leu) prefer the protein interior; "
            "hydrophilic residues (e.g. Asp, Glu, Lys) face the solvent. "
            "A hydrophobic &rarr; hydrophilic mutation in the core often destabilizes the "
            "tertiary structure and can greatly reduce enzyme activity. "
            "Calculation: value(WT) &minus; value(mutant)."
        ),
        "range":    "ca. &minus;9.0 bis +9.0",
        "range_en": "approx. &minus;9.0 to +9.0",
        "example":    "A→D: 1.8 − (−3.5) = +5.3 (hydrophobes Ala zu geladenes Asp)",
        "example_en": "A&rarr;D: 1.8 &minus; (&minus;3.5) = +5.3 (hydrophobic Ala to charged Asp)",
    },
    "delta_volume": {
        "name":    "Δ Seitenkettenvolumen",
        "name_en": "Δ Side-chain Volume",
        "desc": (
            "Änderung des Seitenkettenvolumens in Å³ (Zamyatnin, 1972). "
            "Große → kleine Substitutionen erzeugen Hohlräume im Protein (engl. <em>cavity</em>), "
            "die die Packung destabilisieren. "
            "Kleine → große Substitutionen können sterische Kollisionen mit benachbarten "
            "Resten oder dem Substrat verursachen, was besonders im aktiven Zentrum kritisch ist. "
            "Berechnung: Wert(WT) − Wert(Mutante)."
        ),
        "desc_en": (
            "Change in side-chain volume in Å³ (Zamyatnin, 1972). "
            "Large &rarr; small substitutions create cavities in the protein that destabilize packing. "
            "Small &rarr; large substitutions may cause steric clashes with neighboring residues "
            "or the substrate &mdash; especially critical near the active site. "
            "Calculation: value(WT) &minus; value(mutant)."
        ),
        "range":    "ca. &minus;170 bis +170 Å³",
        "range_en": "approx. &minus;170 to +170 Å³",
        "example":    "G→W: 60.1 − 227.8 = −167.7 (kleinstes zu größtem Seitenkettenvolumen)",
        "example_en": "G&rarr;W: 60.1 &minus; 227.8 = &minus;167.7 (smallest to largest side-chain volume)",
    },
    "delta_charge": {
        "name":    "Δ Ladung",
        "name_en": "Δ Charge",
        "desc": (
            "Änderung der Nettoladung bei pH&nbsp;7 (K,&nbsp;R&nbsp;=&nbsp;+1; "
            "D,&nbsp;E&nbsp;=&nbsp;−1; H&nbsp;≈&nbsp;+0.1; alle anderen = 0). "
            "Ladungsveränderungen im aktiven Zentrum oder an Substrat-bindenden Resten "
            "beeinflussen die Substrataffinität und Katalyse erheblich. "
            "Ein Ladungswechsel nahe dem katalytischen Triad-Mechanismus kann k<sub>cat</sub> "
            "um mehrere Größenordnungen verändern. "
            "Berechnung: Ladung(WT) − Ladung(Mutante)."
        ),
        "desc_en": (
            "Change in net charge at pH&nbsp;7 (K,&nbsp;R&nbsp;=&nbsp;+1; "
            "D,&nbsp;E&nbsp;=&nbsp;&minus;1; H&nbsp;&asymp;&nbsp;+0.1; all others = 0). "
            "Charge changes at the active site or substrate-binding residues strongly affect "
            "substrate affinity and catalysis. A charge reversal near the catalytic triad "
            "can alter k<sub>cat</sub> by several orders of magnitude. "
            "Calculation: charge(WT) &minus; charge(mutant)."
        ),
        "range":    "&minus;2 bis +2",
        "range_en": "&minus;2 to +2",
        "example":    "K→D: +1 − (−1) = +2 (positive zu negativer Ladung)",
        "example_en": "K&rarr;D: +1 &minus; (&minus;1) = +2 (positive to negative charge)",
    },
    "rel_position": {
        "name":    "Relative Mutationsposition",
        "name_en": "Relative Mutation Position",
        "desc": (
            "Position der Mutation dividiert durch die Sequenzlänge, normalisiert auf [0,&nbsp;1]. "
            "Dient als grober Proxy dafür, wo in der Primärstruktur die Mutation liegt. "
            "Aktive Zentren befinden sich häufig in bestimmten Sequenzregionen; "
            "Mutationen am N- oder C-Terminus sind oft weniger schädlich als solche im "
            "strukturellen Kern. "
            "Achtung: Dieser Feature hat in unseren Analysen wenig alleinige Erklärungskraft (R² ≈ 0), "
            "da die Sequenzposition kein direktes Maß für strukturelle Nähe zum aktiven Zentrum ist."
        ),
        "desc_en": (
            "Mutation position divided by sequence length, normalized to [0,&nbsp;1]. "
            "Serves as a rough proxy for where in the primary structure the mutation occurs. "
            "Active sites are often found in specific sequence regions; "
            "mutations near the N- or C-terminus are usually less harmful than those in the "
            "structural core. "
            "Note: this feature has little independent predictive power (R² &asymp; 0), "
            "since sequence position is not a direct measure of structural proximity to the active site."
        ),
        "range":    "0.0 bis 1.0",
        "range_en": "0.0 to 1.0",
        "example":    "Position 150 in einem 300 AS langen Protein → 0.5",
        "example_en": "Position 150 in a 300-residue protein &rarr; 0.5",
    },
    "blosum62_score": {
        "name":    "BLOSUM62-Score",
        "name_en": "BLOSUM62 Score",
        "desc": (
            "Log-Odds-Score aus der BLOSUM62-Substitutionsmatrix für den WT→Mutante-Austausch "
            "(Henikoff &amp; Henikoff, 1992). "
            "BLOSUM62 wurde aus Alignments von Proteinfamilien mit ≥62&nbsp;% Identität berechnet "
            "und kodiert, wie häufig ein Aminosäureaustausch in der Evolution beobachtet wird. "
            "Negative Werte (z.&nbsp;B. −4) signalisieren selten tolerierte, potenziell schädliche "
            "Substitutionen. Positive Werte (z.&nbsp;B. +3) bedeuten konservative, oft tolerierte Austausche. "
            "Ein BLOSUM62-Score von 0 bei WT = Mutante (synonyme Annotation)."
        ),
        "desc_en": (
            "Log-odds score from the BLOSUM62 substitution matrix for the WT&rarr;mutant exchange "
            "(Henikoff &amp; Henikoff, 1992). "
            "BLOSUM62 was computed from alignments of protein families with &ge;62&nbsp;% identity "
            "and encodes how often an amino acid exchange is observed in evolution. "
            "Negative values (e.g. &minus;4) signal rarely tolerated, potentially deleterious substitutions. "
            "Positive values (e.g. +3) indicate conservative, often tolerated exchanges. "
            "Score is 0 when WT = mutant (synonymous annotation)."
        ),
        "range":    "&minus;4 bis +11",
        "range_en": "&minus;4 to +11",
        "example":    "A→G: +0 (konservativ), W→C: −3 (selten toleriert)",
        "example_en": "A&rarr;G: +0 (conservative), W&rarr;C: &minus;3 (rarely tolerated)",
    },
    "window_mean_hydrophobicity": {
        "name":    "Fenster-Hydrophobizität (±3)",
        "name_en": "Window Hydrophobicity (±3)",
        "desc": (
            "Mittlere Kyte-Doolittle-Hydrophobizität der 6 direkten Nachbarn "
            "(3 links, 3 rechts, Mutationsposition selbst ausgeschlossen). "
            "Beschreibt das lokale Sequenzumfeld der Mutation. "
            "Eine Mutation in hydrophobem Kontext deutet auf Kernbereich-Lage hin; "
            "ein hydrophiles Umfeld deutet auf Oberflächenexposition. "
            "Dieses Feature hat in bisherigen Analysen kaum eigenständige Vorhersagekraft."
        ),
        "desc_en": (
            "Mean Kyte-Doolittle hydrophobicity of the 6 direct neighbors "
            "(3 left, 3 right; mutation position excluded). "
            "Describes the local sequence context of the mutation. "
            "A mutation in a hydrophobic context suggests core location; "
            "a hydrophilic context suggests surface exposure. "
            "This feature has shown little independent predictive power in analyses so far."
        ),
        "range":    "ca. &minus;4.5 bis +4.5",
        "range_en": "approx. &minus;4.5 to +4.5",
        "example":    "Mutation umgeben von VLIAV → Mittelwert ≈ +3.8 (stark hydrophob)",
        "example_en": "Mutation surrounded by VLIAV &rarr; mean &asymp; +3.8 (strongly hydrophobic)",
    },
    "window_mean_charge": {
        "name":    "Fenster-Ladung (±3)",
        "name_en": "Window Charge (±3)",
        "desc": (
            "Mittlere Nettoladung der ±3-Nachbarschaft. "
            "Gibt Aufschluss über das elektrostatische Mikroumfeld der Mutation. "
            "In geladenen Regionen (z.&nbsp;B. Substrat-Bindungstaschen) haben Ladungsveränderungen "
            "durch Mutation einen besonders starken Einfluss. "
            "Dieses Feature hat bislang ebenfalls wenig eigenständige lineare Erklärungskraft."
        ),
        "desc_en": (
            "Mean net charge of the ±3 neighborhood. "
            "Provides information about the electrostatic microenvironment of the mutation. "
            "In charged regions (e.g. substrate-binding pockets), charge changes via mutation "
            "have a particularly strong impact. "
            "This feature also has little independent linear predictive power so far."
        ),
        "range":    "&minus;1.0 bis +1.0",
        "range_en": "&minus;1.0 to +1.0",
        "example":    "Umgebung DKRE__ → Mittelwert = (−1+1+1−1)/4 = 0 (gemischt geladen)",
        "example_en": "Neighborhood DKRE__ &rarr; mean = (&minus;1+1+1&minus;1)/4 = 0 (mixed charge)",
    },
    "delta_polarity": {
        "name":    "Δ Polarität (Grantham)",
        "name_en": "Δ Polarity (Grantham)",
        "desc": (
            "Änderung der Polarität nach Grantham (1974). "
            "Polare Aminosäuren (z.&nbsp;B. Asp, Glu, Asn) interagieren stärker mit Wasser "
            "und dem Substrat als unpolare Reste. "
            "Berechnung: Wert(WT) − Wert(Mutante)."
        ),
        "desc_en": (
            "Change in polarity according to Grantham (1974). "
            "Polar amino acids (e.g. Asp, Glu, Asn) interact more strongly with water "
            "and substrate than nonpolar residues. "
            "Calculation: value(WT) &minus; value(mutant)."
        ),
        "range":    "ca. &minus;8 bis +8",
        "range_en": "approx. &minus;8 to +8",
        "example":    "G→D: 9.0 − 13.0 = −4.0 (unpolar zu polar)",
        "example_en": "G&rarr;D: 9.0 &minus; 13.0 = &minus;4.0 (nonpolar to polar)",
    },
    "delta_pI": {
        "name":    "Δ Isoelektrischer Punkt",
        "name_en": "Δ Isoelectric Point",
        "desc": (
            "Änderung des isoelektrischen Punkts (pI) zwischen Wildtyp- und Mutanten-Aminosäure. "
            "Der pI gibt an, bei welchem pH die Nettoladung der Aminosäure null ist. "
            "Substitutionen, die den pI stark verschieben (z.&nbsp;B. K→D: 9.74 → 2.77), "
            "können das lokale elektrostatische Umfeld und die Substratbindung erheblich verändern. "
            "Berechnung: pI(WT) − pI(Mutante)."
        ),
        "desc_en": (
            "Change in isoelectric point (pI) between wildtype and mutant amino acid. "
            "The pI indicates the pH at which the amino acid has zero net charge. "
            "Substitutions with large pI shifts (e.g. K&rarr;D: 9.74 &rarr; 2.77) "
            "can substantially alter the local electrostatic environment and substrate binding. "
            "Calculation: pI(WT) &minus; pI(mutant)."
        ),
        "range":    "ca. &minus;8 bis +8",
        "range_en": "approx. &minus;8 to +8",
        "example":    "K→D: 9.74 − 2.77 = +6.97 (basisch zu sauer)",
        "example_en": "K&rarr;D: 9.74 &minus; 2.77 = +6.97 (basic to acidic)",
    },
    "involves_gly_pro": {
        "name":    "Glycin/Prolin-Beteiligung",
        "name_en": "Glycine/Proline Involvement",
        "desc": (
            "Binäres Flag (0/1): 1, wenn Wildtyp oder Mutante Glycin (G) oder Prolin (P) ist. "
            "Glycin ist die flexibelste Aminosäure (kein Seitenkettenatom) und destabilisiert "
            "α-Helices. Prolin hat eine starre zyklische Seitenkette, die Sekundärstrukturen "
            "unterbricht (Helix-Brecher). Mutationen, die G oder P einführen oder entfernen, "
            "haben oft überproportional große strukturelle Auswirkungen."
        ),
        "desc_en": (
            "Binary flag (0/1): 1 if wildtype or mutant is glycine (G) or proline (P). "
            "Glycine is the most flexible amino acid (no side-chain atom) and destabilizes "
            "&alpha;-helices. Proline has a rigid cyclic side chain that disrupts secondary "
            "structure (helix breaker). Mutations introducing or removing G or P often have "
            "disproportionately large structural effects."
        ),
        "range":    "0 oder 1",
        "range_en": "0 or 1",
        "example":    "A→P: 1 (Prolin eingeführt), A→V: 0",
        "example_en": "A&rarr;P: 1 (proline introduced), A&rarr;V: 0",
    },
    "abs_blosum62": {
        "name":    "|BLOSUM62-Score| (Betrag)",
        "name_en": "|BLOSUM62 Score| (Magnitude)",
        "desc": (
            "Absolutwert des BLOSUM62-Scores. Während das Vorzeichen die Richtung der "
            "Substitutionstoleranz angibt, kodiert der Betrag die <em>Stärke</em> der "
            "Abweichung vom evolutionären Erwartungswert — unabhängig davon, ob die "
            "Substitution konservativ oder radikal ist."
        ),
        "desc_en": (
            "Absolute value of the BLOSUM62 score. While the sign indicates the direction "
            "of substitution tolerance, the magnitude encodes the <em>strength</em> of "
            "deviation from the evolutionary expectation — regardless of whether the "
            "substitution is conservative or radical."
        ),
        "range":    "0 bis 11",
        "range_en": "0 to 11",
        "example":    "W→C: |−3| = 3, A→G: |0| = 0",
        "example_en": "W&rarr;C: |&minus;3| = 3, A&rarr;G: |0| = 0",
    },
    "window_blosum_conservation": {
        "name":    "Fenster-Konservierung BLOSUM62 (±3)",
        "name_en": "Window Conservation BLOSUM62 (±3)",
        "desc": (
            "Mittlerer BLOSUM62-Diagonalwert (aa→aa, d.&nbsp;h. Substitution durch sich selbst) "
            "der ±3-Nachbarschaft. Hohe Diagonalwerte bedeuten, dass diese Aminosäuren evolutionär "
            "stark konserviert sind (selten substituiert werden). "
            "Ein konserviertes Sequenzfenster signalisiert oft funktionale oder strukturelle Wichtigkeit. "
            "Dies ist in unseren Analysen das stärkste einzelne Feature "
            "(lineares R² ≈ 0.07 auf dem Testset)."
        ),
        "desc_en": (
            "Mean BLOSUM62 diagonal value (aa&rarr;aa, i.e. self-substitution) "
            "of the ±3 neighborhood. High diagonal values indicate evolutionarily conserved "
            "amino acids (rarely substituted). "
            "A conserved sequence window often signals functional or structural importance. "
            "This is the strongest single feature in our analyses "
            "(linear R² &asymp; 0.07 on the test set)."
        ),
        "range":    "ca. +2 bis +11",
        "range_en": "approx. +2 to +11",
        "example":    "Fenster WCFYW → hohe Diagonalwerte (W=11, Y=7) → stark konserviert",
        "example_en": "Window WCFYW &rarr; high diagonal values (W=11, Y=7) &rarr; strongly conserved",
    },
}


# ---------------------------------------------------------------------------
def _infer_feature_set(feature_cols: list[str]) -> str:
    """Infer feature set group from column names."""
    has_esm = any(c.startswith("esm_") for c in feature_cols)
    has_physchem = any(not c.startswith("esm_") for c in feature_cols)
    if has_esm and has_physchem:
        return "combined"
    if has_esm:
        return "esm"
    return "physchem"


def _summary_table_html(runs: list[dict]) -> str:
    """Build a summary table showing the best run per feature-set group."""
    groups: dict[str, dict] = {}
    for run in runs:
        fs = run.get("feature_set") or _infer_feature_set(
            run.get("config", {}).get("feature_cols", [])
        )
        test_rmse = run.get("test_metrics", {}).get("rmse", float("inf"))
        prev_best = groups.get(fs, {}).get("test_metrics", {}).get("rmse", float("inf"))
        if test_rmse < prev_best:
            groups[fs] = run

    baseline_rmse = 1.28

    rows = ""
    for fs in ["physchem", "esm", "combined"] + [
        k for k in groups if k not in ("physchem", "esm", "combined")
    ]:
        if fs not in groups:
            continue
        r = groups[fs]
        test_rmse = r.get("test_metrics", {}).get("rmse", float("nan"))
        test_r2   = r.get("test_metrics", {}).get("r2",   float("nan"))
        n_feat    = len(r.get("config", {}).get("feature_cols", []))
        ts        = r.get("timestamp", "")[:10]
        try:
            vs_base = f"{((test_rmse - baseline_rmse) / baseline_rmse * 100):+.1f}%"
        except Exception:
            vs_base = "—"
        rows += (
            f"<tr>"
            f"<td><strong>{fs}</strong></td>"
            f"<td>{r.get('run_name','?')}</td>"
            f"<td>{n_feat}</td>"
            f"<td><strong>{test_rmse:.4f}</strong></td>"
            f"<td>{test_r2:.4f}</td>"
            f"<td>{vs_base}</td>"
            f"<td>{ts}</td>"
            f"</tr>\n"
        )

    return f"""
<div class="summary-box">
  <h3 style="margin-top:0">{_bi('Bestes Modell je Feature-Set', 'Best Model per Feature Set')}</h3>
  <table class="mini-table summary-table">
    <thead><tr>
      <th>{_bi('Feature-Set','Feature Set')}</th>
      <th>Run</th>
      <th>{_bi('Features','Features')}</th>
      <th>Test RMSE</th>
      <th>Test R\u00b2</th>
      <th>{_bi('vs. Baseline','vs. Baseline')}</th>
      <th>Datum</th>
    </tr></thead>
    <tbody>{rows}</tbody>
  </table>
  <p style="font-size:0.8rem;color:#888;margin-bottom:0">
    {_bi('Baseline (predict mean): RMSE = 1.280', 'Baseline (predict mean): RMSE = 1.280')}
  </p>
</div>
"""


def _group_tab_content(group_name: str, runs: list[dict]) -> str:
    """Build tab content for one feature-set group: runs as collapsible details."""
    if not runs:
        return f"<p>{_bi('Keine Runs vorhanden.', 'No runs available.')}</p>"

    items = ""
    for run in runs:
        ts        = run.get("timestamp", "")[:10]
        run_name  = run.get("run_name", "?")
        test_rmse = run.get("test_metrics", {}).get("rmse", float("nan"))
        test_r2   = run.get("test_metrics", {}).get("r2",   float("nan"))
        n_feat    = len(run.get("config", {}).get("feature_cols", []))
        rmse_str  = f"{test_rmse:.4f}" if test_rmse == test_rmse else "—"
        r2_str    = f"{test_r2:.4f}"  if test_r2   == test_r2   else "—"
        inner     = _run_tab_content(run)
        items += f"""
<details class="run-collapsible">
  <summary class="run-summary">
    <span class="run-summary-name">{run_name}</span>
    <span class="run-summary-meta">{ts} &nbsp;|&nbsp; {n_feat}f &nbsp;|&nbsp; RMSE {rmse_str} &nbsp;|&nbsp; R\u00b2 {r2_str}</span>
  </summary>
  <div class="run-collapsible-body">
    {inner}
  </div>
</details>
"""
    return items


def _build_group_tabs_html(runs: list[dict]) -> str:
    """Build group-tab bar + panes (one tab per feature-set) for the overview tab."""
    from collections import defaultdict
    groups: dict[str, list] = defaultdict(list)
    for r in runs:
        fs = r.get("feature_set") or _infer_feature_set(
            r.get("config", {}).get("feature_cols", [])
        )
        groups[fs].append(r)

    group_order = ["physchem", "esm", "combined"] + [
        k for k in groups if k not in ("physchem", "esm", "combined")
    ]

    tab_buttons = ""
    tab_panels  = ""
    first = True
    for fs in group_order:
        if fs not in groups:
            continue
        gid     = f"group_{fs}"
        n       = len(groups[fs])
        active  = "active" if first else ""
        label   = fs.capitalize()
        tab_buttons += (
            f'<button class="group-tab-btn {active}" '
            f'onclick="showGroupTab(\'{gid}\')">'
            f'{label} <small style="opacity:.6">({n})</small>'
            f'</button>\n'
        )
        tab_panels += (
            f'<div id="{gid}" class="group-tab-pane {active}">\n'
            f'{_group_tab_content(fs, groups[fs])}\n'
            f'</div>\n'
        )
        first = False

    if not tab_buttons:
        return ""

    heading = _bi("Runs nach Feature-Set", "Runs by Feature Set")
    return (
        f'<h3>{heading}</h3>\n'
        f'<div class="group-tab-bar">{tab_buttons}</div>\n'
        f'{tab_panels}'
    )


# Run JSON speichern
# ---------------------------------------------------------------------------

def save_run_json(config: dict, cv_results: list, test_metrics: dict,
                  final_model, per_feat_r2: dict) -> Path:
    """Persistiert einen Experiment-Run als JSON-Datei mit Zeitstempel."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    run_name  = config.get("run_name", "unnamed")
    filename  = RUNS_DIR / f"{timestamp}_{run_name}.json"

    cv_df = pd.DataFrame(cv_results)
    cv_summary = {
        "per_fold": cv_results,
        "mean": {col: float(cv_df[col].mean()) for col in ["rmse", "mae", "r2"]},
        "std":  {col: float(cv_df[col].std())  for col in ["rmse", "mae", "r2"]},
    }

    feature_importance = {}
    if hasattr(final_model, "feature_importances_"):
        feature_cols = config.get("feature_cols", [])
        for feat, imp in zip(feature_cols, final_model.feature_importances_):
            feature_importance[feat] = float(imp)

    payload = {
        "run_name":          run_name,
        "timestamp":         timestamp,
        "feature_set":       _infer_feature_set(config.get("feature_cols", [])),
        "config": {
            "feature_cols":    config.get("feature_cols", []),
            "model":           config.get("model", {}),
            "seed":            config.get("seed"),
            "n_folds":         config.get("n_folds"),
            "test_fold":       config.get("test_fold"),
            "include_mut_mut": config.get("include_mut_mut"),
            "split_strategy":  config.get("split_strategy", "within_group"),
        },
        "cv_metrics":        cv_summary,
        "test_metrics":      test_metrics,
        "feature_importance": feature_importance,
        "per_feature_r2":    per_feat_r2,
    }

    with open(filename, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"Run gespeichert -> {filename}")
    return filename


# ---------------------------------------------------------------------------
# Chart-Hilfsfunktionen
# ---------------------------------------------------------------------------

def _fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=110)
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode()
    plt.close(fig)
    return b64


def _bar_chart_b64(values: dict, title: str, xlabel: str,
                   color: str = "#4C72B0", baseline: float | None = None) -> str:
    if not values:
        return ""
    keys = list(values.keys())
    vals = [values[k] for k in keys]

    fig, ax = plt.subplots(figsize=(6, max(2.5, len(keys) * 0.35)))
    bars = ax.barh(keys, vals, color=color, edgecolor="white", linewidth=0.5)
    if baseline is not None:
        ax.axvline(baseline, color="red", linestyle="--", linewidth=1,
                   label=f"Baseline {baseline:.3f}")
        ax.legend(fontsize=8)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_title(title, fontsize=10)
    ax.tick_params(labelsize=8)
    for bar, val in zip(bars, vals):
        ax.text(val + abs(val) * 0.01 + 1e-6,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=7.5)
    plt.tight_layout()
    return _fig_to_b64(fig)


def _trend_chart_b64(runs: list[dict]) -> str:
    if len(runs) < 2:
        return ""
    test_rmse = [r.get("test_metrics", {}).get("rmse", np.nan) for r in runs]
    cv_rmse   = [r.get("cv_metrics", {}).get("mean", {}).get("rmse", np.nan) for r in runs]
    # Short label: run_name + (#features)
    def _short(r, i):
        n = len(r.get("config", {}).get("feature_cols", []))
        return f"{r.get('run_name', str(i))}\n({n}f)"
    names = [_short(r, i) for i, r in enumerate(runs)]

    fig, ax = plt.subplots(figsize=(max(9, len(runs) * 1.1), 3.8))
    x = range(len(runs))
    ax.plot(x, test_rmse, marker="o", label="Test RMSE",      color="#C44E52", linewidth=2, zorder=3)
    ax.plot(x, cv_rmse,   marker="s", label="CV RMSE (Mean)", color="#4C72B0", linewidth=2, zorder=3)
    ax.axhline(1.28, color="#E07B39", linestyle="--", linewidth=1.5,
               label="Baseline: predict mean (RMSE=1.28)")
    ax.axhline(1.56, color="#8B3A8B", linestyle="-.", linewidth=1.5,
               label="Baseline: predict zero (RMSE=1.56)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=7.5)
    ax.set_ylabel("RMSE", fontsize=9)
    ax.set_title("RMSE across all runs", fontsize=10)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    return _fig_to_b64(fig)


def _cv_fold_chart_b64(cv_per_fold: list[dict]) -> str:
    if not cv_per_fold:
        return ""
    folds = [d["fold"] for d in cv_per_fold]
    rmse  = [d["rmse"]  for d in cv_per_fold]

    fig, ax = plt.subplots(figsize=(5, 2.5))
    ax.bar([f"Fold {f}" for f in folds], rmse, color="#55A868", edgecolor="white")
    ax.axhline(np.mean(rmse), color="red", linestyle="--", linewidth=1,
               label=f"Mean: {np.mean(rmse):.4f}")
    ax.set_ylabel("RMSE", fontsize=9)
    ax.set_title("CV RMSE per Fold", fontsize=10)
    ax.legend(fontsize=8)
    ax.tick_params(labelsize=8)
    plt.tight_layout()
    return _fig_to_b64(fig)


def _tuning_history_b64(study_path: Path) -> str:
    """Laedt eine Optuna-Study und erstellt den Optimierungsverlauf-Chart."""
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        storage = f"sqlite:///{study_path}"
        study_name = study_path.stem.replace("study_", "kcat_")
        study = optuna.load_study(study_name=study_name, storage=storage)

        values       = [t.value for t in study.trials if t.value is not None]
        best_so_far  = np.minimum.accumulate(values)

        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.plot(values, alpha=0.4, linewidth=0.8, label="Trial RMSE", color="#4C72B0")
        ax.plot(best_so_far, linewidth=2.5, label="Best RMSE so far", color="#C44E52")
        ax.axhline(1.28, color="gray", linestyle="--", linewidth=1,
                   label="Baseline (mean prediction)")
        ax.set_xlabel("Trial #", fontsize=9)
        ax.set_ylabel("CV RMSE", fontsize=9)
        ax.set_title(f"Optimization history — {len(values)} trials", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
        plt.tight_layout()
        return _fig_to_b64(fig)
    except Exception:
        return ""


def _param_importance_b64(study_path: Path) -> str:
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        storage    = f"sqlite:///{study_path}"
        study_name = study_path.stem.replace("study_", "kcat_")
        study      = optuna.load_study(study_name=study_name, storage=storage)
        importances = optuna.importance.get_param_importances(study)
        sorted_imp  = dict(sorted(importances.items(), key=lambda x: x[1]))

        fig, ax = plt.subplots(figsize=(5, max(2.5, len(sorted_imp) * 0.38)))
        ax.barh(list(sorted_imp.keys()), list(sorted_imp.values()),
                color="#DD8452", edgecolor="white")
        ax.set_xlabel("Relative importance", fontsize=9)
        ax.set_title("Hyperparameter importance (Optuna)", fontsize=10)
        ax.tick_params(labelsize=8)
        plt.tight_layout()
        return _fig_to_b64(fig)
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# HTML-Bausteine
# ---------------------------------------------------------------------------

def _img(b64: str, style: str = "max-width:100%;") -> str:
    if not b64:
        return f'<p><em>{_bi("Keine Daten verfügbar.", "No data available.")}</em></p>'
    return f'<img src="data:image/png;base64,{b64}" style="{style}">'


def _feature_table_html(feature_cols: list[str]) -> str:
    rows = ""
    for feat in feature_cols:
        info    = FEATURE_DESCRIPTIONS.get(feat, {})
        name    = _bi(info.get("name", feat),   info.get("name_en", feat))
        desc    = _bi(info.get("desc",  "<em>Keine Beschreibung vorhanden.</em>"),
                      info.get("desc_en", "<em>No description available.</em>"))
        rng     = _bi(info.get("range",   "—"),  info.get("range_en",   "—"))
        example = _bi(info.get("example", "—"),  info.get("example_en", "—"))
        rows += (
            f"<tr>"
            f"<td><code>{feat}</code><br><strong>{name}</strong></td>"
            f"<td>{desc}</td>"
            f"<td style='white-space:nowrap;font-size:0.82em'>{rng}</td>"
            f"<td style='font-size:0.82em;font-style:italic'>{example}</td>"
            f"</tr>\n"
        )
    return (
        '<table class="feat-table">'
        "<thead><tr>"
        f"<th>Feature</th>"
        f"<th>{_bi('Beschreibung', 'Description')}</th>"
        f"<th>{_bi('Wertebereich', 'Value Range')}</th>"
        f"<th>{_bi('Beispiel', 'Example')}</th>"
        "</tr></thead>"
        f"<tbody>{rows}</tbody></table>"
    )


def _metrics_card(label_de: str, label_en: str,
                  val_rmse: float, val_mae: float, val_r2: float,
                  baseline_rmse: float = 1.28) -> str:
    improvement = (baseline_rmse - val_rmse) / baseline_rmse * 100
    badge_color = "#28a745" if improvement > 5 else ("#ffc107" if improvement > 0 else "#dc3545")
    return (
        f'<div class="metric-card">'
        f'<div class="metric-label">{_bi(label_de, label_en)}</div>'
        f'<div class="metric-val">{val_rmse:.4f}</div>'
        f'<div class="metric-sub">RMSE</div>'
        f'<div class="metric-badges">'
        f'<span class="badge">MAE {val_mae:.4f}</span>'
        f'<span class="badge">R² {val_r2:.4f}</span>'
        f'<span class="badge" style="background:{badge_color};color:#fff">'
        f'{improvement:+.1f}% vs Baseline</span>'
        f'</div>'
        f'</div>'
    )


def _run_tab_content(run: dict) -> str:
    ts   = run.get("timestamp", "?").replace("T", " ").replace("-", ":")
    name = run.get("run_name", "?")
    cfg  = run.get("config", {})
    tm   = run.get("test_metrics", {})
    cv   = run.get("cv_metrics", {})
    cv_mean = cv.get("mean", {})
    cv_std  = cv.get("std",  {})
    cv_fold = cv.get("per_fold", [])
    feat_imp = run.get("feature_importance", {})
    feat_r2  = run.get("per_feature_r2", {})
    feat_cols = cfg.get("feature_cols", [])
    model_cfg = cfg.get("model", {})

    # Metric cards
    metric_cards = (
        _metrics_card("Test-Metriken", "Test Metrics",
                      tm.get("rmse", float("nan")),
                      tm.get("mae",  float("nan")),
                      tm.get("r2",   float("nan")))
        + _metrics_card("CV-Metriken (Mittelwert)", "CV Metrics (Mean)",
                        cv_mean.get("rmse", float("nan")),
                        cv_mean.get("mae",  float("nan")),
                        cv_mean.get("r2",   float("nan")))
    )

    # CV fold table
    fold_rows = ""
    for fd in cv_fold:
        fold_rows += (
            f"<tr><td>Fold {fd['fold']}</td>"
            f"<td>{fd['rmse']:.4f}</td>"
            f"<td>{fd['mae']:.4f}</td>"
            f"<td>{fd['r2']:.4f}</td></tr>\n"
        )
    cv_table = (
        '<table class="mini-table">'
        f"<thead><tr><th>Fold</th><th>RMSE</th><th>MAE</th><th>R²</th></tr></thead>"
        f"<tbody>{fold_rows}</tbody>"
        f"<tfoot><tr>"
        f"<td><strong>{_bi('Mittel ± Std', 'Mean ± Std')}</strong></td>"
        f"<td>{cv_mean.get('rmse',0):.4f} ± {cv_std.get('rmse',0):.4f}</td>"
        f"<td>{cv_mean.get('mae',0):.4f} ± {cv_std.get('mae',0):.4f}</td>"
        f"<td>{cv_mean.get('r2',0):.4f} ± {cv_std.get('r2',0):.4f}</td>"
        f"</tr></tfoot>"
        "</table>"
    )

    # Model config
    model_rows = "".join(
        f"<tr><td><code>{k}</code></td><td>{v}</td></tr>" for k, v in sorted(model_cfg.items())
    )
    model_table = (
        '<table class="mini-table">'
        f"<thead><tr><th>{_bi('Parameter', 'Parameter')}</th>"
        f"<th>{_bi('Wert', 'Value')}</th></tr></thead>"
        f"<tbody>{model_rows}</tbody></table>"
    )

    # Charts
    imp_b64  = _bar_chart_b64(feat_imp, "Feature Importance (XGBoost Gain)", "Importance", "#4C72B0")
    r2_b64   = _bar_chart_b64(feat_r2,  "Linear R² per Feature (test set)",  "R²",         "#55A868")
    fold_b64 = _cv_fold_chart_b64(cv_fold)

    feat_html = _feature_table_html(feat_cols)

    split_strategy = cfg.get("split_strategy", "within_group")
    model_type = model_cfg.get("type", "XGBoost")
    split_badge_color = "#28a745" if split_strategy == "protein_level" else "#dc3545"
    split_badge_label = "protein-level split" if split_strategy == "protein_level" else "within-group split (leaky!)"
    leakage_warning = ""
    if split_strategy != "protein_level":
        leakage_warning = '<span class="badge" style="background:#dc3545;color:#fff">&#9888; Leaky split — metrics inflated</span>'

    return f"""
<div class="run-header">
  <span class="run-title">{name}</span>
  <span class="run-ts">{ts}</span>
  <span class="run-info">{len(feat_cols)} Features &nbsp;|&nbsp; {cfg.get('n_folds','5')}-Fold CV &nbsp;|&nbsp; include_mut_mut={cfg.get('include_mut_mut','?')}</span>
  &nbsp;
  <span class="badge" style="background:{split_badge_color};color:#fff">{split_badge_label}</span>
  <span class="badge" style="background:#4C72B0;color:#fff">{model_type}</span>
  {leakage_warning}
</div>

<div class="metric-row">{metric_cards}</div>

<div class="section-grid">
  <div>
    <h4>{_bi('CV-Ergebnisse pro Fold', 'CV Results per Fold')}</h4>
    {cv_table}
    {_img(fold_b64)}
  </div>
  <div>
    <h4>{_bi('Modell-Konfiguration', 'Model Configuration')}</h4>
    {model_table}
  </div>
</div>

<div class="section-grid">
  <div><h4>Feature Importance</h4>{_img(imp_b64)}</div>
  <div><h4>{_bi('Lineares R² pro Feature', 'Linear R² per Feature')}</h4>{_img(r2_b64)}</div>
</div>

<h4>{_bi('Features in diesem Run', 'Features in this Run')}</h4>
{feat_html}
"""


def _tuning_tab_content() -> str:
    db_files = sorted(MODELS_DIR.glob("study_*.db"))
    params_files = sorted(MODELS_DIR.glob("best_params_*.json"))

    if not db_files and not params_files:
        return (
            f"<p>{_bi('Noch keine Tuning-Ergebnisse vorhanden. Run:', 'No tuning results yet. Run:')} "
            f"<code>python scripts/tune_hyperparams.py --feature-set physchem --trials 100</code></p>"
        )

    html = ""

    if params_files:
        html += f"<h3>{_bi('Beste gefundene Hyperparameter', 'Best Found Hyperparameters')}</h3>"
        for pf in params_files:
            with open(pf) as f:
                data = json.load(f)
            feature_set = data.get("feature_set", pf.stem)
            n_trials    = data.get("n_trials", "?")
            best_rmse   = data.get("best_cv_rmse", float("nan"))
            params      = data.get("params", {})
            improvement = (1.28 - best_rmse) / 1.28 * 100

            rows = "".join(
                f"<tr><td><code>{k}</code></td><td>{v:.6g}</td></tr>"
                for k, v in sorted(params.items())
            )
            html += f"""
<div class="info-card" style="margin-bottom:1.5rem">
  <div style="display:flex;justify-content:space-between;align-items:center">
    <h4 style="margin:0">{_bi('Feature-Set:', 'Feature set:')} <em>{feature_set}</em></h4>
    <div>
      <span class="badge" style="background:#4C72B0;color:#fff">
        {n_trials} {_bi('Trials', 'trials')}
      </span>
      <span class="badge" style="background:#28a745;color:#fff">
        {_bi('Bestes CV RMSE', 'Best CV RMSE')}: {best_rmse:.4f} ({improvement:+.1f}% vs Baseline)
      </span>
    </div>
  </div>
  <table class="mini-table" style="margin-top:0.75rem">
    <thead><tr>
      <th>{_bi('Hyperparameter', 'Hyperparameter')}</th>
      <th>{_bi('Bester Wert', 'Best Value')}</th>
    </tr></thead>
    <tbody>{rows}</tbody>
  </table>
</div>
"""

    for db_path in db_files:
        feature_set = db_path.stem.replace("study_", "")
        hist_b64 = _tuning_history_b64(db_path)
        imp_b64  = _param_importance_b64(db_path)

        if hist_b64 or imp_b64:
            html += f"<h4>{_bi('Optimierungsverlauf', 'Optimization History')} — {feature_set}</h4>"
            html += '<div class="section-grid">'
            html += f'<div>{_img(hist_b64)}</div>'
            html += f'<div>{_img(imp_b64)}</div>'
            html += '</div>'

    html += f"""
<h4>{_bi('Erklärung: Bayesian Hyperparameter Tuning mit Optuna',
         'Explanation: Bayesian Hyperparameter Tuning with Optuna')}</h4>
<p>
  <span class="de">Anstatt alle Parameterkombinationen auszuprobieren (Grid Search), nutzt Optuna den
  <strong>TPE-Sampler</strong> (Tree-structured Parzen Estimator): Nach jedem Trial baut der Algorithmus
  ein probabilistisches Modell, welche Parameterbereiche gute Ergebnisse liefern,
  und schlägt neue Trials gezielt in vielversprechenden Regionen vor.
  Dies macht die Suche deutlich effizienter als Random Search.</span>
  <span class="en">Instead of exhaustively trying all parameter combinations (grid search), Optuna uses the
  <strong>TPE sampler</strong> (Tree-structured Parzen Estimator): after each trial the algorithm builds
  a probabilistic model of which parameter regions give good results and proposes new trials
  specifically in promising areas. This makes the search far more efficient than random search.</span>
</p>
<p>
  <span class="de">Jeder Trial entspricht einem vollständigen <strong>5-Fold Cross-Validation</strong>-Durchlauf.
  Das Ziel ist die Minimierung des mittleren CV-RMSE über alle Folds.
  Der Testset bleibt dabei vollständig unberührt.</span>
  <span class="en">Each trial corresponds to a full <strong>5-fold cross-validation</strong> run.
  The objective is to minimize the mean CV-RMSE across all folds.
  The test set remains completely untouched throughout.</span>
</p>
<table class="mini-table">
  <thead><tr>
    <th>{_bi('Parameter', 'Parameter')}</th>
    <th>{_bi('Suchbereich', 'Search Range')}</th>
    <th>{_bi('Bedeutung', 'Meaning')}</th>
  </tr></thead>
  <tbody>
    <tr><td><code>n_estimators</code></td><td>100–1000</td>
        <td>{_bi('Anzahl der Bäume im Ensemble', 'Number of trees in the ensemble')}</td></tr>
    <tr><td><code>max_depth</code></td><td>3–10</td>
        <td>{_bi('Maximale Tiefe jedes Baumes (Komplexität)', 'Maximum depth of each tree (complexity)')}</td></tr>
    <tr><td><code>learning_rate</code></td><td>0.01–0.3</td>
        <td>{_bi('Schrittweite beim Gradient Boosting', 'Step size for gradient boosting')}</td></tr>
    <tr><td><code>min_child_weight</code></td><td>1–10</td>
        <td>{_bi('Mindest-Sample-Gewicht pro Blatt (Regularisierung)', 'Minimum sample weight per leaf (regularization)')}</td></tr>
    <tr><td><code>subsample</code></td><td>0.5–1.0</td>
        <td>{_bi('Anteil der Trainingsdaten pro Baum (stochastisch)', 'Fraction of training data per tree (stochastic)')}</td></tr>
    <tr><td><code>colsample_bytree</code></td><td>0.5–1.0</td>
        <td>{_bi('Anteil der Features pro Baum', 'Fraction of features per tree')}</td></tr>
    <tr><td><code>colsample_bylevel</code></td><td>0.5–1.0</td>
        <td>{_bi('Anteil der Features pro Split-Level', 'Fraction of features per split level')}</td></tr>
    <tr><td><code>reg_alpha</code></td><td>1e-8–2.0</td>
        <td>{_bi('L1-Regularisierung (Lasso)', 'L1 regularization (Lasso)')}</td></tr>
    <tr><td><code>reg_lambda</code></td><td>1e-8–5.0</td>
        <td>{_bi('L2-Regularisierung (Ridge)', 'L2 regularization (Ridge)')}</td></tr>
    <tr><td><code>gamma</code></td><td>0.0–1.0</td>
        <td>{_bi('Mindest-Gain für einen Split', 'Minimum gain required for a split')}</td></tr>
  </tbody>
</table>
"""
    return html


# ---------------------------------------------------------------------------
# Methodology tab
# ---------------------------------------------------------------------------

LOG_PATH = Path(__file__).parent.parent / "experiments" / "log.md"


def _render_log_md(text: str) -> str:
    """Minimal markdown-to-HTML for the experiment log."""
    import re
    lines = text.splitlines()
    html_lines = []
    in_table = False
    in_list = False
    in_code = False

    for line in lines:
        # Code fences
        if line.strip().startswith("```"):
            if in_code:
                html_lines.append("</code></pre>")
                in_code = False
            else:
                if in_list:
                    html_lines.append("</ul>")
                    in_list = False
                html_lines.append('<pre style="background:#f6f8fa;padding:0.75rem;border-radius:4px;overflow-x:auto;font-size:0.82em"><code>')
                in_code = True
            continue
        if in_code:
            html_lines.append(line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
            continue

        # Tables
        if line.startswith("|"):
            if not in_table:
                if in_list:
                    html_lines.append("</ul>")
                    in_list = False
                html_lines.append('<table class="mini-table" style="margin:0.5rem 0">')
                in_table = True
            if re.match(r"^\|[-| :]+\|$", line):
                continue  # separator row
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            tag = "th" if not any(html_lines[-1].startswith("<tr><td") for _ in [0]) else "td"
            # simple heuristic: if table just opened use th
            tag = "th" if html_lines[-1] == '<table class="mini-table" style="margin:0.5rem 0">' else "td"
            row = "".join(f"<{tag}>{c}</{tag}>" for c in cells)
            html_lines.append(f"<tr>{row}</tr>")
            continue
        elif in_table:
            html_lines.append("</table>")
            in_table = False

        # Headings
        if line.startswith("#### "):
            if in_list: html_lines.append("</ul>"); in_list = False
            html_lines.append(f"<h5 style='margin:0.8rem 0 0.3rem'>{line[5:]}</h5>")
            continue
        if line.startswith("### "):
            if in_list: html_lines.append("</ul>"); in_list = False
            html_lines.append(f"<h4>{line[4:]}</h4>")
            continue
        if line.startswith("## "):
            if in_list: html_lines.append("</ul>"); in_list = False
            html_lines.append(f"<h3>{line[3:]}</h3>")
            continue
        if line.startswith("# "):
            if in_list: html_lines.append("</ul>"); in_list = False
            html_lines.append(f"<h2>{line[2:]}</h2>")
            continue

        # HR
        if line.strip() == "---":
            if in_list: html_lines.append("</ul>"); in_list = False
            html_lines.append("<hr style='border:none;border-top:1px solid #dee2e6;margin:1rem 0'>")
            continue

        # List items
        if re.match(r"^- \[[ x]\] ", line):
            if not in_list: html_lines.append("<ul style='list-style:none;padding-left:0.5rem'>"); in_list = True
            checked = "x" in line[3]
            box = "&#9745;" if checked else "&#9744;"
            content = _inline_md(line[6:])
            html_lines.append(f"<li>{box} {content}</li>")
            continue
        if line.startswith("- "):
            if not in_list: html_lines.append("<ul style='padding-left:1.2rem'>"); in_list = True
            html_lines.append(f"<li>{_inline_md(line[2:])}</li>")
            continue

        # Blank line ends list
        if line.strip() == "":
            if in_list: html_lines.append("</ul>"); in_list = False
            html_lines.append("")
            continue

        if in_list: html_lines.append("</ul>"); in_list = False
        html_lines.append(f"<p style='margin:0.3rem 0'>{_inline_md(line)}</p>")

    if in_list: html_lines.append("</ul>")
    if in_table: html_lines.append("</table>")
    if in_code: html_lines.append("</code></pre>")
    return "\n".join(html_lines)


def _inline_md(text: str) -> str:
    import re
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*(.+?)\*", r"<em>\1</em>", text)
    return text


def _methodology_tab_content() -> str:
    # ---- Split strategy explanation ----
    strategy_html = f"""
<h3>{_bi('Daten-Splitting-Strategie', 'Data Splitting Strategy')}</h3>
<div class="info-card" style="margin-bottom:1.5rem">
  <h4 style="margin-top:0">{_bi('UniprotID-Level-Split (aktuell)', 'UniprotID-Level Split (current)')}</h4>
  <p>
    <span class="de">Alle Mutationspaare, die zur selben <strong>UniprotID</strong> gehören, landen
    zwingend im gleichen Split (Train oder Test). Es ist daher unmöglich, dass das Modell während
    des Trainings Informationen über ein Protein sieht, das im Testset liegt – unabhängig davon,
    an welcher Reaktion die Mutation gemessen wurde.</span>
    <span class="en">All mutation pairs belonging to the same <strong>UniprotID</strong> are
    assigned to the same split (train or test). It is therefore impossible for the model to see
    any information about a protein during training if that protein is in the test set —
    regardless of which reaction the mutation was measured in.</span>
  </p>
  <table class="mini-table" style="margin-top:0.5rem">
    <thead><tr>
      <th>{_bi('Strategie', 'Strategy')}</th>
      <th>{_bi('Garantie', 'Guarantee')}</th>
      <th>{_bi('Leakage-Risiko', 'Leakage Risk')}</th>
    </tr></thead>
    <tbody>
      <tr>
        <td><strong>{_bi('Within-group (alt)', 'Within-group (old)')}</strong></td>
        <td>{_bi('Mutanten einer Gruppe getrennt', 'Mutants within a group split across folds')}</td>
        <td style="color:#dc3545"><strong>{_bi('Hoch: gleiches Protein in Train+Test möglich', 'High: same protein can appear in train and test')}</strong></td>
      </tr>
      <tr>
        <td><strong>{_bi('(UniprotID, Reaktion)-Level', '(UniprotID, Reaction)-Level')}</strong></td>
        <td>{_bi('Ganze Enzym-Reaktions-Gruppe getrennt', 'Entire enzyme-reaction group kept together')}</td>
        <td style="color:#ffc107"><strong>{_bi('Mittel: gleiches Protein via anderer Reaktion möglich', 'Medium: same protein possible via different reaction')}</strong></td>
      </tr>
      <tr style="background:#e8f5e9">
        <td><strong>{_bi('UniprotID-Level (aktuell) ✓', 'UniprotID-Level (current) ✓')}</strong></td>
        <td>{_bi('Gesamtes Protein in einem Split', 'Entire protein kept in one split')}</td>
        <td style="color:#28a745"><strong>{_bi('Niedrig: kein Protein-Leakage', 'Low: no protein leakage')}</strong></td>
      </tr>
    </tbody>
  </table>
  <p style="margin-top:0.75rem;font-size:0.88em;color:#6c757d">
    <span class="de"><strong>Warum das wichtig ist:</strong> Features wie
    <code>window_blosum_conservation</code> und <code>window_mean_hydrophobicity</code> kodieren
    lokale Sequenzinformationen, die für ein gegebenes Protein fix sind. ESM-2-Embeddings
    kodieren die gesamte Proteinsequenz. Ein within-group Split würde dem Modell erlauben,
    diese Sequenzmerkmale während des Trainings zu „memorieren".</span>
    <span class="en"><strong>Why this matters:</strong> Features such as
    <code>window_blosum_conservation</code> and <code>window_mean_hydrophobicity</code> encode
    local sequence information that is fixed for a given protein. ESM-2 embeddings encode the
    entire protein sequence. A within-group split would allow the model to effectively
    memorize these sequence characteristics during training.</span>
  </p>
</div>

<h4 style="margin-top:1.2rem">{_bi('Sequenzähnlichkeits-Analyse (Leakage-Check)', 'Sequence Similarity Analysis (Leakage Check)')}</h4>
<div class="info-card" style="margin-bottom:1.5rem">
  <p>
    <span class="de">Um sicherzustellen, dass der protein-level Split keine versteckten Homologien
    zwischen Train und Test übersieht, wurde eine <strong>5-mer Jaccard-Ähnlichkeitsanalyse</strong>
    durchgeführt: Für jedes Test-Protein wird die maximale Sequenzähnlichkeit zum nächsten
    Trainingsprotein berechnet.</span>
    <span class="en">To verify that the protein-level split introduces no hidden homology leakage
    between train and test, a <strong>5-mer Jaccard similarity analysis</strong> was performed:
    for each test protein, the maximum sequence similarity to the nearest training protein is computed.</span>
  </p>
  <table class="mini-table" style="margin-top:0.5rem">
    <thead><tr>
      <th>{_bi('Metrik', 'Metric')}</th>
      <th>{_bi('Wert', 'Value')}</th>
    </tr></thead>
    <tbody>
      <tr><td>{_bi('Train-Proteine', 'Train proteins')}</td><td>848</td></tr>
      <tr><td>{_bi('Test-Proteine', 'Test proteins')}</td><td>169</td></tr>
      <tr><td>{_bi('UniprotID-Overlap (Train ∩ Test)', 'UniprotID overlap (train ∩ test)')}</td>
          <td style="color:#28a745"><strong>0 ✓</strong></td></tr>
      <tr><td>{_bi('Median max. 5-mer Jaccard', 'Median max. 5-mer Jaccard')}</td>
          <td><strong>0.006</strong></td></tr>
      <tr><td>{_bi('Test-Proteine mit Jaccard &lt; 0.3 (distant)', 'Test proteins with Jaccard &lt; 0.3 (distant)')}</td>
          <td>155 / 169 &nbsp;(91.7 %)</td></tr>
      <tr><td>{_bi('Test-Proteine mit Jaccard ≥ 0.5 (potenziell homolog)', 'Test proteins with Jaccard ≥ 0.5 (potentially homologous)')}</td>
          <td>13 / 169 &nbsp;(7.7 %)</td></tr>
    </tbody>
  </table>
  <p style="margin-top:0.75rem;font-size:0.88em;color:#6c757d">
    <span class="de">Der Median-Jaccard von 0.006 bestätigt: Die überwiegende Mehrheit der
    Test-Proteine ist sequenziell weit vom Trainingsset entfernt — der Split erzeugt eine
    echte <em>out-of-distribution</em> Testbedingung. Die 8 % potenziell homologen Proteine
    sind wahrscheinlich Enzyme gleicher Familie aus anderen Organismen, kein Split-Fehler.</span>
    <span class="en">A median Jaccard of 0.006 confirms that the vast majority of test proteins
    are sequentially distant from the training set — the split creates a genuine
    <em>out-of-distribution</em> test condition. The 8 % potentially homologous proteins are
    likely enzymes of the same family from different organisms, not a split error.</span>
  </p>
</div>

<h3>{_bi('Feature Engineering', 'Feature Engineering')}</h3>

<h4>{_bi('A) Physikochemische Features', 'A) Physicochemical Features')}</h4>
<div class="info-card" style="margin-bottom:1rem">
  <p>
    <span class="de">Für jedes WT→Mutante-Paar werden handgefertigte Differenz-Features berechnet,
    die die biochemische Änderung durch die Punktmutation beschreiben:</span>
    <span class="en">For each WT→mutant pair, hand-crafted delta features describe the biochemical
    change induced by the point mutation:</span>
  </p>
  <table class="mini-table">
    <thead><tr>
      <th>{_bi('Feature', 'Feature')}</th>
      <th>{_bi('Beschreibung', 'Description')}</th>
      <th>{_bi('Lineare R²', 'Linear R²')}</th>
    </tr></thead>
    <tbody>
      <tr><td><code>window_blosum_conservation</code></td>
          <td><span class="de">Mittlerer BLOSUM62-Score der ±3-Fenster-Aminosäuren — misst evolutionäre Konservierung der Umgebung</span><span class="en">Mean BLOSUM62 score of ±3-window residues — measures evolutionary conservation of the local neighbourhood</span></td>
          <td><strong>0.069</strong></td></tr>
      <tr><td><code>sasa_at_pos</code></td>
          <td><span class="de">Relative lösungsmittelzugängliche Oberfläche (SASA) an der Mutationsposition aus AlphaFold2-Struktur. 0 = vollständig vergraben, 1 = vollständig exponiert</span><span class="en">Relative solvent-accessible surface area (SASA) at the mutation position from AlphaFold2 structure. 0 = fully buried, 1 = fully exposed</span></td>
          <td>0.033</td></tr>
      <tr><td><code>sasa_window_mean</code></td>
          <td><span class="de">Mittlere SASA im ±3-Fenster um die Mutationsposition</span><span class="en">Mean SASA in the ±3-window around the mutation position</span></td>
          <td>0.029</td></tr>
      <tr><td><code>rel_position</code></td>
          <td><span class="de">Relative Position der Mutation in der Sequenz (0–1). Proxy für strukturellen Kontext, aber schwaches Signal allein</span><span class="en">Relative position of the mutation in the sequence (0–1). Proxy for structural context but weak signal alone</span></td>
          <td>0.008</td></tr>
      <tr><td><code>ss_helix</code></td>
          <td><span class="de">Binär: liegt die Mutationsposition in einer α-Helix? (AlphaFold2 + biotite annotate_sse)</span><span class="en">Binary: is the mutation position in an α-helix? (AlphaFold2 + biotite annotate_sse)</span></td>
          <td>0.006</td></tr>
      <tr><td><code>blosum62_score</code></td>
          <td><span class="de">BLOSUM62-Substitutionsscore für das konkrete WT→Mut Aminosäure-Paar — misst evolutionäre Akzeptanz der Substitution</span><span class="en">BLOSUM62 substitution score for the specific WT→mut amino acid pair — measures evolutionary acceptability</span></td>
          <td>0.002</td></tr>
      <tr><td><code>window_mean_charge</code></td>
          <td><span class="de">Mittlere Nettoladung im ±3-Fenster. Ladungsveränderungen im aktiven Zentrum können kcat stark beeinflussen</span><span class="en">Mean net charge in the ±3-window. Charge changes at the active site can strongly affect kcat</span></td>
          <td>0.004</td></tr>
    </tbody>
  </table>
  <p style="margin-top:0.5rem;font-size:0.88em;color:#6c757d">
    <span class="de">Strukturelle Features (SASA, SS) werden aus AlphaFold2-PDB-Strukturen extrahiert (95.2 % Abdeckung).
    SASA wird per Shrake-Rupley-Algorithmus berechnet und mit den Max-ASA-Werten von Tien 2013 normalisiert.</span>
    <span class="en">Structural features (SASA, SS) are extracted from AlphaFold2 PDB structures (95.2 % coverage).
    SASA is computed via the Shrake-Rupley algorithm and normalized by Tien 2013 max ASA values.</span>
  </p>
</div>

<h4>{_bi('B) ESM-2 Embedding-Features', 'B) ESM-2 Embedding Features')}</h4>
<div class="info-card" style="margin-bottom:1rem">
  <p>
    <span class="de"><strong>ESM-2</strong> (Evolutionary Scale Modeling, Lin et al. 2023) ist ein
    Protein-Sprachmodell mit 650M Parametern, trainiert auf 250M UniRef50-Sequenzen.
    Es erzeugt pro Aminosäure-Token einen 1280-dimensionalen Einbettungsvektor, der evolutionäre,
    strukturelle und funktionelle Kontextinformation kodiert.</span>
    <span class="en"><strong>ESM-2</strong> (Evolutionary Scale Modeling, Lin et al. 2023) is a
    protein language model with 650M parameters trained on 250M UniRef50 sequences.
    It produces a 1280-dimensional embedding vector per amino acid token, encoding evolutionary,
    structural, and functional context.</span>
  </p>
  <table class="mini-table" style="margin-top:0.5rem">
    <thead><tr>
      <th>{_bi('Feature', 'Feature')}</th>
      <th>{_bi('Berechnung', 'Computation')}</th>
      <th>{_bi('Dimension nach PCA', 'Dim after PCA')}</th>
    </tr></thead>
    <tbody>
      <tr><td><code>esm_delta_mean</code></td>
          <td><span class="de">Mean-Pooling aller Token-Embeddings → 1280-d Sequenzrepräsentation. Delta = mean(Mut) − mean(WT)</span><span class="en">Mean-pooling of all token embeddings → 1280-d sequence representation. Delta = mean(mut) − mean(WT)</span></td>
          <td>50 (79.2 % Varianz)</td></tr>
      <tr><td><code>esm_delta_tok</code></td>
          <td><span class="de">Token-Embedding an der exakten Mutationsposition. Delta = tok(Mut) − tok(WT). Kodiert lokalen Kontext der Mutation</span><span class="en">Token embedding at the exact mutation position. Delta = tok(mut) − tok(WT). Encodes local mutational context</span></td>
          <td>50 (71.5 % Varianz)</td></tr>
      <tr><td><code>esm_cosine_sim</code></td>
          <td><span class="de">Kosinus-Ähnlichkeit zwischen WT- und Mut-Mean-Embedding. Misst globale Sequenzähnlichkeit; typisch 0.983–1.000 bei Punktmutationen</span><span class="en">Cosine similarity between WT and mut mean embeddings. Measures global sequence similarity; typically 0.983–1.000 for point mutations</span></td>
          <td>1 (Skalar)</td></tr>
    </tbody>
  </table>
  <p style="margin-top:0.5rem;font-size:0.88em;color:#6c757d">
    <span class="de"><strong>PCA-Reduktion:</strong> Wird ausschließlich auf den Train-Folds gefittet und dann auf Train+Test transformiert (kein Leakage).
    <strong>Ablation:</strong> Max-Pooling (statt Mean) und PCA-100 (statt 50) wurden getestet — kein Gewinn. Mean-Pooling + PCA-50 ist optimal.
    <strong>Vorberechnung:</strong> Embeddings sind einmalig in <code>data/esm_embeddings/</code> als <code>.pt</code>-Dateien gecacht.</span>
    <span class="en"><strong>PCA reduction:</strong> Fit exclusively on train folds, then transformed on train+test (no leakage).
    <strong>Ablation:</strong> Max-pooling (instead of mean) and PCA-100 (instead of 50) were tested — no improvement. Mean-pooling + PCA-50 is optimal.
    <strong>Precomputation:</strong> Embeddings are precomputed once and cached in <code>data/esm_embeddings/</code> as <code>.pt</code> files.</span>
  </p>
</div>

<h4>{_bi('C) Sequenzähnlichkeits-Analyse — Methode', 'C) Sequence Similarity Analysis — Method')}</h4>
<div class="info-card" style="margin-bottom:1.5rem">
  <p>
    <span class="de">Der <strong>5-mer Jaccard-Index</strong> dient als schneller Proxy für Sequenzidentität
    ohne paarweises Alignment. Für eine Proteinsequenz werden alle Teilstrings der Länge k=5
    extrahiert (5-mere). Die Ähnlichkeit zweier Proteine A und B ist:</span>
    <span class="en">The <strong>5-mer Jaccard index</strong> serves as a fast proxy for sequence identity
    without pairwise alignment. For a protein sequence, all substrings of length k=5 are extracted
    (5-mers). The similarity between two proteins A and B is:</span>
  </p>
  <p style="font-family:monospace;background:#f8f9fa;padding:0.5rem 1rem;border-radius:4px;margin:0.5rem 0">
    J(A, B) = |kmers(A) ∩ kmers(B)| / |kmers(A) ∪ kmers(B)|
  </p>
  <p>
    <span class="de">Wert 0 = keine gemeinsamen 5-mere, Wert 1 = identische k-mer-Zusammensetzung.
    Für jedes Test-Protein wird die <em>maximale</em> Jaccard-Ähnlichkeit zu allen 848 Trainingsprotein berechnet.
    Die Methode läuft in O(N·L) statt O(N²·L²) für paarweises Alignment (N = Proteine, L = Sequenzlänge).</span>
    <span class="en">Value 0 = no shared 5-mers, value 1 = identical k-mer composition.
    For each test protein the <em>maximum</em> Jaccard similarity to all 848 training proteins is computed.
    The method runs in O(N·L) instead of O(N²·L²) for pairwise alignment (N = proteins, L = sequence length).</span>
  </p>
  <p style="margin-top:0.5rem;font-size:0.88em;color:#6c757d">
    <span class="de"><strong>Limitation:</strong> Jaccard misst k-mer-Komposition, nicht Position.
    Verschiedene Proteine können kurze Sequenzmotive teilen (z.B. konservierte katalytische Reste),
    ohne homolog zu sein. Deshalb dient der Median (0.006) als Hauptmetrik — nicht das Maximum.</span>
    <span class="en"><strong>Limitation:</strong> Jaccard measures k-mer composition, not position.
    Different proteins can share short sequence motifs (e.g. conserved catalytic residues)
    without being homologous. Hence the median (0.006) is the key metric — not the maximum.</span>
  </p>
</div>

<h3>{_bi('Pipeline-Übersicht', 'Pipeline Overview')}</h3>
<div class="info-card" style="margin-bottom:1.5rem">
  <ol style="line-height:2">
    <li><code>load_dataset</code> + <code>parse_and_validate_kcat</code> &rarr; DataFrame</li>
    <li><code>classify_entries</code> &rarr; <code>is_wildtype</code>, <code>is_mutant</code>, <code>wt_aa</code>, <code>position</code>, <code>mut_aa</code></li>
    <li><code>build_pairs</code> &rarr; WT&rarr;Mutant pairs, <code>compute_delta_features</code> &rarr; delta features</li>
    <li><code>build_protein_level_cv_folds</code> &rarr; <code>fold</code> column (0–4&nbsp;=&nbsp;CV, 5&nbsp;=&nbsp;Test)</li>
    <li><code>train_cv</code> &rarr; per-fold metrics &nbsp;|&nbsp; <code>train_final</code> &rarr; final model + test metrics</li>
    <li><code>per_feature_r2</code> &rarr; standalone linear R² per feature</li>
    <li><code>save_run_json</code> + <code>generate_html_report</code> &rarr; reports/</li>
  </ol>
</div>
"""

    # ---- Experiment log ----
    log_html = ""
    if LOG_PATH.exists():
        log_text = LOG_PATH.read_text(encoding="utf-8")
        rendered = _render_log_md(log_text)
        log_html = f"""
<h3>{_bi('Experiment-Log', 'Experiment Log')}</h3>
<div class="info-card" style="font-size:0.88em">
  {rendered}
</div>
"""
    else:
        log_html = f"<p><em>{_bi('Kein Experiment-Log gefunden.', 'No experiment log found.')}</em></p>"

    return strategy_html + log_html


# ---------------------------------------------------------------------------
# Haupt-Reportgenerierung
# ---------------------------------------------------------------------------

def generate_html_report(output_path: str | Path = REPORT_PATH) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    run_files = sorted(RUNS_DIR.glob("*.json"), reverse=True)
    if not run_files:
        print("Keine Run-Dateien gefunden.")
        return output_path

    runs = []
    for f in run_files:
        with open(f) as fh:
            runs.append(json.load(fh))

    # Find best test RMSE for highlighting
    all_test_rmse = [r.get("test_metrics", {}).get("rmse", float("nan")) for r in runs]
    best_rmse_val = min((v for v in all_test_rmse if not np.isnan(v)), default=float("nan"))

    trend_b64 = _trend_chart_b64(list(reversed(runs)))

    # Summary-Tabelle
    summary_rows = ""
    for r in runs:
        tm = r.get("test_metrics", {})
        cv = r.get("cv_metrics", {}).get("mean", {})
        ts = r.get("timestamp", "?").replace("T", " ")
        cfg_r = r.get("config", {})
        t_rmse = tm.get("rmse", float("nan"))
        imp = (1.28 - t_rmse) / 1.28 * 100
        badge = f'<span class="badge" style="background:{"#28a745" if imp>5 else ("#ffc107" if imp>0 else "#dc3545")};color:#fff">{imp:+.1f}%</span>'
        is_best = (not np.isnan(t_rmse)) and abs(t_rmse - best_rmse_val) < 1e-6
        row_style = ' style="background:#e8f5e9;font-weight:600"' if is_best else ""
        split = cfg_r.get("split_strategy", "within_group")
        split_cell = ('<span class="badge" style="background:#28a745;color:#fff">protein-level</span>'
                      if split == "protein_level" else
                      '<span class="badge" style="background:#dc3545;color:#fff">within-group</span>')
        model_type = cfg_r.get("model", {}).get("type", "XGBoost")
        best_star = " &#9733;" if is_best else ""
        summary_rows += (
            f"<tr{row_style}>"
            f"<td><strong>{r.get('run_name','?')}{best_star}</strong></td>"
            f"<td style='font-size:0.8em;color:#6c757d'>{ts}</td>"
            f"<td style='text-align:center'>{len(cfg_r.get('feature_cols',[]))}</td>"
            f"<td><strong>{t_rmse:.4f}</strong></td>"
            f"<td>{tm.get('r2', float('nan')):.4f}</td>"
            f"<td>{cv.get('rmse', float('nan')):.4f}</td>"
            f"<td>{split_cell}</td>"
            f"<td><span class='badge'>{model_type}</span></td>"
            f"<td>{badge}</td>"
            f"</tr>\n"
        )

    # Tabs aufbauen
    tab_buttons  = f'<button class="tab-btn active" onclick="showTab(\'uebersicht\')">📊 {_bi("Übersicht", "Overview")}</button>\n'
    tab_contents = ""

    # Uebersichts-Tab
    tab_contents += f"""
<div id="tab-uebersicht" class="tab-content active">
  <h3>{_bi('Alle Runs im Vergleich', 'All Runs Compared')}</h3>
  <table class="metrics-table">
    <thead><tr>
      <th>{_bi('Run-Name', 'Run Name')}</th>
      <th>{_bi('Zeitstempel', 'Timestamp')}</th>
      <th>#F</th>
      <th>Test RMSE &darr;</th>
      <th>Test R² &uarr;</th>
      <th>CV RMSE</th>
      <th>Split</th>
      <th>Modell</th>
      <th>vs Baseline</th>
    </tr></thead>
    <tbody>{summary_rows}</tbody>
  </table>

  <h3>{_bi('RMSE-Verlauf', 'RMSE Trend')}</h3>
  <div style="text-align:center">{_img(trend_b64, "max-width:100%;")}</div>

  <h3>{_bi('Baselines (Referenz)', 'Baselines (Reference)')}</h3>
  <table class="mini-table">
    <thead><tr>
      <th>{_bi('Strategie', 'Strategy')}</th>
      <th>RMSE</th>
      <th>{_bi('Erklärung', 'Explanation')}</th>
    </tr></thead>
    <tbody>
      <tr>
        <td>{_bi('Immer 0 vorhersagen', 'Always predict 0')}</td>
        <td>1.56</td>
        <td>{_bi('Naivste Baseline: alle Mutationen haben keinen Effekt',
                 'Naivest baseline: all mutations have no effect')}</td>
      </tr>
      <tr>
        <td>{_bi('Immer Trainingsmittelwert vorhersagen', 'Always predict training mean')}</td>
        <td>1.28</td>
        <td>{_bi('Etwas besser, da der Mittelwert leicht negativ ist (Mutationen reduzieren k<sub>cat</sub> im Schnitt)',
                 'Slightly better since the mean is slightly negative (mutations reduce k<sub>cat</sub> on average)')}</td>
      </tr>
    </tbody>
  </table>

  <h3>{_bi('Zielvariable', 'Target Variable')}</h3>
  <p>
    <span class="de">Die Zielvariable ist
    <strong>Δlog₁₀(k<sub>cat</sub>) = log₁₀(k<sub>cat</sub><sup>Mutante</sup>) − log₁₀(k<sub>cat</sub><sup>Wildtyp</sup>)</strong>.</span>
    <span class="en">The target variable is
    <strong>Δlog₁₀(k<sub>cat</sub>) = log₁₀(k<sub>cat</sub><sup>mutant</sup>) − log₁₀(k<sub>cat</sub><sup>wildtype</sup>)</strong>.</span>
  </p>
  <p>
    <span class="de">Werte nahe 0 bedeuten keinen Effekt. Negative Werte bedeuten reduzierte Aktivität (häufig).
    Positive Werte bedeuten erhöhte Aktivität (selten, aber interessant für Protein-Engineering).</span>
    <span class="en">Values near 0 mean no effect. Negative values mean reduced activity (common).
    Positive values mean increased activity (rare but interesting for protein engineering).</span>
  </p>
  <p>
    <span class="de"><strong>Datensatz:</strong> 8.312 Einträge aus BRENDA/KEGG, 1.366 verwertbare (Enzym, Reaktion)-Paare.
    Nach Paarbildung: 5.437 WT→Mutante-Paare + 24.256 Mutante→Mutante-Paare = 29.693 Trainingspaare.</span>
    <span class="en"><strong>Dataset:</strong> 8,312 entries from BRENDA/KEGG, 1,366 usable (enzyme, reaction) pairs.
    After pairing: 5,437 WT&rarr;mutant pairs + 24,256 mutant&rarr;mutant pairs = 29,693 training pairs.</span>
  </p>

  <hr style="margin:1.5rem 0">
  {_summary_table_html(runs)}
  {_build_group_tabs_html(runs)}
</div>
"""

    # Tuning-Tab
    tab_buttons  += f'<button class="tab-btn" onclick="showTab(\'tuning\')">⚙️ {_bi("Hyperparameter-Tuning", "Hyperparameter Tuning")}</button>\n'
    tab_contents += f"""
<div id="tab-tuning" class="tab-content">
  <h3>{_bi('Hyperparameter-Tuning (Optuna)', 'Hyperparameter Tuning (Optuna)')}</h3>
  {_tuning_tab_content()}
</div>
"""

    # Methodology-Tab
    tab_buttons  += f'<button class="tab-btn" onclick="showTab(\'methodology\')">📋 {_bi("Methodik & Log", "Methodology & Log")}</button>\n'
    tab_contents += f"""
<div id="tab-methodology" class="tab-content">
  {_methodology_tab_content()}
</div>
"""

    generated_label = _bi(
        f'Generiert: {datetime.now().strftime("%d.%m.%Y %H:%M:%S")}',
        f'Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}'
    )
    runs_label = _bi(f'{len(runs)} Run(s)', f'{len(runs)} run(s)')
    goal_label = _bi(
        'Ziel: Δlog₁₀(k<sub>cat</sub>) vorhersagen aus Punktmutationen',
        'Goal: predict Δlog₁₀(k<sub>cat</sub>) from point mutations'
    )

    html = f"""<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="utf-8">
<title>kcat Prediction &mdash; Experiment Report</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif;
    margin: 0; background: #f0f2f5; color: #212529;
  }}
  /* Language toggle */
  body.lang-de .en {{ display: none; }}
  body.lang-de .de {{ display: inline; }}
  body.lang-en .de {{ display: none; }}
  body.lang-en .en {{ display: inline; }}
  .lang-toggle-btn {{
    float: right;
    background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.35);
    color: #fff; padding: 0.3rem 0.85rem;
    border-radius: 4px; cursor: pointer;
    font-size: 0.82rem; font-weight: 600;
    transition: background 0.15s;
  }}
  .lang-toggle-btn:hover {{ background: rgba(255,255,255,0.28); }}
  /* Layout */
  .page-header {{
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    color: #fff; padding: 1.5rem 2rem; margin-bottom: 0;
  }}
  .page-header h1 {{ margin: 0 0 0.3rem; font-size: 1.6rem; }}
  .page-header p  {{ margin: 0; color: #adb5bd; font-size: 0.9rem; }}
  .tab-bar {{
    background: #1a1a2e; padding: 0 2rem;
    display: flex; flex-wrap: wrap; gap: 0.25rem;
    border-bottom: 3px solid #4C72B0;
  }}
  .tab-btn {{
    background: transparent; border: none; color: #adb5bd;
    padding: 0.6rem 1.1rem; cursor: pointer; font-size: 0.88rem;
    border-bottom: 3px solid transparent; margin-bottom: -3px;
    transition: all 0.15s;
  }}
  .tab-btn:hover  {{ color: #fff; background: rgba(255,255,255,0.08); }}
  .tab-btn.active {{ color: #fff; border-bottom-color: #4C72B0; font-weight: 600; }}
  .content-area   {{ padding: 1.5rem 2rem; max-width: 1300px; margin: 0 auto; }}
  .tab-content    {{ display: none; }}
  .tab-content.active {{ display: block; }}
  h3 {{ color: #343a40; margin-top: 1.5rem; border-bottom: 2px solid #dee2e6; padding-bottom: 0.3rem; }}
  h4 {{ color: #495057; margin-top: 1.2rem; margin-bottom: 0.5rem; }}
  .run-header {{
    background: #fff; border-left: 5px solid #4C72B0;
    padding: 0.75rem 1rem; margin-bottom: 1rem;
    border-radius: 0 6px 6px 0; box-shadow: 0 1px 3px rgba(0,0,0,.1);
  }}
  .run-title {{ font-size: 1.2rem; font-weight: 700; color: #1a1a2e; margin-right: 1rem; }}
  .run-ts    {{ color: #6c757d; font-size: 0.85rem; margin-right: 1rem; }}
  .run-info  {{ color: #495057; font-size: 0.85rem; }}
  .metric-row {{ display: flex; gap: 1rem; flex-wrap: wrap; margin: 1rem 0; }}
  .metric-card {{
    background: #fff; border-radius: 8px; padding: 1rem 1.25rem;
    box-shadow: 0 1px 4px rgba(0,0,0,.12); min-width: 200px; flex: 1;
  }}
  .metric-label {{ font-size: 0.8rem; color: #6c757d; text-transform: uppercase; letter-spacing: .05em; }}
  .metric-val   {{ font-size: 2rem; font-weight: 700; color: #1a1a2e; line-height: 1.1; }}
  .metric-sub   {{ font-size: 0.8rem; color: #6c757d; margin-bottom: 0.5rem; }}
  .metric-badges {{ display: flex; flex-wrap: wrap; gap: 0.3rem; }}
  .badge {{
    display: inline-block; background: #e9ecef; border-radius: 4px;
    padding: 0.15rem 0.45rem; font-size: 0.78rem; font-weight: 600;
  }}
  .section-grid {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; margin: 1rem 0;
  }}
  @media (max-width: 800px) {{ .section-grid {{ grid-template-columns: 1fr; }} }}
  .metrics-table {{ border-collapse: collapse; width: 100%; background: #fff;
    font-size: 0.88rem; border-radius: 6px; overflow: hidden;
    box-shadow: 0 1px 3px rgba(0,0,0,.1); margin-bottom: 1rem; }}
  .metrics-table th {{ background: #1a1a2e; color: #fff; padding: 0.55rem 0.8rem; text-align: center; }}
  .metrics-table td {{ border-bottom: 1px solid #dee2e6; padding: 0.45rem 0.8rem; text-align: right; }}
  .metrics-table tr:last-child td {{ border-bottom: none; }}
  .metrics-table tr:hover td {{ background: #f8f9fa; }}
  .mini-table {{ border-collapse: collapse; width: 100%; font-size: 0.85rem;
    background: #fff; border-radius: 6px; overflow: hidden;
    box-shadow: 0 1px 3px rgba(0,0,0,.08); }}
  .mini-table th {{ background: #495057; color: #fff; padding: 0.4rem 0.7rem; }}
  .mini-table td {{ border-bottom: 1px solid #f0f0f0; padding: 0.35rem 0.7rem; }}
  .mini-table tfoot td {{ background: #f8f9fa; font-weight: 600; }}
  .feat-table {{ border-collapse: collapse; width: 100%; font-size: 0.84rem;
    background: #fff; border-radius: 6px; box-shadow: 0 1px 3px rgba(0,0,0,.08); }}
  .feat-table th {{ background: #343a40; color: #fff; padding: 0.45rem 0.8rem; text-align: left; }}
  .feat-table td {{ border-bottom: 1px solid #f0f0f0; padding: 0.5rem 0.8rem; vertical-align: top; }}
  .feat-table tr:hover td {{ background: #f8f9fa; }}
  .feat-table code {{ background: #e9ecef; padding: 1px 4px; border-radius: 3px; }}
  .info-card {{ background: #fff; border-radius: 6px; padding: 1rem 1.25rem;
    box-shadow: 0 1px 3px rgba(0,0,0,.1); }}
  p {{ line-height: 1.65; color: #495057; }}
  code {{ background: #e9ecef; padding: 2px 5px; border-radius: 3px; font-size: 0.88em; }}

  /* Summary overview box */
  .summary-box {{ background: #f8f9fa; border: 1px solid #dee2e6; border-radius: 8px;
    padding: 1.2rem 1.5rem; margin-bottom: 1.5rem; }}
  .summary-table td, .summary-table th {{ padding: 0.4rem 0.8rem; }}

  /* Group tabs (feature-set level) */
  .group-tab-bar {{ display: flex; gap: 4px; flex-wrap: wrap; margin-bottom: 0;
    border-bottom: 2px solid #dee2e6; padding-bottom: 0; }}
  .group-tab-btn {{ padding: 0.5rem 1.2rem; border: 1px solid #dee2e6; border-bottom: none;
    border-radius: 6px 6px 0 0; background: #f8f9fa; cursor: pointer; font-weight: 500;
    font-size: 0.95rem; color: #495057; transition: background 0.15s; }}
  .group-tab-btn:hover {{ background: #e9ecef; }}
  .group-tab-btn.active {{ background: #fff; color: #2c7be5;
    border-bottom: 2px solid #fff; margin-bottom: -2px; }}
  .group-tab-pane {{ display: none; padding: 1rem 0; }}
  .group-tab-pane.active {{ display: block; }}

  /* Collapsible run entries */
  .run-collapsible {{ border: 1px solid #dee2e6; border-radius: 6px;
    margin-bottom: 0.6rem; overflow: hidden; }}
  .run-summary {{ display: flex; justify-content: space-between; align-items: center;
    padding: 0.65rem 1rem; background: #f8f9fa; cursor: pointer;
    user-select: none; list-style: none; }}
  .run-summary::-webkit-details-marker {{ display: none; }}
  details[open] .run-summary {{ background: #e8f0fe; }}
  .run-summary-name {{ font-weight: 600; font-size: 0.95rem; }}
  .run-summary-meta {{ font-size: 0.82rem; color: #6c757d; }}
  .run-collapsible-body {{ padding: 1rem 1.2rem; border-top: 1px solid #dee2e6; }}
</style>
</head>
<body class="lang-de">

<div class="page-header">
  <button class="lang-toggle-btn" id="lang-btn" onclick="toggleLang()">EN</button>
  <h1>
    <span class="de">kcat Mutations-Vorhersage &mdash; Experiment-Bericht</span>
    <span class="en">kcat Mutation Prediction &mdash; Experiment Report</span>
  </h1>
  <p>{generated_label} &nbsp;|&nbsp; {runs_label} &nbsp;|&nbsp; {goal_label}</p>
</div>

<div class="tab-bar">
  {tab_buttons}
</div>

<div class="content-area">
  {tab_contents}
</div>

<script>
function showTab(id) {{
  document.querySelectorAll('.tab-content').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  event.target.classList.add('active');
}}

function showGroupTab(id) {{
  document.querySelectorAll('.group-tab-pane').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.group-tab-btn').forEach(b => b.classList.remove('active'));
  const pane = document.getElementById(id);
  if (pane) pane.classList.add('active');
  event.currentTarget.classList.add('active');
}}

function toggleLang() {{
  const body = document.body;
  const btn  = document.getElementById('lang-btn');
  if (body.classList.contains('lang-de')) {{
    body.classList.replace('lang-de', 'lang-en');
    btn.textContent = 'DE';
  }} else {{
    body.classList.replace('lang-en', 'lang-de');
    btn.textContent = 'EN';
  }}
}}
</script>
</body>
</html>"""

    output_path.write_text(html, encoding="utf-8")
    print(f"Bericht geschrieben -> {output_path}")
    return output_path


if __name__ == "__main__":
    generate_html_report()
