"""
build_dashboard.py — Erzeugt reports/dashboard.html aus experiments/runs/*.json.

Usage:
    python scripts/build_dashboard.py

Ergebnisse, die nur im Log stehen (Ensemble, ESM-Ablation, Leakage-Check), sind unten in
LOG_ONLY_RUNS, ABLATION und LEAKAGE gepflegt — bei neuen Notebook-Experimenten dort ergänzen.
"""
import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "experiments" / "runs"
TEMPLATE = ROOT / "reports" / "dashboard_template.html"
OUT = ROOT / "reports" / "dashboard.html"
STATS = ROOT / "reports" / "dashboard_stats.json"
MULTIMUT = ROOT / "reports" / "multimut_preview.json"
NUMBERING = ROOT / "reports" / "numbering_fix.json"

# Ergebnisse aus Notebook-Experimenten, die (noch) kein Run-JSON haben — Quelle: experiments/log.md
LOG_ONLY_RUNS = [
    {
        "id": "2026-04-09_ensemble",
        "run_name": "ensemble_physchem_esm",
        "label": "Ensemble (Physchem ⌀ ESM)",
        "date": "2026-04-09",
        "feature_set": "combined",
        "model": "XGBoost-Ensemble",
        "split": "protein",
        "n_features": 108,
        "cv": {"rmse": 1.1725, "rmse_sd": 0.1487},
        "test": {"rmse": 1.4493, "r2": 0.1187},
        "source": "log",
        "note": "Mittelwert der Vorhersagen von Physchem- und ESM-Modell",
        "note_en": "Average of the physchem and ESM model predictions",
    },
]

ABLATION = {
    "date": "2026-04-10",
    "params": "best_params_combined.json für alle Varianten",
    "rows": [
        {"label": "Mean-Pooling · PCA-50", "set": "combined", "n": 108, "cv": 1.1536, "cv_sd": 0.1622, "rmse": 1.4251, "r2": 0.1502, "baseline": True},
        {"label": "Max-Pooling · PCA-50", "set": "combined", "n": 108, "cv": 1.1529, "cv_sd": 0.1551, "rmse": 1.4290, "r2": 0.1456},
        {"label": "Mean-Pooling · PCA-100", "set": "combined", "n": 208, "cv": 1.1565, "cv_sd": 0.1634, "rmse": 1.4261, "r2": 0.1490},
        {"label": "Mean-Pooling · PCA-50", "set": "esm", "n": 101, "cv": 1.1827, "cv_sd": 0.1377, "rmse": 1.4481, "r2": 0.1202, "baseline": True},
        {"label": "Max-Pooling · PCA-50", "set": "esm", "n": 101, "cv": 1.1827, "cv_sd": 0.1277, "rmse": 1.4630, "r2": 0.1020},
        {"label": "Mean-Pooling · PCA-100", "set": "esm", "n": 201, "cv": 1.1845, "cv_sd": 0.1364, "rmse": 1.4504, "r2": 0.1174},
    ],
}

LEAKAGE = {
    "date": "2026-04-09",
    "train_proteins": 848,
    "test_proteins": 169,
    "overlap": 0,
    "median_jaccard": 0.006,
    "mean_jaccard": 0.090,
    "bins": [
        {"label": "< 0.3 · entfernt", "n": 155},
        {"label": "0.3–0.5 · moderat", "n": 1},
        {"label": "≥ 0.5 · evtl. homolog", "n": 13},
    ],
    "very_similar": 8,
}

SET_LABEL = {"physchem": "Physchem", "esm": "ESM-2", "combined": "Combined"}


def _feature_set(cols):
    esm = [c for c in cols if c.startswith("esm_")]
    if not esm:
        return "physchem"
    return "esm" if len(esm) == len(cols) else "combined"


# Läufe der Mehrfachmutations-Erweiterung (Kapitel 9). Sie haben ein eigenes
# JSON-Schema und — wichtiger — einen anderen Test-Fold (8 035 statt 6 786 Paare),
# weil die k>=2-Paare auch im Test-Fold landen. In der Rangliste der Kapitel 1, 5
# und 10 hätten sie daher nichts zu suchen: der Vergleich wäre falsch.
MM_PREFIXES = ("multimut_", "additivity_", "kontrolle_")


def _is_mm(stem: str, run_name: str) -> bool:
    return any(stem.split("_", 1)[-1].startswith(p) or run_name.startswith(p)
               for p in MM_PREFIXES)


def _load_runs():
    runs = []
    for f in sorted(RUNS_DIR.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if _is_mm(f.stem, d.get("run_name", "")):
            continue
        cfg = d["config"]
        cols = cfg["feature_cols"]
        fs = _feature_set(cols)
        is_mlp = "mlp" in d["run_name"].lower()
        split = "protein" if cfg.get("split_strategy") == "protein_level" else "within"
        cvm, cvs = d["cv_metrics"]["mean"], d["cv_metrics"]["std"]
        imp = d.get("feature_importance") or {}
        total = sum(imp.values()) or 1.0
        esm_share = sum(v for k, v in imp.items() if k.startswith("esm_")) / total
        top = sorted(imp.items(), key=lambda kv: -kv[1])[:12]
        label = f"{SET_LABEL[fs]} · {len(cols)} Features"
        if is_mlp:
            label = f"MLP · {len(cols)} Features"
        runs.append({
            "id": f.stem,
            "run_name": d["run_name"],
            "label": label,
            "date": d["timestamp"][:10],
            "timestamp": d["timestamp"],
            "feature_set": fs,
            "model": "MLP" if is_mlp else "XGBoost",
            "split": split,
            "include_mut_mut": cfg.get("include_mut_mut", False),
            "n_features": len(cols),
            "features": [c for c in cols if not c.startswith("esm_")],
            "n_esm": sum(c.startswith("esm_") for c in cols),
            "cv": {"rmse": cvm["rmse"], "rmse_sd": cvs["rmse"], "mae": cvm["mae"], "r2": cvm["r2"], "r2_sd": cvs["r2"]},
            "folds": [{"fold": p["fold"], "rmse": p["rmse"], "r2": p["r2"], "n": p["n"]} for p in d["cv_metrics"]["per_fold"]],
            "test": {k: d["test_metrics"][k] for k in ("rmse", "mae", "r2", "n")},
            "importance": [{"name": k, "value": v / total} for k, v in top],
            "esm_share": esm_share if imp else None,
            "params": cfg.get("model", {}),
            "source": "json",
        })
    return runs


def _load_multimut_runs():
    """Läufe der Mehrfachmutations-Erweiterung für Kapitel 9 (None, falls keine da)."""
    runs, baseline, control = [], None, {}

    for f in sorted(RUNS_DIR.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        name = d.get("run_name", f.stem)
        if "additivity_baseline" in f.stem:
            baseline = {"subsets": {k: v for k, v in d.items() if isinstance(v, dict)},
                        "n_train": d.get("n_train_einzelpaare")}
        elif name.startswith("kontrolle_"):
            control[name] = {
                "test": d["test"], "subsets": d["subsets"],
                "n_features": d["n_features"], "cv_rmse": d["cv"]["rmse_mean"],
            }
        elif name.startswith("multimut_"):
            runs.append({
                "name": name,
                "encoding": d["encoding"],
                "geometry": bool(d["geometry"]),
                "esm": bool(d["esm"]),
                "n_features": d["n_features"],
                "n_pairs": d["n_pairs"],
                "test_n": d["test_n"],
                "cv_rmse": d["cv"]["rmse_mean"],
                "cv_std": d["cv"]["rmse_std"],
                "test": d["test"],
                "subsets": d["subsets"],
                "share": d["importance_share"],
            })

    if not runs:
        return None
    # Reihenfolge: mit ESM zuerst (stats, stats+geo, slots, slots+geo), dann ohne ESM
    runs.sort(key=lambda r: (not r["esm"], r["encoding"], r["geometry"]))
    return {"runs": runs, "baseline": baseline, "control": control}


def _load_stats():
    """Datensatz-/Fold-Statistiken aus scripts/compute_dashboard_stats.py (None, falls noch nicht erzeugt)."""
    if not STATS.exists():
        print(f"Hinweis: {STATS.name} fehlt — erst scripts/compute_dashboard_stats.py ausführen")
        return None
    return json.loads(STATS.read_text(encoding="utf-8"))


def _load_multimut():
    """Vorschau 1–x Mutationen aus scripts/compute_multimut_preview.py (None, falls noch nicht erzeugt)."""
    if not MULTIMUT.exists():
        print(f"Hinweis: {MULTIMUT.name} fehlt — erst scripts/compute_multimut_preview.py ausführen")
        return None
    return json.loads(MULTIMUT.read_text(encoding="utf-8"))


def build():
    data = {
        "runs": _load_runs() + LOG_ONLY_RUNS,
        "ablation": ABLATION,
        "leakage": LEAKAGE,
        "stats": _load_stats(),
        "multimut": _load_multimut(),
        "mmruns": _load_multimut_runs(),
        "numbering": json.loads(NUMBERING.read_text(encoding="utf-8")) if NUMBERING.exists() else None,
        "generated": date.today().isoformat(),
        "figures": sorted(p.name for p in (ROOT / "reports" / "figures").glob("*.png")),
    }
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", payload)
    OUT.write_text(html, encoding="utf-8")
    print(f"Dashboard geschrieben: {OUT}  ({len(data['runs'])} Runs, {len(data['figures'])} Abbildungen)")


if __name__ == "__main__":
    build()
