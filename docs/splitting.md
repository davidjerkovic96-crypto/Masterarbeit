# Splitting-Strategie

> Zuletzt aktualisiert: 2026-03-29 | Aktualisieren via `/thesis splitting`

## Problem: Group-Level Leakage

Die ursprüngliche Within-Group-Strategie teilte Mutanten derselben (UniprotID, KeggReactionID)-Gruppe auf Train und Test auf. Window-Features und ESM-Embeddings enthalten Sequenzkontext des Proteins — dadurch leckte Proteininformation vom Training ins Test-Set.

**Resultat:** Test R²=0.353 (altes Split) war stark aufgebläht.

## Lösung: Protein-Level Split

Alle Paare mit derselben `UniprotID` werden demselben Fold zugewiesen. Das Modell sieht ein Protein niemals gleichzeitig in Train und Test.

### Implementierung (`pipeline/splitting.py`)

```python
def build_protein_level_cv_folds(pairs_df, n_folds=5, test_fold=5, seed=42):
    # Alle UniprotIDs shufflen und gleichmäßig auf 6 Folds verteilen
    # Fold 5 = Test-Set (542 Paare, ~8.7% der Daten)
    # Folds 0-4 = Cross-Validation
```

### Zahlenbeispiel

| Split | Proteine | Paare |
|-------|----------|-------|
| Train + CV | ~1200 | ~5679 |
| Test (Fold 5) | ~166 | 542 |

### Auswirkung auf Ergebnisse

| Split-Strategie | Test RMSE | Test R² |
|-----------------|-----------|---------|
| Within-Group (leaky) | 1.091 | 0.353 |
| Protein-Level (korrekt) | ~1.486 | ~0.073 |

Der Unterschied zeigt: Das Modell hatte durch den alten Split implizit Zugriff auf Proteinsequenz-Kontext aus dem Training. Ein realistisches Generalisierungsszenario auf unbekannte Proteine war nicht gegeben.
