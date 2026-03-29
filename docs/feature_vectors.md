# Feature-Vektoren je Ansatz

> Zuletzt aktualisiert: 2026-03-29 | Aktualisieren via `/thesis feature_vectors`

## Physchem (7 Features)

Für jedes Wildtyp-Mutanten-Paar wird ein Differenz-Vektor aus Aminosäure-Properties berechnet (`pipeline/features/physicochemical.py`).

| Feature | Beschreibung | Quelle |
|---------|-------------|--------|
| `window_blosum_conservation` | Mittlere BLOSUM62-Konservierung im ±3-Fenster um die Mutationsposition | BLOSUM62 Matrix |
| `rel_position` | Relative Position der Mutation in der Sequenz (0=N-Terminus, 1=C-Terminus) | Sequenzlänge |
| `window_mean_charge` | Mittlere Ladung im ±3-Fenster | AA_PROPS dict |
| `blosum62_score` | BLOSUM62-Score der spezifischen Substitution (wt_aa → mut_aa) | BLOSUM62 Matrix |
| `sasa_at_pos` | Relative SASA an der Mutationsposition (normiert nach Tien 2013) | AlphaFold2 + Shrake-Rupley |
| `sasa_window_mean` | Mittlere relative SASA im ±3-Fenster | AlphaFold2 + Shrake-Rupley |
| `ss_helix` | Liegt die Mutationsposition in einer Alpha-Helix? (0/1) | AlphaFold2 + biotite annotate_sse |

**Feature-Vektor:** 7-dimensional

## ESM-2 (101 Features)

ESM-2 (650M Parameter, Layer 33) erzeugt pro Sequenz einen (L × 1280)-Embedding-Tensor (`pipeline/features/esm.py`).

Für jedes Paar (WT-Sequenz, Mutanten-Sequenz):
1. `delta_mean`: Differenz der mittleren Token-Embeddings über alle Positionen → 1280-dim → PCA-50 → **50 Features**
2. `delta_tok_at_pos`: Differenz der Token-Embeddings an der Mutationsposition → 1280-dim → PCA-50 → **50 Features**
3. `cosine_sim`: Kosinusähnlichkeit der beiden mittleren Embeddings → **1 Feature**

**Feature-Vektor:** 101-dimensional
**PCA-Varianz (50 Komponenten):** delta_mean ≈79%, delta_tok ≈72%

## Structural Features (Teil von Physchem)

Strukturfeatures werden aus AlphaFold2-Strukturen extrahiert (`pipeline/features/structural.py`).

- **SASA:** Shrake-Rupley-Algorithmus via biotite, normiert nach maximaler ASA je Aminosäure (Tien 2013)
- **pLDDT:** Per-Residue-Konfidenzwert aus AlphaFold2 (verworfen — zu wenig Varianz)
- **Secondary Structure:** biotite `annotate_sse` → Helix / Sheet / Loop

**Abdeckung:** 1143/1201 Proteine = 95.2% der Datensatz-Proteine haben AlphaFold2-Strukturen

## Combined (108 Features)

Konkatenation aus Physchem (7) + ESM (101) = **108 Features**

Feature-Importance (Combined, XGBoost): ESM-Features ~94%, Physchem-Features ~6%
