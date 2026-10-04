"""Generate Projektskizze as a Word document (.docx)."""

from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import os

REPORTS_DIR = os.path.join(os.path.dirname(__file__), "..", "reports", "figures")
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "docs", "projektarbeit", "projektskizze.docx")


# ── helpers ───────────────────────────────────────────────────────────────────

def set_cell_bg(cell, hex_color):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)

def heading(doc, text, level=1):
    p = doc.add_heading(text, level=level)
    run = p.runs[0] if p.runs else p.add_run(text)
    if level == 1:
        run.font.color.rgb = RGBColor(0x1a, 0x1a, 0x2e)
        run.font.size = Pt(14)
    elif level == 2:
        run.font.color.rgb = RGBColor(0x34, 0x3a, 0x40)
        run.font.size = Pt(12)
    return p

def body(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(7)
    p.paragraph_format.line_spacing = Pt(14)
    run = p.add_run(text)
    run.font.size = Pt(10.5)
    return p

def mixed(doc, parts):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(7)
    p.paragraph_format.line_spacing = Pt(14)
    for text, bold in parts:
        run = p.add_run(text)
        run.font.bold = bold
        run.font.size = Pt(10.5)
    return p

def bullet(doc, text):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.left_indent = Cm(0.5)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(text)
    run.font.size = Pt(10.5)
    return p

def caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.font.italic = True
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(0x6c, 0x75, 0x7d)
    p.paragraph_format.space_after = Pt(10)

def add_table(doc, headers, rows, col_widths=None, header_color="1a1a2e",
              bold_rows=None, highlight_rows=None):
    """bold_rows: set of row indices (0-based) to bold. highlight_rows: dict {idx: hex}."""
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = table.rows[0]
    for i, h in enumerate(headers):
        cell = hdr.cells[i]
        cell.text = h
        run = cell.paragraphs[0].runs[0]
        run.font.bold = True
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        run.font.size = Pt(9.5)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_cell_bg(cell, header_color)
    bold_rows = bold_rows or set()
    highlight_rows = highlight_rows or {}
    for ri, row in enumerate(rows):
        tr = table.rows[ri + 1]
        bg = highlight_rows.get(ri, "F8F9FA" if ri % 2 == 0 else "FFFFFF")
        for ci, val in enumerate(row):
            cell = tr.cells[ci]
            cell.text = str(val)
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = cell.paragraphs[0].runs[0]
            run.font.size = Pt(9.5)
            run.font.bold = ri in bold_rows
            set_cell_bg(cell, bg)
    if col_widths:
        for i, w in enumerate(col_widths):
            for row in table.rows:
                row.cells[i].width = Cm(w)
    doc.add_paragraph()
    return table

def add_figure(doc, path, cap_text, width_cm=14):
    if not os.path.exists(path):
        doc.add_paragraph(f"[Figure not found: {os.path.basename(path)}]")
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(path, width=Cm(width_cm))
    caption(doc, cap_text)

def divider(doc):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.space_before = Pt(2)
    pPr = p._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "4")
    bottom.set(qn("w:color"), "DEE2E6")
    pBdr.append(bottom)
    pPr.append(pBdr)

def finding(doc, num, bold_text, normal_text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.5)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(f"{num}.  {bold_text}  ")
    run.font.bold = True
    run.font.size = Pt(10.5)
    run = p.add_run(normal_text)
    run.font.size = Pt(10.5)


# ── document ──────────────────────────────────────────────────────────────────

doc = Document()
for section in doc.sections:
    section.top_margin    = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin   = Cm(3.0)
    section.right_margin  = Cm(2.5)

# ── Title block ───────────────────────────────────────────────────────────────
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(24)
run = p.add_run("Projektskizze — Master's Thesis Concept")
run.font.size = Pt(20)
run.font.bold = True
run.font.color.rgb = RGBColor(0x1a, 0x1a, 0x2e)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run(
    "Investigating Mutation Encoding Strategies to Enable\n"
    "Improved Prediction of kcat Fold Changes"
)
run.font.size = Pt(13)
run.font.bold = True
run.font.color.rgb = RGBColor(0x49, 0x50, 0x57)

doc.add_paragraph()

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run(
    "David Jerkovic  |  Projektarbeit (3 months)  |  April 2026\n"
    "Supervisor: Yvan Rousset  |  CCB, Heinrich Heine University Düsseldorf"
)
run.font.size = Pt(10)
run.font.color.rgb = RGBColor(0x6c, 0x75, 0x7d)

doc.add_paragraph()
divider(doc)
doc.add_paragraph()


# ── 1. Background & Motivation ────────────────────────────────────────────────
heading(doc, "1.  Background and Motivation", level=1)

body(doc,
    "Enzymes are the molecular machines of the cell, and their catalytic rate — "
    "measured by the turnover number kcat — determines how efficiently a metabolic "
    "pathway runs. A single amino acid substitution can shift kcat by orders of "
    "magnitude, either opening the door to more efficient biocatalysts or breaking "
    "enzyme function entirely. Predicting these changes computationally is a central "
    "challenge in protein engineering and computational biology."
)
body(doc,
    "The BRENDA enzyme database provides a large collection of curated kcat measurements "
    "across thousands of enzymes and organisms. When filtered for entries with clearly "
    "annotated single point mutations and matched wildtype–mutant pairs for the same "
    "enzyme–reaction combination, this yields a dataset well suited for paired "
    "mutation-effect modeling: rather than predicting absolute kcat values, the task "
    "becomes predicting the fold change caused by a specific substitution."
)
body(doc,
    "A central question in building such a model is how to encode the mutation itself. "
    "A single amino acid change simultaneously affects the local physicochemical "
    "environment, the broader sequence context, and potentially the three-dimensional "
    "structural neighborhood. These different aspects of a substitution are captured to "
    "varying degrees by different feature representations — from simple amino acid "
    "property differences to high-dimensional protein language model embeddings. "
    "This project work systematically investigated which encoding strategies carry "
    "predictive signal and how they can be most effectively combined, under a rigorous "
    "evaluation protocol that ensures results reflect generalization to proteins not "
    "seen during training."
)

doc.add_paragraph()


# ── 2. Dataset ────────────────────────────────────────────────────────────────
heading(doc, "2.  Dataset", level=1)

body(doc,
    "Data were sourced from the BRENDA enzyme database, filtered for curated kcat "
    "entries with unambiguous single point mutation annotation — both a wildtype and "
    "a mutant entry present for the same (UniprotID, KeggReactionID) pair. This paired "
    "structure is essential: it allows computing a true mutation delta rather than "
    "comparing across independent experiments. The final dataset contains 6,221 paired "
    "WT–mutant comparisons spanning 1,366 distinct enzyme–reaction groups."
)

add_table(doc,
    ["Property", "Value"],
    [
        ["Total BRENDA entries (after filtering)", "8,312"],
        ["Usable (UniprotID, KeggReactionID) groups", "1,366"],
        ["Pairwise WT→mutant comparisons (single point)", "5,437"],
        ["Mutant→mutant comparisons (included in training)", "24,256"],
        ["Total training pairs", "29,693"],
        ["Test set (protein-level hold-out, fold 5)", "542 pairs / 169 proteins"],
    ],
    col_widths=[9.5, 4.5],
    bold_rows=set(),
)

body(doc,
    "The target variable is Δlog₁₀(kcat) = log₁₀(kcat_mutant) − log₁₀(kcat_wildtype), "
    "computed from geometric means per BRENDA entry to reduce measurement noise. "
    "A value of +1 corresponds to a tenfold increase in catalytic rate; −1 to a tenfold "
    "decrease. The distribution is skewed toward negative values — mutations more "
    "commonly reduce activity than enhance it — with a standard deviation of roughly "
    "1.28 log units (the predict-mean baseline RMSE). Predicting zero for every "
    "mutation gives RMSE = 1.56, reflecting that mutations are on average not neutral."
)

doc.add_paragraph()


# ── 3. Methods ────────────────────────────────────────────────────────────────
heading(doc, "3.  Methods", level=1)

heading(doc, "3.1  Mutation Encoding Strategies Investigated", level=2)

body(doc,
    "Three fundamentally different approaches to encoding a point mutation were "
    "developed and compared. Each operates at a different level of biological "
    "abstraction and captures a different aspect of what changes when an amino acid "
    "is substituted."
)

mixed(doc, [
    ("A — Physicochemical encoding.  ", True),
    ("The most direct approach: represent the substitution as a vector of amino acid "
     "property differences. Seven features were used in the final set: "
     "Δhydrophobicity (Kyte & Doolittle), Δcharge (pH 7), Δpolarity (Grantham), "
     "ΔpI (isoelectric point), BLOSUM62 substitution score, window conservation "
     "(mean BLOSUM62 diagonal in a ±3 residue window), and window mean charge. "
     "Additional features tested but ultimately dropped due to near-zero or negative "
     "predictive contribution include Δside-chain volume, window hydrophobicity, "
     "Gly/Pro involvement flag, and |BLOSUM62| magnitude.", False),
])

mixed(doc, [
    ("B — Structural encoding (AlphaFold2).  ", True),
    ("Structural context from AlphaFold2 predicted structures was incorporated as "
     "two features: relative solvent-accessible surface area (SASA) at the mutation "
     "site (computed via Shrake–Rupley, normalized by Tien 2013 maximum ASA values), "
     "and mean SASA in the ±3 residue window. A secondary structure indicator "
     "(helix at position, via biotite) was tested and provided marginal additional "
     "signal. AlphaFold2 structure coverage was 95.2% (1,143 of 1,201 proteins).", False),
])

mixed(doc, [
    ("C — Protein language model encoding (ESM-2).  ", True),
    ("The pre-trained ESM-2 model (esm2_t33_650M_UR50D, 650M parameters, layer 33) "
     "was used to extract per-sequence embeddings for both wildtype and mutant. Two "
     "complementary mutation signals were computed: (i) delta_mean — the difference "
     "between mean-pooled full-sequence embeddings (1,280-d), capturing global "
     "sequence context changes; and (ii) delta_tok_at_pos — the token embedding "
     "difference at the exact mutated residue position (1,280-d), capturing local "
     "effects. A cosine similarity score between WT and mutant embeddings was added "
     "as a compact global similarity measure. Each 1,280-d vector was independently "
     "compressed via PCA (50 components), yielding 101 features total. PCA explained "
     "variance: 79.2% (delta_mean) and 71.5% (delta_tok).", False),
])

body(doc,
    "The ablation study (Section 4.3) specifically investigates which design choices "
    "within the ESM-2 encoding matter — pooling strategy (mean vs. max) and PCA "
    "dimensionality (50 vs. 100 components) — allowing us to identify the optimal "
    "configuration. An ensemble approach (averaging XGBoost predictions from physchem "
    "and ESM-only models) was also evaluated as an additional combining strategy."
)

doc.add_paragraph()

heading(doc, "3.2  Evaluation Protocol — Protein-Level Cross-Validation", level=2)

body(doc,
    "A protein-level split was implemented as the evaluation protocol: all pairs "
    "sharing the same UniprotID are grouped into the same fold. The model is therefore "
    "evaluated exclusively on proteins it has never seen during training — a genuinely "
    "out-of-distribution test condition. This is considerably stricter than the "
    "within-group or random splits commonly used in the literature."
)
body(doc,
    "The importance of getting this right became clear early in the project. The "
    "initial within-group split — where mutants from the same enzyme could appear "
    "in both train and test — gave Test R² = 0.353 for the physicochemical model. "
    "Switching to the protein-level split brought this to R² = −0.024 for the same "
    "model (8 features, untuned). The leakage operates through window features and "
    "ESM embeddings, which implicitly share sequence context across train and test "
    "when the same protein appears in both sets. A k-mer similarity analysis (5-mer "
    "Jaccard) confirmed the split's integrity: the median maximum similarity between "
    "any test protein and its nearest training neighbor is just 0.006, and 91.7% of "
    "test proteins have Jaccard < 0.3 to any training protein."
)
body(doc,
    "All reported results use 5-fold protein-level cross-validation with fold 5 as a "
    "fixed held-out test set (542 pairs, 169 proteins). Two model families were "
    "evaluated: XGBoost (gradient boosted trees) with Optuna TPE hyperparameter tuning "
    "(100–400 trials per feature set, SQLite-backed for resumability across sessions), "
    "and an MLP (256→128→64→32, BatchNorm, Dropout 0.3, early stopping with "
    "patience=30) as an alternative architecture on tabular features."
)

doc.add_paragraph()


# ── 4. Results ────────────────────────────────────────────────────────────────
heading(doc, "4.  Results", level=1)

heading(doc, "4.1  Full Run History", level=2)

body(doc,
    "Table 1 shows all 16 experimental runs in chronological order, making the "
    "progression of the work visible. The first seven runs used the leaky within-group "
    "split and are shown for reference only; all remaining runs use the corrected "
    "protein-level split and constitute the valid results."
)

add_table(doc,
    ["Run", "Split", "Model", "#F", "Test RMSE", "Test R²", "vs. Base"],
    [
        # Leaky runs
        ["baseline_physicochemical (Mar 4)", "within-group ⚠", "XGBoost", "4", "1.2130", "0.102", "+5.2%"],
        ["baseline_physicochemical (Mar 4)", "within-group ⚠", "XGBoost", "4", "1.2041", "0.115", "+5.9%"],
        ["baseline_physicochemical (Mar 4)", "within-group ⚠", "XGBoost", "4", "1.1989", "0.123", "+6.3%"],
        ["physchem + substitution", "within-group ⚠", "XGBoost", "8", "1.2088", "0.108", "+5.6%"],
        ["physchem + substitution", "within-group ⚠", "XGBoost", "8", "1.1626", "0.175", "+9.2%"],
        ["wt_mut + mut_mut", "within-group ⚠", "XGBoost", "8", "1.1884", "0.232", "+7.2%"],
        ["physchem_tuned ★ (Optuna 50 trials)", "within-group ⚠", "XGBoost", "8", "1.0908", "0.353", "+14.8%"],
        # Protein-level runs
        ["physchem 8-feat (untuned)", "protein-level", "XGBoost", "8", "1.5626", "−0.024", "−22%"],
        ["physchem 12-feat (Optuna 200)", "protein-level", "XGBoost", "12", "1.5208", "0.030", "−19%"],
        ["MLP 256→128→64→32", "protein-level", "MLP", "12", "1.5236", "0.026", "−19%"],
        ["physchem top-4 tuned", "protein-level", "XGBoost", "4", "1.5015", "0.054", "−17%"],
        ["ESM-2 only (Optuna 100)", "protein-level", "XGBoost", "101", "1.4503", "0.118", "−13%"],
        ["Combined (7 physchem + ESM)", "protein-level", "XGBoost", "105", "1.4266", "0.146", "−12%"],
        ["physchem structural 7-feat", "protein-level", "XGBoost", "7", "1.4863", "0.073", "−16%"],
        ["ESM-2 only, tuned", "protein-level", "XGBoost", "101", "1.4511", "0.117", "−13%"],
        ["Combined 7feat+ESM, tuned ★", "protein-level", "XGBoost", "108", "1.4138", "0.161", "−10%"],
    ],
    col_widths=[5.5, 2.8, 2.2, 1, 2.5, 2, 1.8],
    bold_rows={15},
    highlight_rows={6: "FFF3CD", 15: "D4EDDA"},
)

p = doc.add_paragraph()
run = p.add_run("Table 1. ")
run.font.italic = True
run.font.size = Pt(9)
run = p.add_run(
    "All 16 runs in chronological order. Yellow: best leaky run (within-group split, "
    "inflated by leakage). Green: best valid run (protein-level split). "
    "⚠ = within-group split, results not comparable to protein-level runs. "
    "Baseline RMSE (predict mean) = 1.280."
)
run.font.size = Pt(9)
run.font.color.rgb = RGBColor(0x6c, 0x75, 0x7d)
p.paragraph_format.space_after = Pt(10)

add_figure(
    doc,
    os.path.join(REPORTS_DIR, "esm_comparison.png"),
    "Figure 1. Test set performance across encoding strategies under the protein-level "
    "split (left: RMSE, right: R²). Physicochemical, ESM-2 only, and combined model.",
    width_cm=14,
)

heading(doc, "4.2  Feature-Level Signal Analysis", level=2)

body(doc,
    "To understand which individual features carry predictive signal, standalone linear "
    "R² was computed for each feature on the test set (a single feature, linear "
    "regression). Table 2 summarizes the most informative features across all encoding "
    "strategies."
)

add_table(doc,
    ["Feature", "Type", "Standalone R² (test)", "Notes"],
    [
        ["window_blosum_conservation", "Physchem", "0.069", "Strongest single feature; ±3 window conservation"],
        ["sasa_at_pos", "Structural", "0.033", "Relative SASA at mutation site (AlphaFold2)"],
        ["sasa_window_mean", "Structural", "0.029", "Mean SASA in ±3 window"],
        ["is_buried (SASA < 0.2)", "Structural", "0.008", "Binary burial flag"],
        ["rel_position", "Physchem", "0.008", "Relative position along sequence"],
        ["ss_helix", "Structural", "0.006", "Helix indicator (biotite)"],
        ["blosum62_score", "Physchem", "0.002", "WT→mutant substitution score"],
        ["delta_hydro", "Physchem", "0.004", "Δ hydrophobicity (Kyte & Doolittle)"],
        ["delta_charge", "Physchem", "~0", "Δ charge at pH 7"],
        ["window_mean_charge", "Physchem", "0.004", "Mean charge of ±3 window"],
        ["ESM-2 PCA features (101)", "PLM", "up to ~0.02 each", "Top PCs of delta_mean and delta_tok_at_pos"],
    ],
    col_widths=[4.5, 2.5, 3, 5],
    bold_rows={0},
)

caption(doc,
    "Table 2. Standalone linear R² per feature on the protein-level test set. "
    "window_blosum_conservation is by far the strongest individual predictor; "
    "structural features (SASA) rank second. Most physchem delta-features have "
    "near-zero linear signal but contribute nonlinearly in XGBoost."
)

body(doc,
    "XGBoost feature importance in the best combined model (108 features, protein-level) "
    "tells a complementary story: ESM-2 features dominate with 90.7% of total gain "
    "importance, while physicochemical and structural features contribute 9.3%. "
    "Despite the low individual linear R² of most physchem features, they contribute "
    "meaningful nonlinear signal through interactions — most clearly visible from the "
    "fact that the combined model (R² = 0.161) outperforms ESM-only (R² = 0.118) "
    "despite ESM dominating importance."
)

doc.add_paragraph()

heading(doc, "4.3  Key Findings", level=2)

finding(doc, 1,
    "Evaluation protocol determines everything.",
    "The same XGBoost model on the same 8 features goes from R² = 0.353 (within-group "
    "split) to R² = −0.024 (protein-level split). This collapse is not overfitting — "
    "it reveals that the within-group split was not testing generalization at all. "
    "Window features and ESM embeddings both share protein sequence context across "
    "train and test when pairs from the same protein appear on both sides of the split. "
    "Switching to a protein-level split — where every UniprotID is assigned entirely "
    "to one fold — eliminates this leakage and provides an honest measure of how well "
    "the model generalizes to unseen proteins."
)

finding(doc, 2,
    "ESM-2 protein language model embeddings are the dominant signal source.",
    "ESM-2 alone achieves Test R² = 0.118 under the protein-level split, more than "
    "doubling the explained variance of the best physicochemical-only model (R² = 0.054). "
    "This is remarkable because the ESM-2 model was never trained on kcat data — it "
    "learned a general protein sequence representation from evolutionary data alone. "
    "Feature importance in the combined model: ESM 90.7%, physchem/structural 9.3%."
)

finding(doc, 3,
    "Structural features add a complementary signal that ESM does not fully encode.",
    "SASA at the mutation site achieves a standalone linear R² = 0.033 and consistently "
    "appears in the top-5 combined model features despite ESM dominance. The combined "
    "model (physchem 7 features + ESM, Test R² = 0.161) outperforms ESM-only "
    "(R² = 0.118) by +0.043 R² — a meaningful gain for a task this difficult. "
    "Whether a residue is buried or surface-exposed carries information about how "
    "sensitive its position is to mutation, which ESM embeddings do not fully capture."
)

finding(doc, 4,
    "Feature selection improves generalization — less is more.",
    "Reducing physicochemical features from 12 to the top 4 (window_blosum_conservation, "
    "rel_position, window_mean_charge, blosum62_score) improved Test R² from 0.030 to "
    "0.054. Features with negative or near-zero linear R² do not just fail to help — "
    "they actively degrade generalization by adding variance the model has to filter out."
)

finding(doc, 5,
    "MLP and XGBoost are equivalent on tabular features.",
    "A four-layer MLP (256→128→64→32, BatchNorm, Dropout 0.3) trained on 12 "
    "physicochemical features achieves Test RMSE = 1.524, R² = 0.026 — essentially "
    "identical to XGBoost (RMSE = 1.521, R² = 0.030) on the same features. "
    "Deep learning offers no advantage on tabular feature vectors at this dataset "
    "scale. The MLP architecture only becomes relevant if the model receives direct "
    "sequence input (e.g., through fine-tuned embeddings)."
)

finding(doc, 6,
    "A solid baseline with clear room to grow.",
    "Reaching R² = 0.161 on completely unseen proteins — using frozen ESM-2 embeddings "
    "and a small set of structural features, without fine-tuning any model weights — "
    "demonstrates that the encoding approach captures genuine signal. The high "
    "fold-to-fold variance in CV (std ~0.14–0.16 RMSE) reflects the genuine difficulty "
    "of generalizing across diverse protein families rather than a model failure. "
    "The encoding strategies explored are still preliminary, and there is clear "
    "headroom in all three directions: richer ESM representations, structural "
    "features, and reaction context."
)

doc.add_paragraph()

heading(doc, "4.4  ESM-2 Encoding Ablation Study", level=2)

body(doc,
    "To systematically understand which design decisions within the ESM-2 encoding "
    "matter, five ablation variants were evaluated. Two hyperparameters were varied: "
    "the token aggregation strategy (mean vs. max pooling) and the number of PCA "
    "components retained (50 vs. 100). Each variant was run for both the combined "
    "model (physchem + ESM) and ESM-only. All variants used the same XGBoost "
    "hyperparameters (best_params_combined.json) to isolate the effect of the "
    "embedding choice."
)

add_table(doc,
    ["Variant", "Pooling", "PCA", "Config", "Test RMSE", "Test R²"],
    [
        ["Baseline (mean PCA-50)", "Mean", "50", "Combined", "1.425", "0.150"],
        ["A — max PCA-50", "Max", "50", "Combined", "1.429", "0.146"],
        ["B — mean PCA-100", "Mean", "100", "Combined", "1.426", "0.149"],
        ["C — ESM-only mean PCA-50", "Mean", "50", "ESM-only", "1.448", "0.120"],
        ["D — ESM-only max PCA-50", "Max", "50", "ESM-only", "1.463", "0.102"],
        ["E — ESM-only mean PCA-100", "Mean", "100", "ESM-only", "1.450", "0.117"],
        ["F — Ensemble (physchem avg ESM-only)", "—", "—", "Ensemble", "1.449", "0.119"],
    ],
    col_widths=[4.5, 2.2, 2, 2.5, 2.5, 2.1],
    bold_rows={0},
    highlight_rows={3: "F8F9FA", 4: "FFFFFF", 5: "F8F9FA", 6: "E8F4FD"},
)

caption(doc,
    "Table 3. ESM embedding ablation. Baseline (combined, mean, PCA-50) is bolded. "
    "Blue row: ensemble approach (averaging predictions from physchem and ESM-only "
    "models). All variants use the same XGBoost hyperparameters."
)

add_figure(
    doc,
    os.path.join(REPORTS_DIR, "esm_ablation.png"),
    "Figure 2. ESM ablation results across all six variants. "
    "Max-pooling consistently underperforms mean-pooling; PCA-100 provides no "
    "improvement over PCA-50 in either combined or ESM-only configuration.",
    width_cm=13,
)

body(doc,
    "Three conclusions emerge from the ablation:"
)
bullet(doc,
    "Mean-pooling outperforms max-pooling in all configurations, and the gap is "
    "larger for ESM-only (R² 0.102 vs. 0.120) than for combined (0.146 vs. 0.150). "
    "The mutation signal appears to be distributed across the average of all token "
    "representations — concentrating on the strongest activations loses useful "
    "information spread across the sequence."
)
bullet(doc,
    "Increasing PCA components from 50 to 100 (capturing ~75% → ~90% of ESM variance) "
    "provides essentially no benefit. The additional components encode noise rather than "
    "mutation-relevant signal. Mean-pooling with PCA-50 was already the optimal "
    "configuration — a result that validates the original design choice."
)
bullet(doc,
    "The ensemble approach (simple averaging of physchem and ESM-only predictions, "
    "Test R² = 0.119) performs no better than ESM-only alone — it does not combine "
    "the two sources of information synergistically. The combined XGBoost model "
    "(R² = 0.161) is clearly superior because it learns the interaction between "
    "physchem and ESM features internally, rather than averaging post-hoc predictions."
)

add_figure(
    doc,
    os.path.join(REPORTS_DIR, "esm_pred_vs_actual.png"),
    "Figure 3. Predicted vs. actual Δlog₁₀(kcat) on the test set for the best model "
    "(XGBoost combined, 108 features, protein-level split). Each point = one WT–mutant "
    "pair. The model captures the trend but shows high residual variance, especially "
    "for extreme kcat changes — a known challenge for out-of-distribution generalization.",
    width_cm=12,
)

doc.add_paragraph()

# ── 5. Thesis Concept ─────────────────────────────────────────────────────────
heading(doc, "5.  Concept of the Master's Thesis", level=1)

body(doc,
    "The project work established a rigorous, reproducible baseline and answered "
    "a first set of questions about mutation encoding. The Master's thesis takes "
    "these results as a foundation and systematically pushes further: which encoding "
    "strategies can close the remaining gap, and can the approach scale to multi-site "
    "mutations and other kinetic targets?"
)

doc.add_paragraph()

heading(doc, "5.1  Improved Encoding for Single-Point Mutations", level=2)

body(doc,
    "The current ESM encoding is relatively simple — a mean delta embedding and a "
    "token-level delta — and the ablation study shows this is already close to the "
    "ceiling of what PCA-compressed mean/max pooling can achieve. The thesis will "
    "explore more expressive alternatives: context-window embeddings that focus the "
    "representation on the local neighborhood of the mutation site rather than the "
    "full sequence; combinations of different ESM layers (not only layer 33); and "
    "learned weighting between global and local embedding signals."
)
body(doc,
    "Two additional information sources will be incorporated as new encoding "
    "dimensions:"
)
bullet(doc,
    "Evolutionary couplings from multiple sequence alignments (MSA): co-evolutionary "
    "signals between residue pairs that indicate how constrained each position is in "
    "sequence space. Strong coupling at a mutation site suggests functional importance "
    "and may correlate with kcat sensitivity — information not captured by ESM-2's "
    "single-sequence embeddings."
)
bullet(doc,
    "Reaction and substrate context: EC number, reaction class, and substrate "
    "descriptors (molecular weight, SMILES fingerprints). Mutations at active-site "
    "residues likely behave differently depending on the catalytic mechanism and "
    "substrate, yet current models treat all mutations equivalently regardless of "
    "biochemical context. Incorporating this information could substantially improve "
    "predictions for catalytically critical substitutions."
)

heading(doc, "5.2  Extending to Multi-Site Mutations", level=2)

body(doc,
    "Single point mutations are a useful starting point, but protein engineering "
    "practice commonly involves multiple simultaneous substitutions. The current "
    "encoding cannot handle this — it was designed for exactly one changed residue. "
    "Extending the pipeline to multi-site mutations requires solving a position-aware "
    "aggregation problem: there is no straightforward way to combine per-residue "
    "delta embeddings when the number of mutations varies across examples."
)
body(doc,
    "Candidate approaches include positional encoding schemes that represent each "
    "mutation site independently with its position before aggregating across sites, "
    "and attention-based pooling that learns to weight mutation sites by their "
    "individual importance. The dataset will be augmented with multi-mutation "
    "entries from BRENDA and ProtaBank to provide sufficient training signal."
)

heading(doc, "5.3  Structure-Based Encoding via Graph Neural Networks", level=2)

body(doc,
    "As a structural complement to the ESM sequence-based approach, graph neural "
    "networks (GNNs) on AlphaFold2 protein structure graphs will be evaluated. "
    "Representing the protein as a residue-level graph with edges encoding spatial "
    "proximity allows a GNN to explicitly model the structural neighborhood around "
    "the mutation site — potentially capturing effects like steric clashes, "
    "burial changes, and contact-density shifts that are only implicitly encoded in "
    "sequence-based embeddings. The comparison will quantify how much explicit "
    "structural reasoning adds beyond what ESM-2 already encodes implicitly."
)

heading(doc, "5.4  Generalization Across Kinetic Targets", level=2)

body(doc,
    "Beyond kcat, the pipeline will be applied to related enzyme kinetic parameters "
    "(Km, kcat/Km) as mutation-induced delta values, testing whether the learned "
    "mutation representations transfer across kinetic targets. A joint multi-task "
    "model predicting several parameters simultaneously may outperform single-target "
    "models by sharing learned representations across related prediction objectives."
)

heading(doc, "Proposed Thesis Title", level=2)

mixed(doc, [
    ("Investigating Mutation Encoding Strategies to Enable Improved Prediction of "
     "kcat Fold Changes", True),
])

body(doc, "Alternative formulations under discussion:")
bullet(doc, '"Encoding Mutational Effects on Enzyme Kinetics: From Single Substitutions to Multi-Site Variants"')
bullet(doc, '"Feature Representations for Mutation-Induced kcat Changes: Sequence, Structure, and Reaction Context"')

doc.add_paragraph()
divider(doc)

# ── Appendix ──────────────────────────────────────────────────────────────────
heading(doc, "Appendix: Sequence Similarity Leakage Check", level=1)

body(doc,
    "To verify that the protein-level split creates a genuine out-of-distribution "
    "test condition, pairwise 5-mer Jaccard similarity was computed between each "
    "test protein and all 848 training proteins. Results confirm there is no "
    "systematic sequence leakage: the median maximum similarity is 0.006, and "
    "91.7% of test proteins have Jaccard < 0.3 to their nearest training neighbor. "
    "The 7.7% of test proteins with higher similarity (≥ 0.5) likely represent "
    "enzyme homologs from different organisms — an expected and unavoidable feature "
    "of any real-world generalization scenario, not a methodological artifact."
)

add_table(doc,
    ["Similarity range", "# Test proteins", "Fraction"],
    [
        ["< 0.3 (distant)", "155", "91.7%"],
        ["0.3 – 0.5 (moderate)", "1", "0.6%"],
        ["≥ 0.5 (potentially homologous)", "13", "7.7%"],
        ["> 0.8 (highly similar)", "8", "4.7%"],
    ],
    col_widths=[5.5, 4, 3],
    bold_rows=set(),
)

caption(doc,
    "Table A1. Distribution of maximum 5-mer Jaccard similarity from each test "
    "protein to its nearest training neighbor. Train proteins: 848; test proteins: 169."
)

add_figure(
    doc,
    os.path.join(REPORTS_DIR, "sequence_similarity_leakage_check.png"),
    "Figure A1. Distribution of maximum 5-mer Jaccard similarity for all 169 test "
    "proteins. The vast majority are sequentially distant from the training set, "
    "confirming a genuine out-of-distribution evaluation.",
    width_cm=12,
)

# ── Save ──────────────────────────────────────────────────────────────────────
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
doc.save(OUT_PATH)
print(f"Saved: {OUT_PATH}")
