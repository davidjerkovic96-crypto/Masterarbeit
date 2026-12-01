"""Task 2: Paarbildung fuer k <= 4."""
import sys
import pathlib

import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from pipeline.features.multimut import build_pairs_multi, _nesting

ROOT = pathlib.Path(__file__).parent.parent


def test_nesting_nested():
    assert _nesting({("A", 1, "G")}, {("A", 1, "G"), ("B", 2, "G")}) == "nested"


def test_nesting_disjoint():
    assert _nesting({("A", 1, "G")}, {("B", 2, "G")}) == "disjoint"


def test_nesting_overlap():
    a = {("A", 1, "G"), ("C", 3, "G")}
    b = {("A", 1, "G"), ("B", 2, "G")}
    assert _nesting(a, b) == "overlap"


def test_nesting_none_bei_leerer_a_seite():
    """WT hat keine Mutationen -> nesting_type 'none'."""
    assert _nesting(set(), {("A", 1, "G")}) == "none"


@pytest.fixture(scope="module")
def pairs():
    from pipeline.data import load_dataset, parse_and_validate_kcat
    df = parse_and_validate_kcat(load_dataset(str(ROOT / "data" / "df_kcat_final.pkl")))
    return build_pairs_multi(df, max_k=4, correct_numbering=False, verbose=False)


def test_paarzahlen_entsprechen_der_messung(pairs):
    """Gegen die in der Spec protokollierten Zahlen.

    Beweist zugleich, dass die bestehenden 5 437 WT-Paare und 24 256 mut-mut-Paare
    unveraendert reproduziert werden.
    Die k>=2-Zahlen liegen unter der Rohzaehlung der Spec (699 / 4 786), weil drei
    Eintraege mit fehlerhafter Annotation verworfen werden (Pruef-Schwerpunkte 2 und 4):

      * P43387 traegt V18A *und* V18T, Q43445 traegt Y83L und Y83F -- zwei
        verschiedene Substitutionen an derselben Position, das kann nicht beides
        stimmen (conflicting_positions).
      * P03962 traegt Q215A/Y271F, hat aber nur 267 Aminosaeuren -- Position 271
        existiert nicht (off_sequence). Fuer so eine Zeile laesst sich keine
        Mutantensequenz und damit kein ESM-Embedding bilden.

    Alle drei haben k>=2, weshalb die Bestandszahlen unberuehrt bleiben.
    """
    multi = pairs["n_mut_a"].gt(1) | pairs["n_mut_b"].gt(1)
    counts = pairs.groupby(["pair_type", multi]).size()

    # Bestand: muss exakt reproduziert werden (Anti-Ziel der Spec)
    assert counts[("wt_mut", False)] == 5437
    assert counts[("mut_mut", False)] == 24256
    # Neu, nach Abzug der widerspruechlichen Eintraege
    assert counts[("wt_mut", True)] == 696
    assert counts[("mut_mut", True)] == 4773


def test_nesting_verteilung_entspricht_der_messung(pairs):
    multi = pairs["n_mut_a"].gt(1) | pairs["n_mut_b"].gt(1)
    neu = pairs[multi & pairs["pair_type"].eq("mut_mut")]
    v = neu["nesting_type"].value_counts()
    assert v["disjoint"] == 3415
    assert v["nested"] == 938
    assert v["overlap"] == 420


def test_wt_mut_paare_haben_leere_a_seite(pairs):
    wt = pairs[pairs["pair_type"].eq("wt_mut")]
    assert (wt["n_mut_a"] == 0).all()
    assert wt["nesting_type"].eq("none").all()


def test_k_hoechstens_4(pairs):
    assert pairs["n_mut_a"].max() <= 4
    assert pairs["n_mut_b"].max() <= 4


def test_delta_ist_b_minus_a(pairs):
    d = pairs["mut_log10kcat"] - pairs["wt_log10kcat"]
    assert (d - pairs["delta_log10kcat"]).abs().max() < 1e-9
