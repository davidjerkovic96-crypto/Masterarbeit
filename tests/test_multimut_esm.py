"""Task 6: ESM-Labels fuer Mutationsmengen."""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from pipeline.features.esm import multi_mut_label, _mut_label


def test_label_bei_k1_unveraendert():
    """Entscheidend: bestehende Embedding-Dateien bleiben gueltig."""
    assert multi_mut_label([("R", 276, "K")]) == "R276K"
    assert multi_mut_label([("R", 276, "K")]) == _mut_label("R", 276, "K")


def test_label_nach_position_sortiert():
    assert multi_mut_label([("D", 362, "A"), ("R", 276, "K")]) == "R276K_D362A"


def test_label_ist_reihenfolgeunabhaengig():
    a = multi_mut_label([("D", 362, "A"), ("R", 276, "K"), ("C", 10, "S")])
    b = multi_mut_label([("C", 10, "S"), ("D", 362, "A"), ("R", 276, "K")])
    assert a == b == "C10S_R276K_D362A"


def test_leere_menge_ist_wt():
    assert multi_mut_label([]) == "WT"
    assert multi_mut_label(None) == "WT"
