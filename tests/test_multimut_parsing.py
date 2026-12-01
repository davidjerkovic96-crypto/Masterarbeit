"""Task 1: Parsing und Positionspruefung fuer Mutationsmengen."""
import sys
import pathlib

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from pipeline.features.multimut import (
    parse_mutations,
    classify_multimut,
    apply_offsets_to_muts,
)


def test_parst_mehrere_mutationen_sortiert():
    assert parse_mutations("(D362A/R276K)") == [("R", 276, "K"), ("D", 362, "A")]


def test_parst_einzelmutation_wie_bisher():
    assert parse_mutations("(R276A)") == [("R", 276, "A")]


def test_dedupliziert_identische_mutationen():
    assert parse_mutations("A12G A12G") == [("A", 12, "G")]


def test_leere_annotation_gibt_leere_liste():
    assert parse_mutations(None) == []
    assert parse_mutations("wildtype") == []
    assert parse_mutations("()") == []


def _df(mutation, seq="ACDEFGHIKLMNPQRSTVWY" * 30):
    return pd.DataFrame({
        "Mutation": [mutation],
        "UniprotID": ["X"],
        "Sequence": [seq],
        "is_wildtype": [False],
    })


def test_widerspruechliche_position_wird_markiert():
    out = classify_multimut(_df("A12G/A12S"))
    assert out["multimut_reject"].iloc[0] == "conflicting_positions"


def test_k_groesser_4_wird_markiert():
    out = classify_multimut(_df("A1G/C2G/D3G/E4G/F5G"))
    assert out["multimut_reject"].iloc[0] == "too_many"


def test_position_ausserhalb_der_sequenz_wird_markiert():
    out = classify_multimut(_df("A12G/C9999S"))
    assert out["multimut_reject"].iloc[0] == "off_sequence"


def test_gueltige_doppelmutante_wird_akzeptiert():
    # Sequenz "ACDEFGHIKLMNPQRSTVWY"*30: Position 1 = A, Position 2 = C
    out = classify_multimut(_df("A1G/C2S"))
    assert out["multimut_reject"].iloc[0] is None
    assert out["n_mut"].iloc[0] == 2
    assert out["muts"].iloc[0] == [("A", 1, "G"), ("C", 2, "S")]


def test_wildtyp_hat_n_mut_null():
    df = _df("()")
    df["is_wildtype"] = [True]
    out = classify_multimut(df)
    assert out["n_mut"].iloc[0] == 0
    assert out["multimut_reject"].iloc[0] is None


def test_offset_wird_auf_jede_stelle_addiert():
    seq = "ACDEFGHIKLMNPQRSTVWY" * 30
    df = classify_multimut(_df("A2G/C3S"))     # passt nicht: pos 2 ist C, pos 3 ist D
    out = apply_offsets_to_muts(df, {"X": -1})  # mit Offset -1 passt es
    assert out["muts"].iloc[0] == [("A", 1, "G"), ("C", 2, "S")]
    assert bool(out["all_sites_match"].iloc[0]) is True


def test_all_sites_match_false_bei_falscher_annotation():
    out = apply_offsets_to_muts(classify_multimut(_df("W1G/C2S")), {})
    assert bool(out["all_sites_match"].iloc[0]) is False
