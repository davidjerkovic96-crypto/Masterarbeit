"""Tasks 3-5: Merkmalsblock pro Stelle, beide Kodierungen, Geometrieblock."""
import sys
import math
import pathlib

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from pipeline.features.multimut import (
    site_features, SITE_FEATURE_NAMES, GEO_FEATURE_NAMES,
    encode_slots, encode_stats,
    load_residue_coords, geometry_features, CONTACT_ANGSTROM,
)

ROOT = pathlib.Path(__file__).parent.parent
STRUCT_DIR = ROOT / "data" / "alphafold_structures"

SEQ = "ACDEFGHIKLMNPQRSTVWY" * 30   # Pos 1=A, 2=C, 9=K, 10=L
UID = "GIBTESNICHT"


# ------------------------------------------------------------------ Task 3

def test_site_features_liefert_alle_namen():
    f = site_features(SEQ, "C", 2, "A", UID)
    assert set(f) == set(SITE_FEATURE_NAMES)


def test_delta_folgt_projektkonvention_wt_minus_mut():
    """compute_delta_features rechnet prop(wt) - prop(mut). Gleiche Richtung hier."""
    from pipeline.features.physicochemical import AA_PROPS
    f = site_features(SEQ, "C", 2, "A", UID)
    erwartet = AA_PROPS["C"]["hydro"] - AA_PROPS["A"]["hydro"]
    assert f["delta_hydro"] == pytest.approx(erwartet)


def test_fehlende_struktur_gibt_nan_statt_fehler():
    f = site_features(SEQ, "C", 2, "A", UID)
    assert np.isnan(f["sasa_at_pos"])
    assert np.isnan(f["ss_helix"])
    assert not np.isnan(f["blosum62_score"])      # sequenzbasiert
    assert not np.isnan(f["delta_hydro"])


def test_site_features_reproduziert_einzelmutations_pipeline():
    """Die Werte muessen denen der bestehenden Einzelmutations-Pipeline entsprechen."""
    import pandas as pd
    from pipeline.features.physicochemical import compute_delta_features
    from pipeline.features.substitution import add_substitution_features

    row = pd.DataFrame([{
        "pair_type": "wt_mut", "wt_aa": "C", "position": 2, "mut_aa": "A",
        "b_wt_aa": None, "b_position": None, "b_mut_aa": None,
        "wt_sequence": SEQ, "sequence_length": len(SEQ),
        "UniprotID": UID, "rel_position": 2 / len(SEQ),
    }])
    alt = add_substitution_features(compute_delta_features(row)).iloc[0]
    neu = site_features(SEQ, "C", 2, "A", UID)

    for name in ["delta_hydro", "delta_volume", "delta_charge", "delta_polarity",
                 "delta_pI", "involves_gly_pro", "blosum62_score",
                 "window_mean_hydrophobicity", "window_mean_charge",
                 "window_blosum_conservation", "rel_position"]:
        assert neu[name] == pytest.approx(float(alt[name]), nan_ok=True), name


# ------------------------------------------------------------------ Task 4

def test_k1_reduziert_auf_einzelmutation():
    """Anti-Ziel-Schutz: bei k=1 und leerer A-Seite ist der Vektor informationsgleich."""
    f = site_features(SEQ, "C", 2, "A", UID)
    e = encode_stats([], [("C", 2, "A")], SEQ, UID)
    for name in SITE_FEATURE_NAMES:
        assert e[f"{name}_sum"] == pytest.approx(f[name], nan_ok=True), name
        assert e[f"{name}_min"] == pytest.approx(f[name], nan_ok=True), name
        assert e[f"{name}_max"] == pytest.approx(f[name], nan_ok=True), name
        assert e[f"lead_{name}"] == pytest.approx(f[name], nan_ok=True), name
        # Std ist 0 bei genau einer bekannten Mutation, aber NaN wenn das Merkmal
        # selbst unbekannt ist -- Unwissen darf nicht zu 0 werden.
        if np.isnan(f[name]):
            assert np.isnan(e[f"{name}_std"]), name
        else:
            assert e[f"{name}_std"] == pytest.approx(0.0), name


def test_encode_stats_ist_reihenfolgeunabhaengig():
    a = encode_stats([], [("C", 2, "A"), ("K", 9, "V")], SEQ, UID)
    b = encode_stats([], [("K", 9, "V"), ("C", 2, "A")], SEQ, UID)
    assert set(a) == set(b)
    for k in a:
        assert a[k] == pytest.approx(b[k], nan_ok=True), k


def test_summe_ist_additiv_ueber_die_mutationen():
    f1 = site_features(SEQ, "C", 2, "A", UID)
    f2 = site_features(SEQ, "K", 9, "V", UID)
    e = encode_stats([], [("C", 2, "A"), ("K", 9, "V")], SEQ, UID)
    assert e["delta_hydro_sum"] == pytest.approx(f1["delta_hydro"] + f2["delta_hydro"])
    assert e["delta_hydro_max"] == pytest.approx(max(f1["delta_hydro"], f2["delta_hydro"]))


def test_mittelwert_wuerde_diese_faelle_verwechseln():
    """Kern der Spec: Summe trennt, was der Mittelwert zusammenwirft."""
    einzeln = encode_stats([], [("C", 2, "A")], SEQ, UID)
    vierfach = encode_stats([], [("C", 2, "A"), ("K", 9, "V"),
                                 ("L", 10, "G"), ("A", 21, "G")], SEQ, UID)
    assert einzeln["delta_hydro_sum"] != pytest.approx(vierfach["delta_hydro_sum"])
    assert vierfach["n_mut_b"] == 4


def test_summe_ist_signiert_bei_mut_mut():
    """sum(B) - sum(A): entfernte Mutationen gehen negativ ein."""
    fa = site_features(SEQ, "C", 2, "A", UID)
    fb = site_features(SEQ, "K", 9, "V", UID)
    e = encode_stats([("C", 2, "A")], [("K", 9, "V")], SEQ, UID)
    assert e["delta_hydro_sum"] == pytest.approx(fb["delta_hydro"] - fa["delta_hydro"])


def test_leitmutation_ist_der_niedrigste_blosum_score():
    # C->A hat BLOSUM62 0, K->V hat -2  =>  Leitmutation ist K9V
    f_kv = site_features(SEQ, "K", 9, "V", UID)
    e = encode_stats([], [("C", 2, "A"), ("K", 9, "V")], SEQ, UID)
    assert e["lead_blosum62_score"] == pytest.approx(f_kv["blosum62_score"])


def test_slots_padden_mit_nan_nicht_null():
    e = encode_slots([], [("C", 2, "A")], SEQ, UID)
    assert not np.isnan(e["add1_blosum62_score"])
    assert np.isnan(e["add2_blosum62_score"])
    assert all(np.isnan(e[f"rem1_{n}"]) for n in SITE_FEATURE_NAMES)


def test_slots_nutzen_die_symmetrische_differenz():
    """Gemeinsame Mutationen stehen in keinem Slot."""
    e = encode_slots([("C", 2, "A"), ("K", 9, "V")],
                     [("C", 2, "A"), ("L", 10, "G")], SEQ, UID)
    assert e["n_mut_a"] == 2 and e["n_mut_b"] == 2
    f_lg = site_features(SEQ, "L", 10, "G", UID)
    f_kv = site_features(SEQ, "K", 9, "V", UID)
    assert e["add1_blosum62_score"] == pytest.approx(f_lg["blosum62_score"])
    assert e["rem1_blosum62_score"] == pytest.approx(f_kv["blosum62_score"])
    assert np.isnan(e["add2_blosum62_score"])


def test_slots_sind_nach_position_sortiert():
    e = encode_slots([], [("L", 10, "G"), ("C", 2, "A")], SEQ, UID)
    f_ca = site_features(SEQ, "C", 2, "A", UID)
    assert e["add1_blosum62_score"] == pytest.approx(f_ca["blosum62_score"])


# ------------------------------------------------------------------ Task 5

@pytest.fixture(scope="module")
def echte_struktur():
    pdb = next(STRUCT_DIR.glob("*.pdb"), None)
    if pdb is None:
        pytest.skip("keine AlphaFold-Strukturen vorhanden")
    return pdb.stem


def test_distanz_gegen_handrechnung(echte_struktur):
    coords = load_residue_coords(echte_struktur)
    assert coords is not None and len(coords) >= 10
    p1, p2 = sorted(coords)[0], sorted(coords)[9]
    a, b = coords[p1], coords[p2]
    erwartet = math.dist(a, b)

    g = geometry_features([("A", p1, "G"), ("A", p2, "G")], echte_struktur, prefix="b_")
    assert g["b_geo_min_dist"] == pytest.approx(erwartet, abs=1e-6)
    assert g["b_geo_max_dist"] == pytest.approx(erwartet, abs=1e-6)
    assert g["b_seq_min_sep"] == pytest.approx(abs(p2 - p1))


def test_kontaktzaehlung_nutzt_die_schwelle(echte_struktur):
    coords = load_residue_coords(echte_struktur)
    ps = sorted(coords)[:4]
    g = geometry_features([("A", p, "G") for p in ps], echte_struktur, prefix="b_")
    paare = [(i, j) for ii, i in enumerate(ps) for j in ps[ii + 1:]]
    erwartet = sum(1 for i, j in paare if math.dist(coords[i], coords[j]) < CONTACT_ANGSTROM)
    assert g["b_geo_n_contacts"] == erwartet


def test_glycin_faellt_auf_ca_zurueck(echte_struktur):
    """Glycin hat kein CB-Atom -- die Position muss trotzdem Koordinaten haben."""
    pdb = STRUCT_DIR / f"{echte_struktur}.pdb"
    gly_pos = set()
    for line in pdb.read_text().splitlines():
        if line.startswith("ATOM") and line[17:20].strip() == "GLY":
            gly_pos.add(int(line[22:26]))
    if not gly_pos:
        pytest.skip("kein Glycin in dieser Struktur")
    coords = load_residue_coords(echte_struktur)
    assert gly_pos <= set(coords)


def test_k1_gibt_nan(echte_struktur):
    g = geometry_features([("A", 5, "G")], echte_struktur, prefix="b_")
    assert set(g) == {f"b_{n}" for n in GEO_FEATURE_NAMES}
    assert all(np.isnan(v) for v in g.values())


def test_leere_menge_gibt_nan(echte_struktur):
    g = geometry_features([], echte_struktur, prefix="a_")
    assert all(np.isnan(v) for v in g.values())


def test_fehlende_struktur_gibt_nan_nicht_fehler():
    g = geometry_features([("C", 2, "A"), ("K", 9, "V")], UID, prefix="b_")
    assert all(np.isnan(v) for v in g.values())
