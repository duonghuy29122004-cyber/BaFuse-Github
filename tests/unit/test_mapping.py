import pytest

from src.data.mapping import observation_key, segment_signature, validate_source_cell
from src.data.soh_labels import expected_bol_source_part


def test_identity_and_bol():
    """Một khóa RPT gắn với đúng cell, còn Part 2 Groups 1–4 dùng BoL Part 1."""
    assert observation_key({"dataset_part": "Part 2", "physical_cell_id": "G4-Cell2", "rpt_index": "3"}) == (2, "G4-Cell2", 3)
    validate_source_cell("TPG4.3-Cell2.csv", "G4-Cell2")
    with pytest.raises(ValueError):
        validate_source_cell("TPG4.3-Cell1.csv", "G4-Cell2")
    assert [expected_bol_source_part(*key) for key in [(1, 4), (2, 4), (2, 5), (3, 10)]] == [1, 1, None, 3]


def test_segment_step_must_match():
    ref = "TPG4.3-Cell2.csv#step4:rows2-5"
    assert segment_signature(ref, 4)[1:] == (2, 5)
    with pytest.raises(ValueError):
        segment_signature(ref, 10)
