"""Checks on the committed IDRiD metadata table (synthetic patient ids and ages, derived eye)."""

import hashlib
from pathlib import Path

import pandas as pd
import pytest

SPLITS = Path(__file__).resolve().parents[1] / "data/splits/idrid"
CSV = SPLITS / "idrid_metadata_synthetic_v1.csv"

pytestmark = pytest.mark.skipif(not CSV.exists(), reason="IDRiD metadata not built")


@pytest.fixture(scope="module")
def meta() -> pd.DataFrame:
    return pd.read_csv(CSV)


def test_checksum_matches():
    expected = dict(
        reversed(line.split(maxsplit=1)) for line in (SPLITS / "SHA256SUMS").read_text().splitlines()
    )
    assert hashlib.sha256(CSV.read_bytes()).hexdigest() == expected[CSV.name]


def test_one_row_per_image_and_unique_ids(meta):
    assert len(meta) == 516
    assert meta.image_id.is_unique and meta.patient_id.is_unique
    assert not meta.duplicated(["source_folder", "source_image"]).any()
    assert meta.source_folder.value_counts().to_dict() == {"a. Training Set": 413, "b. Testing Set": 103}


def test_values_and_synthetic_flags(meta):
    assert set(meta.eye) == {"left", "right"}
    assert set(meta.eye_method) <= {"auto_optic_disc", "manual_review"}
    assert meta.age.between(25, 80).all()
    assert meta.patient_id_synthetic.all() and meta.age_synthetic.all()
    assert meta.dr_grade.value_counts().sort_index().tolist() == [168, 25, 168, 93, 62]
