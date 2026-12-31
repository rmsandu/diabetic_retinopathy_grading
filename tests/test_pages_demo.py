"""GitHub Pages demo data (scripts/build_pages_demo.py): scored once, photos rebuilt from IDRiD."""

from __future__ import annotations

import json

import pytest

from tests.test_serving import make_fake_idrid, tiny_model_dir, write_fake_metadata  # noqa: F401


@pytest.fixture
def fake_idrid(tmp_path):
    make_fake_idrid(tmp_path / "idrid")
    write_fake_metadata(tmp_path / "meta.csv")
    return ["--idrid-dir", str(tmp_path / "idrid"), "--metadata-csv", str(tmp_path / "meta.csv"),
            "--demo-json", str(tmp_path / "demo.json")]


def test_scores_then_site_data(tmp_path, fake_idrid, tiny_model_dir, capsys):  # noqa: F811
    from scripts import build_pages_demo as bpd

    assert bpd.main([*fake_idrid, "--score", "--model-dir", str(tiny_model_dir), "--device", "cpu"]) == 0
    assert "QWK" in capsys.readouterr().out
    bundle = json.loads((tmp_path / "demo.json").read_text())
    ids = {c["imageId"] for c in bundle["cases"]}
    # 5 IDRiD photos + the 2 noisy examples; the EAM black frames are not in the public demo
    assert ids == {f"IDRID-I-000{i}" for i in range(1, 6)} | {"QC-NOISE-01", "QC-NOISE-02"}
    assert set(bundle["aiScores"]) == ids
    assert set(bundle["reference"]) == ids - {"QC-NOISE-01", "QC-NOISE-02"}
    assert bundle["aiScores"]["QC-NOISE-01"]["grade"] is None  # refused by the quality gate
    score = bundle["aiScores"]["IDRID-I-0001"]  # the shape api/data.py sends
    assert set(score) >= {"imageId", "grade", "confidence", "modelVersion", "status", "pReferable"}

    site = tmp_path / "site"
    assert bpd.main([*fake_idrid, "--out", str(site)]) == 0
    assert json.loads((site / "demo/demo.json").read_text()) == bundle
    for case in bundle["cases"]:
        assert (site / "demo" / case["image"]).read_bytes()[:2] == b"\xff\xd8"  # JPEG


def test_site_data_refuses_photos_that_were_not_scored(tmp_path, fake_idrid, tiny_model_dir):  # noqa: F811
    from scripts import build_pages_demo as bpd

    assert bpd.main([*fake_idrid, "--score", "--model-dir", str(tiny_model_dir), "--device", "cpu"]) == 0
    photo = next((tmp_path / "idrid").rglob("IDRiD_001.jpg"))
    photo.write_bytes(photo.read_bytes() + b"changed")
    with pytest.raises(SystemExit, match="differs from the one demo.json was scored on"):
        bpd.main([*fake_idrid, "--out", str(tmp_path / "site")])
