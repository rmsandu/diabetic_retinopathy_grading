"""Serving pipeline tests with a tiny random-weights SwinV2.

No trained weights or network needed: these check plumbing (shapes, probabilities, quality gate,
API contract, IDRiD catalog), not model quality.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

pytest.importorskip("cv2")
pytest.importorskip("fastapi")
torch = pytest.importorskip("torch")
from transformers import Swinv2Config, Swinv2ForImageClassification

REPO = Path(__file__).resolve().parents[1]
LABELS = ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR"]


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("model") / "clean_v1_A_ce_512"
    cfg = Swinv2Config(
        image_size=64, patch_size=4, embed_dim=24, depths=[1, 1, 1, 1], num_heads=[1, 1, 2, 2],
        window_size=4, num_labels=5,
        id2label=dict(enumerate(LABELS)), label2id={v: k for k, v in enumerate(LABELS)},
    )
    torch.manual_seed(0)
    Swinv2ForImageClassification(cfg).save_pretrained(d)
    pre = json.loads((REPO / "models/clean_v1_A_ce_512/preprocessor_config.json").read_text())
    pre["size"] = {"height": 64, "width": 64}
    (d / "preprocessor_config.json").write_text(json.dumps(pre))
    (d / "calibration.json").write_text(
        json.dumps({"temperature": 1.5, "uncertainty_max_prob": 0.65, "uncertainty_margin": 0.15})
    )
    return d


def fundus_like(seed: int = 0, size=(400, 300)) -> Image.Image:
    """Orange disc with dark 'vessels' and noise on black: passes the quality gate."""
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", size, (0, 0, 0))
    draw = ImageDraw.Draw(img)
    w, h = size
    draw.ellipse([w * 0.1, h * 0.05, w * 0.9, h * 0.95], fill=(190, 90, 40))
    for _ in range(25):
        x0, y0 = rng.integers(w * 0.2, w * 0.8), rng.integers(h * 0.2, h * 0.8)
        draw.line([x0, y0, x0 + rng.integers(-80, 80), y0 + rng.integers(-80, 80)],
                  fill=(110, 30, 20), width=3)
    arr = np.asarray(img).astype(np.int16) + rng.integers(-8, 8, (h, w, 3))
    arr[np.asarray(img).sum(axis=2) == 0] = 0
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def jpeg_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


# ---------- synthetic IDRiD + metadata -----------------------------------------------------
def make_fake_idrid(root: Path, n_train=3, n_test=2) -> None:
    for split, n, folder, csv_name in [
        ("train", n_train, "a. Training Set", "a. IDRiD_Disease Grading_Training Labels.csv"),
        ("test", n_test, "b. Testing Set", "b. IDRiD_Disease Grading_Testing Labels.csv"),
    ]:
        img_dir = root / "B. Disease Grading/1. Original Images" / folder
        img_dir.mkdir(parents=True, exist_ok=True)
        lab_dir = root / "B. Disease Grading/2. Groundtruths"
        lab_dir.mkdir(parents=True, exist_ok=True)
        with (lab_dir / csv_name).open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Image name", "Retinopathy grade", "Risk of macular edema "])
            for i in range(1, n + 1):
                name = f"IDRiD_{i:03d}"
                fundus_like(i + (100 if split == "test" else 0), (1200, 800)).save(img_dir / f"{name}.jpg")
                w.writerow([name, i % 5, i % 3])


def write_fake_metadata(path: Path, n_train=3, n_test=2, bad_grade_for=None) -> None:
    """Same columns as data/splits/idrid/idrid_metadata_synthetic_v1.csv."""
    cols = ["image_id", "patient_id", "eye", "age", "source_folder", "source_image", "dr_grade",
            "dme_risk", "eye_method", "patient_id_synthetic", "age_synthetic"]
    rows, k = [], 0
    for folder, n in [("a. Training Set", n_train), ("b. Testing Set", n_test)]:
        for i in range(1, n + 1):
            k += 1
            iid = f"IDRID-I-{k:04d}"
            grade = (i % 5 + 1) % 5 if iid == bad_grade_for else i % 5
            rows.append([iid, f"IDRID-P-{k:04d}", "left" if k % 2 else "right", 40 + k, folder,
                         f"IDRiD_{i:03d}", grade, i % 3, "auto_optic_disc", True, True])
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)


def test_catalog_joins_metadata_and_files(tmp_path):
    from scripts.idrid_catalog import load_catalog

    make_fake_idrid(tmp_path / "idrid")
    write_fake_metadata(tmp_path / "meta.csv")
    rows = load_catalog(tmp_path / "idrid", tmp_path / "meta.csv")
    assert [r["image_id"] for r in rows] == [f"IDRID-I-{k:04d}" for k in range(1, 6)]
    r = rows[4]  # test folder, IDRiD_002
    assert r["source_image"] == "IDRiD_002" and "Testing" in r["file_path"]
    assert r["true_grade"] == 2 and r["age_synthetic"] is True and r["eye"] in ("left", "right")

    write_fake_metadata(tmp_path / "bad.csv", bad_grade_for="IDRID-I-0002")
    with pytest.raises(ValueError, match="Grade mismatch"):
        load_catalog(tmp_path / "idrid", tmp_path / "bad.csv")


def test_catalog_matches_committed_metadata_columns():
    meta = REPO / "data/splits/idrid/idrid_metadata_synthetic_v1.csv"
    if not meta.exists():
        pytest.skip("metadata CSV not in this checkout")
    header = meta.read_text().splitlines()[0].split(",")
    for col in ["image_id", "patient_id", "eye", "age", "source_folder", "source_image",
                "dr_grade", "dme_risk", "eye_method", "patient_id_synthetic", "age_synthetic"]:
        assert col in header


def test_identical_files_inside_idrid_are_kept_once(tmp_path):
    from scripts.idrid_catalog import drop_content_duplicates, file_sha256, load_catalog

    make_fake_idrid(tmp_path / "idrid")
    write_fake_metadata(tmp_path / "meta.csv")
    src = tmp_path / "idrid/B. Disease Grading/1. Original Images"
    (src / "b. Testing Set/IDRiD_002.jpg").write_bytes((src / "a. Training Set/IDRiD_003.jpg").read_bytes())
    rows = load_catalog(tmp_path / "idrid", tmp_path / "meta.csv")
    for r in rows:
        r["source_sha256"] = file_sha256(r["file_path"])
    kept, dropped = drop_content_duplicates(rows)
    assert len(kept) == 4 and "IDRID-I-0005" not in {r["image_id"] for r in kept}
    assert [(a["image_id"], b["image_id"]) for a, b in dropped] == [("IDRID-I-0003", "IDRID-I-0005")]


def make_fake_eam_black(eam_dir: Path) -> None:
    """The two EAM files named in the quality-example manifest, as black frames."""
    for k, rel in enumerate(("val/0/35762_left-600.jpg", "train/0/3517_left-600.jpg")):
        (eam_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        (eam_dir / rel).write_bytes(jpeg_bytes(Image.new("RGB", (600 + k, 600), (2, 2, 2))))


def test_quality_examples_are_refused_by_the_gate(tmp_path):
    from src import quality_examples, quality_gate

    make_fake_idrid(tmp_path / "idrid")
    write_fake_metadata(tmp_path / "meta.csv")
    make_fake_eam_black(tmp_path / "eam")
    rows = quality_examples.example_rows(tmp_path / "eam", tmp_path / "idrid", tmp_path / "meta.csv")
    flags = {r["image_id"]: quality_gate.assess(r["data"])["flags"] for r in rows}
    assert flags == {"QC-BLACK-01": ["black"], "QC-BLACK-02": ["black"],
                     "QC-NOISE-01": ["noisy"], "QC-NOISE-02": ["noisy"]}
    again = quality_examples.example_rows(tmp_path / "eam", tmp_path / "idrid", tmp_path / "meta.csv")
    assert [r["source_sha256"] for r in rows] == [r["source_sha256"] for r in again]  # deterministic


# ---------- predictor -----------------------------------------------------------------------
def test_predictor_outputs(tiny_model_dir):
    from src.inference import Predictor

    p = Predictor.load(tiny_model_dir, device="cpu")
    assert p.temperature == 1.5 and p.model_version.startswith("clean_v1_A_ce_512@")
    out = p.predict(fundus_like())
    probs = np.array(list(out["probabilities"].values()))
    assert list(out["probabilities"]) == LABELS
    assert probs.sum() == pytest.approx(1.0, abs=1e-6)
    assert out["status"] == "graded" and out["quality"]["tier"] in ("ok", "poor")
    assert out["pred_grade"] == int(probs.argmax())
    assert out["p_referable"] == pytest.approx(probs[2:].sum())
    assert out["referable"] == (out["pred_grade"] >= 2)


def test_black_image_is_ungradable(tiny_model_dir):
    from src.inference import Predictor

    out = Predictor.load(tiny_model_dir, device="cpu").predict(Image.new("RGB", (300, 300)))
    assert out["status"] == "ungradable" and out["pred_grade"] is None
    assert out["probabilities"] is None and out["p_referable"] is None and out["referable"] is None
    assert "black" in out["quality"]["flags"] and "no grade is given" in out["uncertainty_reason"]


def noisy_fundus(seed: int = 0, sigma: float = 150) -> Image.Image:
    """A fundus buried in Gaussian noise, after a JPEG round trip (what the API receives)."""
    a = np.asarray(fundus_like(seed, (1024, 680)), np.float32)
    a = a + np.random.default_rng(seed).normal(0, sigma, a.shape)
    buf = io.BytesIO()
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(buf, "JPEG", quality=92)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def test_gate_runs_before_the_model(tiny_model_dir, monkeypatch):
    from src.inference import Predictor

    p = Predictor.load(tiny_model_dir, device="cpu")
    seen = []
    real_logits = p.logits

    def spy(images):
        seen.append(len(images))
        return real_logits(images)

    monkeypatch.setattr(p, "logits", spy)
    batch = [fundus_like(1), Image.new("RGB", (300, 300)), noisy_fundus(2), fundus_like(3)]
    out = p.predict_batch(batch)
    assert seen == [2]  # only the two gradable photos reached the model
    assert [o["status"] for o in out] == ["graded", "ungradable", "ungradable", "graded"]
    assert out[1]["quality"]["flags"] == ["black"] and out[2]["quality"]["flags"] == ["noisy"]
    assert out[0]["probabilities"] and out[3]["probabilities"] and out[2]["probabilities"] is None

    seen.clear()
    assert [o["status"] for o in p.predict_batch([noisy_fundus(4)])] == ["ungradable"]
    assert seen == []  # nothing gradable: the model is not called at all


def test_gate_off_runs_the_model_on_everything(tiny_model_dir):
    from src.inference import Predictor

    out = Predictor.load(tiny_model_dir, device="cpu", quality_gate=False).predict(Image.new("RGB", (64, 64)))
    assert out["status"] == "graded" and out["quality"] is None and out["probabilities"]


# ---------- API -------------------------------------------------------------------------------
@pytest.fixture
def api_client(tiny_model_dir, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("MODEL_DIR", str(tiny_model_dir))
    from api import main

    with TestClient(main.app) as c:
        yield c, main


def test_health_and_predict_upload(api_client):
    c, _ = api_client
    h = c.get("/health").json()
    assert h["status"] == "ok" and h["labels"]["2"] == "Moderate NPDR"
    r = c.post("/predict", files={"file": ("eye.jpg", jpeg_bytes(fundus_like()), "image/jpeg")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["filename"] == "eye.jpg" and "disclaimer" in body
    assert body["pred_grade"] in range(5) and body["grade_description"]


def test_predict_upload_of_a_black_frame_is_ungradable(api_client):
    c, _ = api_client
    r = c.post("/predict", files={"file": ("black.jpg", jpeg_bytes(Image.new("RGB", (400, 300))), "image/jpeg")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "ungradable" and body["pred_grade"] is None and body["probabilities"] is None
    assert body["grade_description"] is None and body["quality"]["tier"] == "unusable"


def test_predict_rejects_non_images(api_client):
    c, _ = api_client
    r = c.post("/predict", files={"file": ("x.txt", b"not an image", "text/plain")})
    assert r.status_code == 415


def test_api_key_is_enforced_when_set(api_client, monkeypatch):
    c, _ = api_client
    monkeypatch.setenv("API_KEY", "s3cret")
    files = {"file": ("eye.jpg", jpeg_bytes(fundus_like()), "image/jpeg")}
    assert c.post("/predict", files=files).status_code == 401
    assert c.post("/predict", files=files, headers={"X-API-Key": "s3cret"}).status_code == 200


def test_cors_allows_localhost_and_blocks_others(api_client):
    c, _ = api_client
    pre = {"Access-Control-Request-Method": "POST"}
    ok = c.options("/predict", headers={"Origin": "http://localhost:5173", **pre})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    for origin in ("https://evil.example.com", "https://dr-review.lovable.app"):
        bad = c.options("/predict", headers={"Origin": origin, **pre})
        assert "access-control-allow-origin" not in bad.headers
