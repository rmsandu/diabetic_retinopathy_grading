"""Workbench data API: auth, blinding, audit history, admin-only routes, images, scoring, import.

Runs on SQLite with a tiny random-weights model. The same tests can run against PostgreSQL by
setting TEST_DATABASE_URL (e.g. postgresql+psycopg://dr:dr@localhost:5432/dr_test).
"""

from __future__ import annotations

import os

import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("jwt")
from tests.test_serving import (
    fundus_like,
    jpeg_bytes,
    make_fake_idrid,
    tiny_model_dir,  # noqa: F401 - pytest fixture
    write_fake_metadata,
)


@pytest.fixture
def env(tmp_path, tiny_model_dir, monkeypatch):  # noqa: F811
    from fastapi.testclient import TestClient

    url = os.environ.get("TEST_DATABASE_URL") or f"sqlite:///{tmp_path / 'wb.db'}"
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("IMAGE_DIR", str(tmp_path / "images"))
    monkeypatch.setenv("MODEL_DIR", str(tiny_model_dir))
    monkeypatch.setenv("ALLOW_SIGNUP", "1")
    monkeypatch.setenv("SECRET_KEY", "test-secret-" + "x" * 32)
    from api import db as dbmod
    from api.main import app

    if url.startswith("postgresql"):
        eng = dbmod.init_engine(url)
        dbmod.Base.metadata.drop_all(eng)
    with TestClient(app) as client:
        yield client, tmp_path


def signup(client, email, password="correct-horse"):
    r = client.post("/auth/register", json={"email": email, "password": password})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}, r.json()["user"]


def seed_cases(client, admin_h, n=3):
    files = [("files", (f"IDRiD_00{i}.jpg", jpeg_bytes(fundus_like(i)), "image/jpeg")) for i in range(n)]
    r = client.post("/admin/images", headers=admin_h, files=files, data={"split": "test"})
    assert r.status_code == 200 and r.json()["saved"] == n, r.text


GRADE = {"doctorId": "D-7", "clinicianName": "Dr A", "grade": 2, "lesions": ["Haemorrhages"],
         "imageQuality": "good", "referable": True, "comment": "first look"}


def test_first_signup_is_admin_then_clinicians(env):
    c, _ = env
    _, admin = signup(c, "admin@example.org")
    _, doc = signup(c, "doc@example.org")
    assert admin["role"] == "admin" and doc["role"] == "clinician"
    assert c.post("/auth/register", json={"email": "doc@example.org", "password": "xxxxxxxx"}).status_code == 409


def test_login_and_wrong_password(env, monkeypatch):
    c, _ = env
    signup(c, "a@example.org")
    assert c.post("/auth/login", json={"email": "a@example.org", "password": "correct-horse"}).status_code == 200
    assert c.post("/auth/login", json={"email": "a@example.org", "password": "wrong-pass"}).status_code == 401
    assert c.get("/workbench").status_code == 401
    assert c.get("/workbench", headers={"Authorization": "Bearer garbage"}).status_code == 401
    monkeypatch.setenv("ALLOW_SIGNUP", "0")
    assert c.post("/auth/register", json={"email": "b@example.org", "password": "xxxxxxxx"}).status_code == 403


def test_blinding_history_and_admin_rules(env):
    c, _ = env
    admin_h, _ = signup(c, "admin@example.org")
    doc_h, _ = signup(c, "doc@example.org")
    seed_cases(c, admin_h)

    # clinicians cannot use admin routes
    assert c.post("/admin/score", headers=doc_h, json={"batchSize": 5}).status_code == 403
    assert c.get("/ground-truth", headers=doc_h).status_code == 403

    r = c.post("/admin/score", headers=admin_h, json={"batchSize": 2})
    assert r.json() == {"scored": 2, "remaining": 1, "failed": []}
    assert c.post("/admin/score", headers=admin_h, json={"batchSize": 5}).json()["remaining"] == 0

    wb = c.get("/workbench", headers=doc_h).json()
    assert len(wb["cases"]) == 3 and wb["isAdmin"] is False
    assert wb["aiScores"] == {}  # blinded: no own grade yet
    assert len(c.get("/workbench", headers=admin_h).json()["aiScores"]) == 3

    assert c.put("/grades/IDRiD_001", headers=doc_h, json=GRADE).status_code == 200
    assert c.put("/grades/IDRiD_001", headers=doc_h,
                 json=GRADE | {"grade": 3, "comment": "changed my mind"}).status_code == 200
    wb = c.get("/workbench", headers=doc_h).json()
    assert set(wb["aiScores"]) == {"IDRiD_001"}  # revealed only for the graded image
    g = wb["grades"]["IDRiD_001"]
    assert g["grade"] == 3 and [m["grade"] for m in g["modifications"]] == [2, 3]
    s = wb["aiScores"]["IDRiD_001"]
    assert 0 <= s["grade"] <= 4 and s["modelVersion"] and abs(sum(s["probabilities"].values()) - 1) < 1e-6

    # the admin does not see the clinician's grades as their own
    assert c.get("/workbench", headers=admin_h).json()["grades"] == {}
    assert c.put("/grades/NOPE", headers=doc_h, json=GRADE).status_code == 404

    r = c.put("/ground-truth", headers=admin_h,
              json=[{"imageId": "IDRiD_001", "drGrade": 2, "dmeRisk": 1}, {"imageId": "X", "drGrade": 0}])
    assert r.json() == {"saved": 1, "skipped": 1}
    assert c.get("/ground-truth", headers=admin_h).json()[0]["drGrade"] == 2


def test_ungradable_grade_is_stored_without_grade(env):
    c, _ = env
    admin_h, _ = signup(c, "admin@example.org")
    seed_cases(c, admin_h, n=1)
    c.put("/grades/IDRiD_000", headers=admin_h, json=GRADE | {"imageQuality": "ungradable"})
    g = c.get("/workbench", headers=admin_h).json()["grades"]["IDRiD_000"]
    assert g["imageQuality"] == "ungradable" and g["referable"] is False


def test_signed_image_urls(env):
    c, _ = env
    admin_h, _ = signup(c, "admin@example.org")
    seed_cases(c, admin_h, n=1)
    url = c.get("/workbench", headers=admin_h).json()["cases"][0]["imageUrl"]
    path = url.split("://", 1)[1].split("/", 1)[1]
    r = c.get("/" + path)
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert c.get("/" + path.replace("sig=", "sig=0")).status_code == 403
    assert c.get("/images/IDRiD_000?exp=1&sig=abc").status_code == 403


def test_upload_rejects_non_images(env):
    c, _ = env
    admin_h, _ = signup(c, "admin@example.org")
    r = c.post("/admin/images", headers=admin_h,
               files=[("files", ("x.jpg", b"not an image", "image/jpeg")), ("files", ("y.txt", b"t", "text/plain"))])
    assert r.json() == {"saved": 0, "failed": ["x.jpg", "y.txt"]}


def test_predict_accepts_bearer_api_key_and_returns_grade_alias(env, monkeypatch):
    c, _ = env
    monkeypatch.setenv("API_KEY", "k3y")
    files = {"file": ("e.jpg", jpeg_bytes(fundus_like()), "image/jpeg")}
    assert c.post("/predict", files=files).status_code == 401
    r = c.post("/predict", files=files, headers={"Authorization": "Bearer k3y"})
    assert r.status_code == 200 and r.json()["grade"] == r.json()["pred_grade"]


def test_import_script_loads_cases_truth_and_scores(env, tiny_model_dir, capsys):  # noqa: F811
    c, tmp = env
    import scripts.import_idrid_to_db as imp

    make_fake_idrid(tmp / "idrid")
    write_fake_metadata(tmp / "meta.csv")
    rc = imp.main(["--idrid-dir", str(tmp / "idrid"), "--metadata-csv", str(tmp / "meta.csv"),
                   "--max-side", "256", "--score", "--model-dir", str(tiny_model_dir), "--device", "cpu"])
    assert rc == 0
    assert "QWK" in capsys.readouterr().out
    admin_h, _ = signup(c, "admin@example.org")
    wb = c.get("/workbench", headers=admin_h).json()
    ids = {x["imageId"] for x in wb["cases"]}
    assert len(ids) == 5 and set(wb["aiScores"]) == ids
    case = next(x for x in wb["cases"] if x["imageId"] == "IDRID-I-0005")
    assert case["patientIdSynthetic"] is True and case["eye"] in ("left", "right")
    assert len(c.get("/ground-truth", headers=admin_h).json()) == 5
    assert (tmp / "images/idrid/IDRID-I-0005.jpg").exists()
    # re-running is an upsert, not a duplicate
    assert imp.main(["--idrid-dir", str(tmp / "idrid"), "--metadata-csv", str(tmp / "meta.csv"),
                     "--max-side", "256"]) == 0
    assert len(c.get("/workbench", headers=admin_h).json()["cases"]) == 5
