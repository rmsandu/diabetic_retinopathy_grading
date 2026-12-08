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
    make_fake_eam_black,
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
    r = client.post("/api/auth/register", json={"email": email, "password": password})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}, r.json()["user"]


def seed_cases(client, admin_h, n=3):
    files = [("files", (f"IDRiD_00{i}.jpg", jpeg_bytes(fundus_like(i)), "image/jpeg")) for i in range(n)]
    r = client.post("/api/admin/images", headers=admin_h, files=files, data={"split": "test"})
    assert r.status_code == 200 and r.json()["saved"] == n, r.text


GRADE = {"doctorId": "D-7", "clinicianName": "Dr A", "grade": 2, "lesions": ["Haemorrhages"],
         "imageQuality": "good", "referable": True, "comment": "first look"}


def test_first_signup_is_admin_then_clinicians(env):
    c, _ = env
    _, admin = signup(c, "admin@example.org")
    _, doc = signup(c, "doc@example.org")
    assert admin["role"] == "admin" and doc["role"] == "clinician"
    assert c.post("/api/auth/register", json={"email": "doc@example.org", "password": "xxxxxxxx"}).status_code == 409


def test_login_and_wrong_password(env, monkeypatch):
    c, _ = env
    signup(c, "a@example.org")
    assert c.post("/api/auth/login", json={"email": "a@example.org", "password": "correct-horse"}).status_code == 200
    assert c.post("/api/auth/login", json={"email": "a@example.org", "password": "wrong-pass"}).status_code == 401
    assert c.get("/api/workbench").status_code == 401
    assert c.get("/api/workbench", headers={"Authorization": "Bearer garbage"}).status_code == 401
    monkeypatch.setenv("ALLOW_SIGNUP", "0")
    assert c.post("/api/auth/register", json={"email": "b@example.org", "password": "xxxxxxxx"}).status_code == 403


def test_blinding_history_and_admin_rules(env):
    c, _ = env
    admin_h, _ = signup(c, "admin@example.org")
    doc_h, _ = signup(c, "doc@example.org")
    seed_cases(c, admin_h)

    # clinicians cannot use admin routes
    assert c.post("/api/admin/score", headers=doc_h, json={"batchSize": 5}).status_code == 403
    assert c.get("/api/ground-truth", headers=doc_h).status_code == 403

    r = c.post("/api/admin/score", headers=admin_h, json={"batchSize": 2})
    assert r.json() == {"scored": 2, "remaining": 1, "failed": []}
    assert c.post("/api/admin/score", headers=admin_h, json={"batchSize": 5}).json()["remaining"] == 0

    wb = c.get("/api/workbench", headers=doc_h).json()
    assert len(wb["cases"]) == 3 and wb["isAdmin"] is False
    assert wb["aiScores"] == {}  # blinded: no own grade yet
    assert len(c.get("/api/workbench", headers=admin_h).json()["aiScores"]) == 3

    assert c.put("/api/grades/IDRiD_001", headers=doc_h, json=GRADE).status_code == 200
    assert c.put("/api/grades/IDRiD_001", headers=doc_h,
                 json=GRADE | {"grade": 3, "comment": "changed my mind"}).status_code == 200
    wb = c.get("/api/workbench", headers=doc_h).json()
    assert set(wb["aiScores"]) == {"IDRiD_001"}  # revealed only for the graded image
    g = wb["grades"]["IDRiD_001"]
    assert g["grade"] == 3 and [m["grade"] for m in g["modifications"]] == [2, 3]
    s = wb["aiScores"]["IDRiD_001"]
    assert 0 <= s["grade"] <= 4 and s["modelVersion"] and abs(sum(s["probabilities"].values()) - 1) < 1e-6

    # the admin does not see the clinician's grades as their own
    assert c.get("/api/workbench", headers=admin_h).json()["grades"] == {}
    assert c.put("/api/grades/NOPE", headers=doc_h, json=GRADE).status_code == 404

    r = c.put("/api/ground-truth", headers=admin_h,
              json=[{"imageId": "IDRiD_001", "drGrade": 2, "dmeRisk": 1}, {"imageId": "X", "drGrade": 0}])
    assert r.json() == {"saved": 1, "skipped": 1}
    assert c.get("/api/ground-truth", headers=admin_h).json()[0]["drGrade"] == 2


def test_ungradable_grade_is_stored_without_grade(env):
    c, _ = env
    admin_h, _ = signup(c, "admin@example.org")
    seed_cases(c, admin_h, n=1)
    c.put("/api/grades/IDRiD_000", headers=admin_h, json=GRADE | {"imageQuality": "ungradable"})
    g = c.get("/api/workbench", headers=admin_h).json()["grades"]["IDRiD_000"]
    assert g["imageQuality"] == "ungradable" and g["referable"] is False


def test_signed_image_urls(env):
    c, _ = env
    admin_h, _ = signup(c, "admin@example.org")
    seed_cases(c, admin_h, n=1)
    url = c.get("/api/workbench", headers=admin_h).json()["cases"][0]["imageUrl"]
    path = url.split("://", 1)[1].split("/", 1)[1]
    r = c.get("/" + path)
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert c.get("/" + path.replace("sig=", "sig=0")).status_code == 403
    assert c.get("/api/images/IDRiD_000?exp=1&sig=abc").status_code == 403


def test_upload_rejects_non_images(env):
    c, _ = env
    admin_h, _ = signup(c, "admin@example.org")
    r = c.post("/api/admin/images", headers=admin_h,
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
                   "--max-side", "256", "--score", "--model-dir", str(tiny_model_dir), "--device", "cpu",
                   "--no-examples"])
    assert rc == 0
    assert "QWK" in capsys.readouterr().out
    admin_h, _ = signup(c, "admin@example.org")
    wb = c.get("/api/workbench", headers=admin_h).json()
    ids = {x["imageId"] for x in wb["cases"]}
    assert len(ids) == 5 and set(wb["aiScores"]) == ids
    case = next(x for x in wb["cases"] if x["imageId"] == "IDRID-I-0005")
    assert case["patientIdSynthetic"] is True and case["eye"] in ("left", "right")
    assert len(c.get("/api/ground-truth", headers=admin_h).json()) == 5
    assert (tmp / "images/idrid/IDRID-I-0005.jpg").exists()
    # re-running is an upsert, not a duplicate
    assert imp.main(["--idrid-dir", str(tmp / "idrid"), "--metadata-csv", str(tmp / "meta.csv"),
                     "--max-side", "256", "--no-examples"]) == 0
    assert len(c.get("/api/workbench", headers=admin_h).json()["cases"]) == 5


def test_import_adds_quality_examples_stored_as_ungradable(env, tiny_model_dir, capsys):  # noqa: F811
    """The 4 demo examples become cases; the gate refuses them, so their AI score has no grade."""
    c, tmp = env
    import scripts.import_idrid_to_db as imp

    make_fake_idrid(tmp / "idrid")
    write_fake_metadata(tmp / "meta.csv")
    make_fake_eam_black(tmp / "eam")
    args = ["--idrid-dir", str(tmp / "idrid"), "--metadata-csv", str(tmp / "meta.csv"), "--max-side", "256",
            "--eam-dir", str(tmp / "eam")]
    assert imp.main([*args, "--score", "--model-dir", str(tiny_model_dir), "--device", "cpu"]) == 0
    assert "Quality-gate examples added: 4 of 4" in capsys.readouterr().out
    admin_h, _ = signup(c, "admin@example.org")
    wb = c.get("/api/workbench", headers=admin_h).json()
    qc = {x["imageId"] for x in wb["cases"] if x["imageId"].startswith("QC-")}
    assert qc == {"QC-BLACK-01", "QC-BLACK-02", "QC-NOISE-01", "QC-NOISE-02"}
    assert not qc & set(wb["aiScores"])  # the current UI expects a grade in every aiScores entry
    ung = wb["aiUngradable"]
    assert set(ung) == qc and all(s["grade"] is None and s["confidence"] is None for s in ung.values())
    assert ung["QC-NOISE-01"]["status"] == "ungradable" and "noise" in ung["QC-NOISE-01"]["qualityReason"]
    assert len(set(wb["aiScores"])) == 5
    assert len(c.get("/api/ground-truth", headers=admin_h).json()) == 5  # no reference grade for examples
    assert (tmp / "images/examples/QC-BLACK-01.jpg").exists()
    # re-run is an upsert; without the EAM folder only the 2 noisy examples are refreshed
    assert imp.main([*args[:-2], "--eam-dir", str(tmp / "missing")]) == 0
    assert "Quality-gate examples added: 2 of 4" in capsys.readouterr().out
    assert len(c.get("/api/workbench", headers=admin_h).json()["cases"]) == 9


def test_old_ai_scores_table_is_upgraded(tmp_path):
    """A table created before the quality gate (grade NOT NULL) accepts ungradable scores after init."""
    from sqlalchemy import create_engine, inspect, text

    from api import db as dbmod

    url = f"sqlite:///{tmp_path / 'old.db'}"
    eng = create_engine(url)
    with eng.begin() as conn:
        conn.execute(text("create table ai_scores (image_id varchar(64) primary key, status varchar(16) not null, "
                          "grade smallint not null, confidence float not null, probabilities json, "
                          "p_referable float, uncertain boolean, quality_tier varchar(16), "
                          "model_version text not null, scored_at timestamp)"))
    eng.dispose()
    engine = dbmod.init_engine(url)
    cols = {x["name"]: x for x in inspect(engine).get_columns("ai_scores")}
    assert cols["grade"]["nullable"] and "quality_reason" in cols
    dbmod.init_engine(url)  # idempotent


def test_google_login_creates_users_with_roles(env, monkeypatch):
    c, _ = env
    import api.data as data

    assert c.post("/api/auth/google", json={"credential": "x" * 20}).status_code == 503
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "cid.apps.googleusercontent.com")
    monkeypatch.setenv("ADMIN_EMAILS", "boss@example.org")
    assert c.get("/api/config").json()["googleClientId"] == "cid.apps.googleusercontent.com"

    claims = {"doc@example.org": {"email": "doc@example.org", "email_verified": True, "name": "Dr Doc"},
              "boss@example.org": {"email": "boss@example.org", "email_verified": True, "name": "Boss"},
              "unverified@example.org": {"email": "unverified@example.org", "email_verified": False}}

    def fake_verify(cred):
        if cred not in claims:
            raise ValueError("bad token")
        return claims[cred]

    monkeypatch.setattr(data, "verify_google_credential", fake_verify)
    # With ADMIN_EMAILS set, the first account is NOT admin (a stranger could sign in first).
    first = c.post("/api/auth/register", json={"email": "first@example.org", "password": "long-password-1"})
    assert first.json()["user"]["role"] == "clinician"
    r = c.post("/api/auth/google", json={"credential": "doc@example.org"})
    assert r.status_code == 200 and r.json()["user"]["role"] == "clinician"
    assert r.json()["user"]["fullName"] == "Dr Doc"
    assert c.post("/api/auth/google", json={"credential": "boss@example.org"}).json()["user"]["role"] == "admin"
    # same Google account again -> same user, no duplicate
    again = c.post("/api/auth/google", json={"credential": "doc@example.org"}).json()["user"]
    assert again["id"] == r.json()["user"]["id"]
    assert c.post("/api/auth/google", json={"credential": "unverified@example.org"}).status_code == 401
    assert c.post("/api/auth/google", json={"credential": "forged-token-xx"}).status_code == 401
    monkeypatch.setenv("ALLOWED_DOMAINS", "hospital.ch")
    assert c.post("/api/auth/google", json={"credential": "doc@example.org"}).status_code == 403
    assert c.post("/api/auth/google", json={"credential": "boss@example.org"}).status_code == 200  # admins always


def test_web_ui_is_served_with_spa_fallback(tmp_path, tiny_model_dir, monkeypatch):  # noqa: F811
    import importlib

    from fastapi.testclient import TestClient

    web = tmp_path / "web"
    (web / "assets").mkdir(parents=True)
    (web / "_shell.html").write_text("<html>shell</html>")
    (web / "assets" / "app.js").write_text("console.log(1)")
    monkeypatch.setenv("WEB_DIR", str(web))
    monkeypatch.setenv("MODEL_DIR", str(tiny_model_dir))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'w.db'}")
    import api.main as main

    main = importlib.reload(main)
    try:
        with TestClient(main.app) as c:
            assert c.get("/workbench").text == "<html>shell</html>"  # frontend route
            assert c.get("/assets/app.js").text == "console.log(1)"
            assert c.get("/../etc/passwd").text == "<html>shell</html>"
            assert c.get("/api/workbench").status_code == 401  # API still wins
            assert c.get("/health").json()["status"] == "ok"
    finally:
        monkeypatch.delenv("WEB_DIR")
        importlib.reload(main)
