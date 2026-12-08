"""The service as it is started in deployment: a real uvicorn process, checked by
scripts/smoke_test.py (the same script CI runs against the Docker image and gcp_deploy.sh runs
against Cloud Run). Tiny random-weights model, SQLite, the committed web/ build."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("uvicorn")
pytest.importorskip("sqlalchemy")
from tests.test_serving import fundus_like, tiny_model_dir  # noqa: F401 - pytest fixture

REPO = Path(__file__).resolve().parents[1]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_api(tmp_path: Path, model_dir: Path, **env) -> tuple[subprocess.Popen, str]:
    port = free_port()
    full_env = {
        **os.environ,
        "MODEL_DIR": str(model_dir),
        "DATABASE_URL": f"sqlite:///{tmp_path / 'smoke.db'}",
        "IMAGE_DIR": str(tmp_path / "images"),
        "WEB_DIR": str(REPO / "web"),
        "PYTHONPATH": str(REPO),
        **env,
    }
    for k in [k for k, v in full_env.items() if v is None]:
        del full_env[k]
    log = (tmp_path / f"uvicorn-{port}.log").open("w")  # a file, so a full pipe never blocks the server
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=REPO, env=full_env, stdout=log, stderr=subprocess.STDOUT, text=True,
    )
    proc.log_path = Path(log.name)
    return proc, f"http://127.0.0.1:{port}"


@pytest.fixture
def running_api(tmp_path, tiny_model_dir):  # noqa: F811
    proc, url = start_api(tmp_path, tiny_model_dir, SECRET_KEY="s" * 64, REQUIRE_SECRET_KEY="1",
                          ALLOW_SIGNUP="0", K_SERVICE=None)
    yield url
    proc.terminate()
    proc.wait(timeout=20)
    print(proc.log_path.read_text()[-3000:])  # shown by pytest only when a test failed


@pytest.mark.skipif(not (REPO / "web/_shell.html").exists(), reason="web/ is not built")
def test_smoke_script_passes_against_the_running_service(running_api, tmp_path, capsys):
    from scripts.smoke_test import main

    photo = tmp_path / "eye.jpg"
    fundus_like(3).save(photo)
    assert main([running_api, "--wait", "60", "--signup", "closed", "--image", str(photo)]) == 0
    out = capsys.readouterr().out
    assert "All checks passed" in out and "FAIL" not in out


def test_smoke_script_reports_failures(running_api, capsys):
    from scripts.smoke_test import main

    # sign-up is closed and Google is not configured: both expectations must fail
    assert main([running_api, "--wait", "60", "--signup", "open", "--expect-google", "--no-ui"]) == 1
    out = capsys.readouterr().out
    assert "[FAIL] sign-up is open" in out and "[FAIL] Google sign-in is configured" in out


def test_service_refuses_to_start_without_secret_key(tmp_path, tiny_model_dir):  # noqa: F811
    proc, _ = start_api(tmp_path, tiny_model_dir, REQUIRE_SECRET_KEY="1", SECRET_KEY=None)
    try:
        proc.wait(timeout=120)
    except subprocess.TimeoutExpired:
        proc.kill()
        pytest.fail("the API kept running without SECRET_KEY")
    assert proc.returncode != 0
    assert "SECRET_KEY must be set" in proc.log_path.read_text()
