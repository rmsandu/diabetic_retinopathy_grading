"""Smoke test for a running DR workbench service (local container or Cloud Run). Standard library only.

    python scripts/smoke_test.py http://localhost:8080
    python scripts/smoke_test.py https://dr-workbench-xyz.a.run.app --signup closed --expect-google \
        --image "data/idrid/B. Disease Grading/1. Original Images/b. Testing Set/IDRiD_001.jpg"

Checks: /health answers with a model version, / serves the web UI and its assets, /api/config
answers, the workbench refuses a request without sign-in, sign-up is open/closed as expected, and
(with --image) /predict grades a photo. The first request waits up to --wait seconds, because a
Cloud Run instance scaled to zero loads the model before it answers. Exit code 1 if any check fails.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path


class Response:
    def __init__(self, status: int, body: bytes, headers: dict[str, str]):
        self.status, self.body, self.headers = status, body, headers

    def json(self):
        return json.loads(self.body)

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", "replace")


def request(url: str, data: bytes | None = None, headers: dict | None = None,
            method: str | None = None, timeout: float = 120) -> Response:
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return Response(r.status, r.read(), dict(r.headers))
    except urllib.error.HTTPError as e:
        return Response(e.code, e.read(), dict(e.headers))


def wait_for_health(base: str, wait: float) -> Response:
    deadline = time.monotonic() + wait
    while True:
        try:
            r = request(base + "/health")
            if r.status == 200 or time.monotonic() > deadline:
                return r
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            if time.monotonic() > deadline:
                raise
        time.sleep(2)


def multipart(field: str, filename: str, content: bytes, content_type: str) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"; filename=\"{filename}\"\r\n"
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode() + content + f"\r\n--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("base_url")
    ap.add_argument("--wait", type=float, default=180, help="seconds to wait for the first /health")
    ap.add_argument("--signup", choices=["open", "closed", "any"], default="any",
                    help="expected state of email sign-up (Cloud Run: closed)")
    ap.add_argument("--expect-google", action="store_true", help="Google sign-in must be configured")
    ap.add_argument("--no-ui", action="store_true", help="the service has no web/ build")
    ap.add_argument("--image", type=Path, help="a fundus photo to send to /predict")
    ap.add_argument("--api-key", default="", help="API_KEY of the service, if it has one")
    ap.add_argument("--expect-grade", type=int, help="grade /predict must return for --image")
    args = ap.parse_args(argv)
    base = args.base_url.rstrip("/")
    failures: list[str] = []

    def check(ok: bool, what: str, detail: str = "") -> bool:
        print(f"[{'ok' if ok else 'FAIL'}] {what}" + (f": {detail}" if detail and not ok else ""))
        if not ok:
            failures.append(what)
        return ok

    try:
        r = wait_for_health(base, args.wait)
    except Exception as exc:  # noqa: BLE001 - report any connection problem as one failure
        check(False, f"service reachable at {base}", repr(exc))
        return 1
    if check(r.status == 200, "/health answers 200", f"{r.status} {r.text[:200]}"):
        h = r.json()
        check(h.get("status") == "ok" and bool(h.get("model_version")), "/health reports a model version",
              str(h))
        print(f"       model {h.get('model_version')} on {h.get('device')}")

    if not args.no_ui:
        r = request(base + "/")
        if check(r.status == 200 and "<html" in r.text.lower(), "/ serves the web UI", f"{r.status}"):
            assets = re.findall(r'/assets/[\w.-]+\.(?:js|css)', r.text)
            check(bool(assets), "UI page references its assets")
            for a in sorted(set(assets)):
                check(request(base + a).status == 200, f"asset {a} loads")
        r = request(base + "/workbench")
        check(r.status == 200 and "<html" in r.text.lower(), "UI routes fall back to the app shell",
              f"{r.status}")

    cfg: dict = {}
    r = request(base + "/api/config")
    if check(r.status == 200, "/api/config answers 200", f"{r.status} {r.text[:200]}"):
        cfg = r.json()
        if args.expect_google:
            check(bool(cfg.get("googleClientId")), "Google sign-in is configured", str(cfg))
        if args.signup != "any":
            check(cfg.get("passwordSignup") == (args.signup == "open"), f"sign-up is {args.signup}", str(cfg))

    r = request(base + "/api/workbench")
    check(r.status == 401, "workbench refuses a request without sign-in", f"{r.status}")
    r = request(base + "/api/workbench", headers={"Authorization": "Bearer not-a-token"})
    check(r.status == 401, "workbench refuses a forged token", f"{r.status}")
    r = request(base + "/api/ground-truth")
    check(r.status == 401, "ground truth refuses a request without sign-in", f"{r.status}")
    if args.signup == "closed" and cfg.get("passwordSignup") is False:
        # only when the service says sign-up is closed: an open one would really create the account
        body = json.dumps({"email": f"smoke-{uuid.uuid4().hex[:8]}@example.org", "password": "x" * 12}).encode()
        r = request(base + "/api/auth/register", data=body, headers={"Content-Type": "application/json"})
        check(r.status == 403, "email sign-up is refused", f"{r.status}")

    if args.image:
        body, ctype = multipart("file", args.image.name, args.image.read_bytes(), "image/jpeg")
        headers = {"Content-Type": ctype}
        if args.api_key:
            headers["X-API-Key"] = args.api_key
        r = request(base + "/predict", data=body, headers=headers)
        if check(r.status == 200, "/predict grades the photo", f"{r.status} {r.text[:200]}"):
            p = r.json()
            print(f"       {args.image.name}: status={p.get('status')} grade={p.get('pred_grade')} "
                  f"confidence={p.get('confidence')}")
            check(p.get("status") in ("graded", "ungradable"), "/predict returns a status", str(p)[:200])
            if args.expect_grade is not None:
                check(p.get("pred_grade") == args.expect_grade, f"/predict grade is {args.expect_grade}",
                      f"got {p.get('pred_grade')}")

    print(f"\n{'All checks passed' if not failures else f'{len(failures)} check(s) failed'} for {base}.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
