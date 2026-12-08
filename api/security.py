"""Passwords, session tokens and signed image URLs (standard library + PyJWT).

SECRET_KEY (env) signs tokens and image URLs. Set a long random value outside development:
    python -c "import secrets; print(secrets.token_hex(32))"
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import time

import jwt

TOKEN_HOURS = 12
IMAGE_URL_SECONDS = 3600
_DEV_SECRET = "dev-only-insecure-secret-change-me-0000000000"  # >= 32 bytes for HS256


MIN_SECRET_LENGTH = 32


def secret_key() -> str:
    return os.environ.get("SECRET_KEY", _DEV_SECRET)


def secret_key_required() -> bool:
    """On Cloud Run (K_SERVICE is set) or with REQUIRE_SECRET_KEY=1 (set in the Docker image),
    the built-in development key must never be used: it is in the source code, so anyone could
    sign an admin token with it."""
    return bool(os.environ.get("K_SERVICE")) or os.environ.get("REQUIRE_SECRET_KEY") == "1"


def check_secret_key() -> None:
    """Called at startup: refuse to run with a missing, short or development SECRET_KEY."""
    if not secret_key_required():
        return
    key = os.environ.get("SECRET_KEY", "")
    if len(key) < MIN_SECRET_LENGTH or key == _DEV_SECRET:
        raise RuntimeError(
            f"SECRET_KEY must be set to a random value of at least {MIN_SECRET_LENGTH} characters "
            "(python -c \"import secrets; print(secrets.token_hex(32))\"). Refusing to start."
        )


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
    return f"scrypt${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, salt_hex, digest_hex = stored.split("$")
    except ValueError:
        return False
    digest = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt_hex), n=2**14, r=8, p=1)
    return hmac.compare_digest(digest.hex(), digest_hex)


def make_token(user_id: str, role: str) -> str:
    now = int(time.time())
    payload = {"sub": user_id, "role": role, "iat": now, "exp": now + TOKEN_HOURS * 3600}
    return jwt.encode(payload, secret_key(), algorithm="HS256")


def read_token(token: str) -> dict | None:
    try:
        return jwt.decode(token, secret_key(), algorithms=["HS256"])
    except jwt.PyJWTError:
        return None


def _image_sig(image_id: str, exp: int) -> str:
    msg = f"{image_id}:{exp}".encode()
    return hmac.new(secret_key().encode(), msg, hashlib.sha256).hexdigest()[:32]


def signed_image_path(image_id: str, seconds: int = IMAGE_URL_SECONDS) -> str:
    """Relative URL an <img> tag can load without an auth header (like Supabase signed URLs)."""
    exp = int(time.time()) + seconds
    return f"/api/images/{image_id}?exp={exp}&sig={_image_sig(image_id, exp)}"


def check_image_sig(image_id: str, exp: int, sig: str) -> bool:
    return exp >= time.time() and hmac.compare_digest(_image_sig(image_id, exp), sig)
