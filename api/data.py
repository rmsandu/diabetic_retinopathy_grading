"""Workbench data API: login, cases, clinician grades + history, AI scores, ground truth, images.

Replaces the Lovable/Supabase backend. The access rules that Supabase enforced with row-level
security are enforced here, server-side, and covered by tests/test_data_api.py:
  * a clinician sees an AI score only after saving their own grade for that image (blinding);
  * ground truth is admin-only; clinicians read and write only their own grades and history;
  * images are served through short-lived signed URLs (like Supabase signed URLs).
"""

from __future__ import annotations

import io
import os
import re
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from api.db import AiScore, Case, Grade, GradeModification, GroundTruth, User, get_session
from api.security import (
    check_image_sig,
    hash_password,
    make_token,
    read_token,
    signed_image_path,
    verify_password,
)

router = APIRouter()
DB = Annotated[Session, Depends(get_session)]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
SPLIT_NAME = re.compile(r"[A-Za-z0-9_-]{1,32}")  # a folder name, never a path


def image_dir() -> Path:
    return Path(os.environ.get("IMAGE_DIR", "data/images"))


# ---------- auth -----------------------------------------------------------------------------
def current_user(db: DB, authorization: str | None = Header(default=None)) -> User:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Sign in first.")
    claims = read_token(authorization.split(" ", 1)[1])
    user = db.get(User, claims["sub"]) if claims else None
    if user is None:
        raise HTTPException(status_code=401, detail="Session expired. Sign in again.")
    return user


CurrentUser = Annotated[User, Depends(current_user)]


def admin_user(user: CurrentUser) -> User:
    if user.role != "admin":
        raise HTTPException(status_code=403, detail="Admins only.")
    return user


AdminUser = Annotated[User, Depends(admin_user)]


def user_json(u: User) -> dict:
    return {"id": u.id, "email": u.email, "role": u.role, "fullName": u.full_name, "doctorId": u.doctor_id}


class Credentials(BaseModel):
    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=8, max_length=200)
    full_name: str = ""


def create_user(db: Session, email: str, password: str, role: str = "clinician", full_name: str = "") -> User:
    user = User(email=email.strip().lower(), password_hash=hash_password(password), role=role,
                full_name=full_name)
    db.add(user)
    db.commit()
    return user


@router.post("/auth/register")
def register(body: Credentials, db: DB) -> dict:
    """Open sign-up, only if ALLOW_SIGNUP=1. Like the Lovable app, the first account becomes admin."""
    if os.environ.get("ALLOW_SIGNUP", "0") != "1":
        raise HTTPException(status_code=403, detail="Sign-up is closed. Ask an admin for an account.")
    email = body.email.strip().lower()
    if db.scalar(select(User).where(User.email == email)):
        raise HTTPException(status_code=409, detail="An account with this email exists.")
    user = create_user(db, email, body.password, role_for_new_user(db, email), body.full_name)
    return {"token": make_token(user.id, user.role), "user": user_json(user)}


def admin_emails() -> set[str]:
    return {e.strip().lower() for e in os.environ.get("ADMIN_EMAILS", "").split(",") if e.strip()}


def role_for_new_user(db: Session, email: str) -> str:
    """ADMIN_EMAILS (comma-separated) are admins. Only when ADMIN_EMAILS is empty does the very
    first account become admin (otherwise a stranger signing in first would get admin)."""
    admins = admin_emails()
    if email in admins:
        return "admin"
    if not admins and db.scalar(select(func.count()).select_from(User)) == 0:
        return "admin"
    return "clinician"


def google_client_id() -> str:
    return os.environ.get("GOOGLE_CLIENT_ID", "")


def email_allowed(email: str) -> bool:
    """Optional allow-list: ALLOWED_EMAILS and/or ALLOWED_DOMAINS (comma-separated). Empty = anyone."""
    emails = {e.strip().lower() for e in os.environ.get("ALLOWED_EMAILS", "").split(",") if e.strip()}
    domains = {d.strip().lower() for d in os.environ.get("ALLOWED_DOMAINS", "").split(",") if d.strip()}
    if not emails and not domains:
        return True
    return email in admin_emails() or email in emails or email.rsplit("@", 1)[-1] in domains


def verify_google_credential(credential: str) -> dict:
    """Verify a Google Identity Services ID token (signature, expiry, audience = our client ID)."""
    from google.auth.transport import requests as google_requests
    from google.oauth2 import id_token

    return id_token.verify_oauth2_token(credential, google_requests.Request(), google_client_id())


def serving_model_version(request: Request) -> str | None:
    predictor = getattr(request.app.state, "predictor", None)
    return getattr(predictor, "model_version", None)


@router.get("/config")
def public_config(request: Request) -> dict:
    """What the sign-in page, the footer and the model page need to know (no secrets)."""
    return {
        "googleClientId": google_client_id() or None,
        "passwordSignup": os.environ.get("ALLOW_SIGNUP", "0") == "1",
        "modelVersion": serving_model_version(request),
    }


class GoogleCredential(BaseModel):
    credential: str = Field(min_length=10, max_length=5000)


@router.post("/auth/google")
def login_google(body: GoogleCredential, db: DB) -> dict:
    if not google_client_id():
        raise HTTPException(status_code=503, detail="Google sign-in is not configured on this server.")
    try:
        claims = verify_google_credential(body.credential)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail="Google sign-in could not be verified.") from exc
    email = str(claims.get("email", "")).lower()
    if not email or not claims.get("email_verified"):
        raise HTTPException(status_code=401, detail="Google account has no verified email.")
    if not email_allowed(email):
        raise HTTPException(status_code=403, detail=f"{email} is not on the list of demo users.")
    user = db.scalar(select(User).where(User.email == email))
    if user is None:
        # Password login stays disabled for Google accounts (random, unknown password).
        import secrets

        user = create_user(db, email, secrets.token_urlsafe(32), role_for_new_user(db, email),
                           str(claims.get("name", "")))
    return {"token": make_token(user.id, user.role), "user": user_json(user)}


@router.post("/auth/login")
def login(body: Credentials, db: DB) -> dict:
    user = db.scalar(select(User).where(User.email == body.email.strip().lower()))
    if user is None or not verify_password(body.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Wrong email or password.")
    return {"token": make_token(user.id, user.role), "user": user_json(user)}


@router.get("/auth/me")
def me(user: CurrentUser) -> dict:
    return user_json(user)


class Profile(BaseModel):
    fullName: str = Field("", max_length=200)
    doctorId: str = Field("", max_length=100)


@router.put("/me/profile")
def save_profile(body: Profile, user: CurrentUser, db: DB) -> dict:
    user.full_name, user.doctor_id = body.fullName.strip(), body.doctorId.strip()
    db.merge(user)
    db.commit()
    return user_json(user)


# ---------- workbench ------------------------------------------------------------------------
def public_base(request: Request) -> str:
    return os.environ.get("PUBLIC_API_URL", str(request.base_url)).rstrip("/")


def case_json(c: Case, base: str) -> dict:
    url = base + signed_image_path(c.image_id) if c.storage_path else (c.image_url or "")
    out = {
        "imageId": c.image_id,
        "patientId": c.patient_id or "—",
        "eye": c.eye if c.eye in ("left", "right") else "unknown",
        "age": c.age,
        "imageUrl": url,
        "patientIdSynthetic": c.patient_id_synthetic,
        "ageSynthetic": c.age_synthetic,
    }
    if c.split:
        out["split"] = c.split
    return out


def score_json(s: AiScore) -> dict:
    return {
        "imageId": s.image_id, "grade": s.grade, "confidence": s.confidence,
        "modelVersion": s.model_version, "status": s.status, "pReferable": s.p_referable,
        "uncertain": s.uncertain, "probabilities": s.probabilities,
        "qualityTier": s.quality_tier, "qualityReason": s.quality_reason,
    }


def mod_json(m: GradeModification) -> dict:
    return {
        "timestamp": m.created_at.isoformat(), "doctorId": m.doctor_id, "clinicianName": m.clinician_name,
        "grade": m.grade if m.grade is not None else 0, "lesions": m.lesions,
        "imageQuality": m.image_quality, "referable": bool(m.referable), "comment": m.comment,
        "userEmail": m.user_email, "modelVersion": m.model_version,
    }


def profile_complete(u: User) -> bool:
    """Grading needs a saved clinician name and doctor ID (stored on the account)."""
    return bool(u.full_name.strip() and u.doctor_id.strip())


@router.get("/workbench")
def workbench(request: Request, user: CurrentUser, db: DB) -> dict:
    """Everything the workbench page needs, in the shape of the frontend's WorkbenchData."""
    base = public_base(request)
    cases = db.scalars(select(Case).order_by(Case.is_sample, Case.image_id)).all()
    grades = db.scalars(select(Grade).where(Grade.user_id == user.id)).all()
    mods = db.scalars(select(GradeModification).where(GradeModification.user_id == user.id)
                      .order_by(GradeModification.created_at)).all()
    scores = db.scalars(select(AiScore)).all()

    mods_by_image: dict[str, list] = {}
    for m in mods:
        mods_by_image.setdefault(m.image_id, []).append(mod_json(m))
    graded = {g.image_id for g in grades}
    is_admin = user.role == "admin"
    visible = [s for s in scores if is_admin or s.image_id in graded]
    return {
        "userId": user.id,
        "isAdmin": is_admin,
        "email": user.email,
        "fullName": user.full_name,
        "doctorId": user.doctor_id,
        "profileComplete": profile_complete(user),
        "cases": [case_json(c, base) for c in cases],
        "grades": {
            g.image_id: {
                "imageId": g.image_id, "doctorId": g.doctor_id, "clinicianName": g.clinician_name,
                "grade": g.grade if g.grade is not None else 0, "lesions": g.lesions,
                "imageQuality": g.image_quality, "referable": bool(g.referable), "comment": g.comment,
                "userEmail": g.user_email, "modelVersion": g.model_version,
                "gradedAt": g.graded_at.isoformat(), "modifications": mods_by_image.get(g.image_id, []),
            }
            for g in grades
        },
        # Blinding: an AI score is only revealed after the clinician saved their own grade.
        # Photos the quality gate refused have no AI grade. They are listed apart, so a UI built
        # before the gate (grade expected in every aiScores entry) keeps working; the current UI
        # merges both and shows "no AI grade" with the reason.
        "aiScores": {s.image_id: score_json(s) for s in visible if s.grade is not None},
        "aiUngradable": {s.image_id: score_json(s) for s in visible if s.grade is None},
    }


class GradeIn(BaseModel):
    # Ignored: the saved profile (PUT /me/profile) is recorded instead. Kept for older clients.
    doctorId: str = Field("", max_length=100)
    clinicianName: str = Field("", max_length=200)
    grade: int = Field(ge=0, le=4)
    lesions: list[str] = Field(default_factory=list, max_length=20)
    imageQuality: Literal["good", "adequate", "ungradable"]
    referable: bool = False
    comment: str = Field("", max_length=5000)
    gradedAt: datetime | None = None


@router.put("/grades/{image_id}")
def save_grade(image_id: str, body: GradeIn, request: Request, user: CurrentUser, db: DB) -> dict:
    """Saves the clinician's grade with its audit metadata: the saved name and doctor ID, the
    sign-in email, and the model version of the AI score it is compared with (or, if the photo is
    not scored yet, of the model this server runs, which will score it)."""
    if db.get(Case, image_id) is None:
        raise HTTPException(status_code=404, detail="Unknown image.")
    if not profile_complete(user):
        raise HTTPException(status_code=409, detail="Save your name and doctor ID first.")
    score = db.get(AiScore, image_id)
    ungradable = body.imageQuality == "ungradable"
    when = body.gradedAt or datetime.now(UTC)
    fields = {
        "doctor_id": user.doctor_id, "clinician_name": user.full_name,
        "image_quality": body.imageQuality, "grade": None if ungradable else body.grade,
        "lesions": body.lesions, "referable": None if ungradable else body.referable,
        "comment": body.comment, "user_email": user.email,
        "model_version": score.model_version if score else serving_model_version(request),
    }
    row = db.scalar(select(Grade).where(Grade.image_id == image_id, Grade.user_id == user.id))
    if row is None:
        row = Grade(image_id=image_id, user_id=user.id, **fields, graded_at=when)
        db.add(row)
    else:
        for k, v in fields.items():
            setattr(row, k, v)
        row.graded_at = when
    db.add(GradeModification(image_id=image_id, user_id=user.id, **fields, created_at=when))
    db.commit()
    return {"saved": True}


# ---------- ground truth (admin) ----------------------------------------------------------------
class TruthIn(BaseModel):
    imageId: str
    drGrade: int = Field(ge=0, le=4)
    dmeRisk: int | None = Field(None, ge=0, le=2)


@router.get("/ground-truth")
def get_truth(_: AdminUser, db: DB) -> list[dict]:
    return [{"imageId": t.image_id, "drGrade": t.dr_grade, "dmeRisk": t.dme_risk}
            for t in db.scalars(select(GroundTruth)).all()]


@router.put("/ground-truth")
def put_truth(rows: list[TruthIn], _: AdminUser, db: DB) -> dict:
    known = set(db.scalars(select(Case.image_id)).all())
    saved = 0
    for r in rows:
        if r.imageId in known:
            db.merge(GroundTruth(image_id=r.imageId, dr_grade=r.drGrade, dme_risk=r.dmeRisk))
            saved += 1
    db.commit()
    return {"saved": saved, "skipped": len(rows) - saved}


# ---------- images -----------------------------------------------------------------------------
@router.get("/images/{image_id}")
def get_image(image_id: str, exp: int, sig: str, db: DB):
    if not check_image_sig(image_id, exp, sig):
        raise HTTPException(status_code=403, detail="Link expired. Reload the page.")
    case = db.get(Case, image_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Unknown image.")
    if not case.storage_path:
        return RedirectResponse(case.image_url or "/")
    root = image_dir().resolve()
    path = (root / case.storage_path).resolve()
    if root not in path.parents or not path.is_file():
        raise HTTPException(status_code=404, detail="Image file missing.")
    return FileResponse(path, headers={"Cache-Control": "private, max-age=3600"})


@router.post("/admin/images")
async def upload_images(
    _: AdminUser, db: DB,
    files: Annotated[list[UploadFile], File()],
    split: Annotated[str, Form()] = "test",
) -> dict:
    from PIL import Image

    if not SPLIT_NAME.fullmatch(split):
        raise HTTPException(status_code=400, detail="split must be letters, digits, - or _.")
    saved, failed = 0, []
    for f in files:
        name = Path(f.filename or "").name
        if Path(name).suffix.lower() not in IMAGE_EXTS:
            failed.append(name)
            continue
        data = await f.read()
        try:
            Image.open(io.BytesIO(data)).verify()
        except Exception:  # noqa: BLE001 - any decode error means "not an image"
            failed.append(name)
            continue
        rel = Path("idrid") / split / name
        (image_dir() / rel).parent.mkdir(parents=True, exist_ok=True)
        (image_dir() / rel).write_bytes(data)
        image_id = Path(name).stem
        case = db.get(Case, image_id) or Case(image_id=image_id)
        case.dataset, case.split, case.storage_path, case.is_sample = "IDRiD", split, rel.as_posix(), False
        db.merge(case)
        saved += 1
    db.commit()
    return {"saved": saved, "failed": failed}


class ScoreRequest(BaseModel):
    batchSize: int = Field(5, ge=1, le=50)


def store_score(db: Session, image_id: str, pred: dict) -> None:
    """Store one prediction. A photo refused by the quality gate is stored with no grade."""
    quality = pred.get("quality") or {}
    db.merge(AiScore(
        image_id=image_id, status=pred["status"], grade=pred["pred_grade"],
        confidence=pred["confidence"], probabilities=pred["probabilities"],
        p_referable=pred["p_referable"], uncertain=pred["uncertain"],
        quality_tier=quality.get("tier"), quality_reason=quality.get("reason"),
        model_version=pred["model_version"], scored_at=datetime.now(UTC),
    ))


_scoring = threading.Lock()  # one batch at a time per instance: bounded CPU and memory


@router.post("/score")
def score_unscored(body: ScoreRequest, request: Request, _: CurrentUser, db: DB) -> dict:
    """Scores up to batchSize images that have no AI score yet, with the model in this process.
    Any signed-in user may run it: it only fills in missing AI scores and returns counts, never a
    grade, so blinding still holds (/workbench shows an AI score only after the user's own grade)."""
    with _scoring:
        return _score_batch(body.batchSize, request.app.state.predictor, db)


def _score_batch(batch_size: int, predictor, db: Session) -> dict:
    from src.inference import load_image_bytes

    done = set(db.scalars(select(AiScore.image_id)).all())
    todo = [c for c in db.scalars(select(Case).where(Case.storage_path.is_not(None))
                                  .order_by(Case.image_id)).all() if c.image_id not in done]
    failed, scored = [], 0
    for c in todo[:batch_size]:
        try:
            pred = predictor.predict(load_image_bytes((image_dir() / c.storage_path).read_bytes()))
            store_score(db, c.image_id, pred)
            db.commit()
            scored += 1
        except Exception:  # noqa: BLE001 - report the image and continue with the batch
            db.rollback()
            failed.append(c.image_id)
    return {"scored": scored, "remaining": len(todo) - scored, "failed": failed}
