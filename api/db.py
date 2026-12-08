"""SQL database for the grading workbench (SQLAlchemy 2.0; PostgreSQL in deployment, SQLite works too).

The tables mirror the schema the Lovable app was built on (cases, grades, grade_modifications,
ai_scores, ground_truth, profiles + roles), so the frontend keeps its data model. What Supabase's
row-level security did (AI-score blinding, admin-only ground truth) is enforced in api/data.py.

DATABASE_URL examples
    postgresql+psycopg://dr:dr@localhost:5432/dr       (docker compose, hospital server, Cloud SQL)
    sqlite:///data/workbench.db                         (zero-install fallback on the Mac)
"""

from __future__ import annotations

import logging
import os
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

DEFAULT_DATABASE_URL = "sqlite:///data/workbench.db"
log = logging.getLogger(__name__)


def utcnow() -> datetime:
    return datetime.now(UTC)


def new_id() -> str:
    return str(uuid.uuid4())


class Base(DeclarativeBase):
    pass


class User(Base):
    """Replaces Supabase auth.users + profiles + user_roles."""

    __tablename__ = "users"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    email: Mapped[str] = mapped_column(String(320), unique=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(Text, nullable=False)
    role: Mapped[str] = mapped_column(String(16), nullable=False, default="clinician")
    full_name: Mapped[str] = mapped_column(Text, nullable=False, default="")
    doctor_id: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    __table_args__ = (CheckConstraint("role in ('admin','clinician')", name="users_role_check"),)


class Case(Base):
    __tablename__ = "cases"
    image_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    dataset: Mapped[str] = mapped_column(Text, nullable=False, default="IDRiD")
    split: Mapped[str | None] = mapped_column(Text)
    storage_path: Mapped[str | None] = mapped_column(Text)  # relative to IMAGE_DIR
    image_url: Mapped[str | None] = mapped_column(Text)  # static sample images only
    patient_id: Mapped[str | None] = mapped_column(Text)
    eye: Mapped[str | None] = mapped_column(Text)
    age: Mapped[int | None] = mapped_column(Integer)
    patient_id_synthetic: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    age_synthetic: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    eye_method: Mapped[str | None] = mapped_column(Text)
    source_folder: Mapped[str | None] = mapped_column(Text)
    source_image: Mapped[str | None] = mapped_column(Text)
    source_sha256: Mapped[str | None] = mapped_column(String(64), unique=True)
    is_sample: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Grade(Base):
    """A clinician's current grade for one image (one row per clinician and image)."""

    __tablename__ = "grades"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    image_id: Mapped[str] = mapped_column(ForeignKey("cases.image_id", ondelete="CASCADE"), nullable=False)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    doctor_id: Mapped[str] = mapped_column(Text, nullable=False)
    clinician_name: Mapped[str] = mapped_column(Text, nullable=False, default="")
    image_quality: Mapped[str] = mapped_column(String(16), nullable=False)
    grade: Mapped[int | None] = mapped_column(SmallInteger)
    lesions: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    referable: Mapped[bool | None] = mapped_column(Boolean)
    comment: Mapped[str] = mapped_column(Text, nullable=False, default="")
    user_email: Mapped[str | None] = mapped_column(Text)  # sign-in email at the time of grading
    model_version: Mapped[str | None] = mapped_column(Text)  # model whose AI score it is compared with
    graded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    __table_args__ = (
        UniqueConstraint("image_id", "user_id", name="grades_image_user_key"),
        CheckConstraint("image_quality in ('good','adequate','ungradable')", name="grades_quality_check"),
        CheckConstraint("grade is null or grade between 0 and 4", name="grades_grade_check"),
    )


class GradeModification(Base):
    """Append-only edit history: every save of a grade adds a row (audit trail)."""

    __tablename__ = "grade_modifications"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    image_id: Mapped[str] = mapped_column(ForeignKey("cases.image_id", ondelete="CASCADE"), nullable=False)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    doctor_id: Mapped[str] = mapped_column(Text, nullable=False)
    clinician_name: Mapped[str] = mapped_column(Text, nullable=False, default="")
    image_quality: Mapped[str] = mapped_column(String(16), nullable=False)
    grade: Mapped[int | None] = mapped_column(SmallInteger)
    lesions: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    referable: Mapped[bool | None] = mapped_column(Boolean)
    comment: Mapped[str] = mapped_column(Text, nullable=False, default="")
    user_email: Mapped[str | None] = mapped_column(Text)
    model_version: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class AiScore(Base):
    """Latest model output per image (precomputed so clinicians never wait on the model).

    status "ungradable": the quality gate (src/quality_gate.py) refused the photo before the model
    ran (black, or buried in noise), so grade, confidence and probabilities are null and
    quality_reason says why. A "poor" photo is graded and quality_reason holds the warning.
    """

    __tablename__ = "ai_scores"
    image_id: Mapped[str] = mapped_column(ForeignKey("cases.image_id", ondelete="CASCADE"), primary_key=True)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="graded")
    grade: Mapped[int | None] = mapped_column(SmallInteger)  # null when ungradable
    confidence: Mapped[float | None] = mapped_column(Float)
    probabilities: Mapped[dict | None] = mapped_column(JSON)
    p_referable: Mapped[float | None] = mapped_column(Float)
    uncertain: Mapped[bool | None] = mapped_column(Boolean)
    quality_tier: Mapped[str | None] = mapped_column(String(16))
    quality_reason: Mapped[str | None] = mapped_column(Text)
    model_version: Mapped[str] = mapped_column(Text, nullable=False)
    scored_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    __table_args__ = (CheckConstraint("grade is null or grade between 0 and 4", name="ai_scores_grade_check"),)


class GroundTruth(Base):
    __tablename__ = "ground_truth"
    image_id: Mapped[str] = mapped_column(ForeignKey("cases.image_id", ondelete="CASCADE"), primary_key=True)
    dr_grade: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    dme_risk: Mapped[int | None] = mapped_column(SmallInteger)
    __table_args__ = (CheckConstraint("dr_grade between 0 and 4", name="ground_truth_grade_check"),)


_engine = None
_Session: sessionmaker | None = None


def database_url() -> str:
    return os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL)


def init_engine(url: str | None = None):
    """Create the engine and the tables (idempotent: create_all skips existing tables)."""
    global _engine, _Session
    url = url or database_url()
    if url.startswith("sqlite:///"):
        from pathlib import Path

        Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    _engine = create_engine(url, pool_pre_ping=True)
    _Session = sessionmaker(bind=_engine, expire_on_commit=False)
    Base.metadata.create_all(_engine)
    upgrade_ai_scores(_engine)
    upgrade_grades(_engine)
    return _engine


def upgrade_ai_scores(engine) -> None:
    """Bring an ai_scores table created before the quality gate up to date (idempotent).

    create_all does not alter existing tables. Older tables have grade/confidence NOT NULL and no
    quality_reason column. PostgreSQL is altered in place. SQLite cannot drop NOT NULL, so there
    the table is recreated: AI scores are derived data, re-run the scoring to fill it again.
    """
    from sqlalchemy import inspect, text

    insp = inspect(engine)
    if not insp.has_table("ai_scores"):
        return
    cols = {c["name"]: c for c in insp.get_columns("ai_scores")}
    if "quality_reason" in cols and cols["grade"]["nullable"]:
        return
    if engine.dialect.name == "sqlite":
        AiScore.__table__.drop(engine)
        AiScore.__table__.create(engine)
        log.warning("ai_scores recreated for the quality gate (nullable grade); re-run the AI scoring")
        return
    with engine.begin() as conn:
        conn.execute(text("alter table ai_scores add column if not exists quality_reason text"))
        conn.execute(text("alter table ai_scores alter column grade drop not null"))
        conn.execute(text("alter table ai_scores alter column confidence drop not null"))


GRADE_AUDIT_COLUMNS = ("user_email", "model_version")


def upgrade_grades(engine) -> None:
    """Add the audit columns (sign-in email, model version) to grades tables created before them
    (idempotent). Existing rows get the email of the account that saved them; their model version
    stays empty because it was not recorded at the time."""
    from sqlalchemy import inspect, text

    insp = inspect(engine)
    for table in ("grades", "grade_modifications"):
        if not insp.has_table(table):
            continue
        have = {c["name"] for c in insp.get_columns(table)}
        missing = [c for c in GRADE_AUDIT_COLUMNS if c not in have]
        if not missing:
            continue
        with engine.begin() as conn:
            for col in missing:
                conn.execute(text(f"alter table {table} add column {col} text"))
            if "user_email" in missing:
                conn.execute(text(f"update {table} set user_email = "
                                  f"(select email from users where users.id = {table}.user_id)"))
        log.warning("%s: added %s", table, ", ".join(missing))


def get_session() -> Iterator[Session]:
    if _Session is None:
        init_engine()
    with _Session() as session:
        yield session
