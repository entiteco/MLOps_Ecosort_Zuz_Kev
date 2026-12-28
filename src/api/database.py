"""SQLAlchemy models, schema creation and seed."""

import hashlib
from collections.abc import Iterator
from datetime import UTC, datetime

from sqlalchemy import DateTime, ForeignKey, String, create_engine, select, text
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from src.api.config import DATABASE_URL, SEED_USERS

engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)

# Arbitrary constant shared by all API instances.
INIT_LOCK_ID = 720011


class Base(DeclarativeBase):
    pass


def utc_now() -> datetime:
    return datetime.now(UTC)


class ApiUser(Base):
    __tablename__ = "api_users"

    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True)
    # SHA-256 hex digest of the key; the clear key is never stored.
    api_key: Mapped[str] = mapped_column(String(64), unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    is_active: Mapped[bool] = mapped_column(default=True)


class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("api_users.id"), index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, index=True
    )
    model_version: Mapped[str] = mapped_column(String(128))
    predicted_class: Mapped[str] = mapped_column(String(32))
    confidence: Mapped[float]
    latency_ms: Mapped[float]
    mean_r: Mapped[float]
    mean_g: Mapped[float]
    mean_b: Mapped[float]
    mean_brightness: Mapped[float]


def hash_api_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode()).hexdigest()


def init_db() -> None:
    """Create missing tables, then create the seed users or refresh their keys."""
    with engine.begin() as connection:
        if connection.dialect.name == "postgresql":
            # Serializes startup when several API instances start together.
            connection.execute(
                text("SELECT pg_advisory_xact_lock(:lock_id)"), {"lock_id": INIT_LOCK_ID}
            )
        Base.metadata.create_all(connection)
        with Session(bind=connection) as session:
            for username, api_key in SEED_USERS.items():
                user = session.scalar(select(ApiUser).where(ApiUser.username == username))
                if user is None:
                    session.add(ApiUser(username=username, api_key=hash_api_key(api_key)))
                else:
                    user.api_key = hash_api_key(api_key)
            session.flush()


def get_db() -> Iterator[Session]:
    with SessionLocal() as session:
        yield session
