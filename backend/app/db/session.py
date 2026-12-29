"""Database engine, session factory, SQLite FK pragma, and PostgreSQL row locking."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any

from sqlalchemy import Engine, create_engine, event, select
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.config import Settings, get_settings


def _configure_sqlite_pragmas(dbapi_connection: Any, _connection_record: Any) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def create_db_engine(
    database_url: str,
    echo: bool = False,
    *,
    connect_timeout_s: int = 5,
    pool_size: int = 5,
    max_overflow: int = 10,
    pool_recycle_s: int = 1800,
) -> Engine:
    """Create a SQLAlchemy 2.x Engine configured for PostgreSQL or SQLite."""
    is_sqlite = database_url.startswith("sqlite")
    kwargs: dict[str, Any] = {"echo": echo, "future": True}
    if is_sqlite:
        kwargs["connect_args"] = {"check_same_thread": False}
    else:
        kwargs["pool_pre_ping"] = True
        kwargs["pool_size"] = pool_size
        kwargs["max_overflow"] = max_overflow
        kwargs["pool_recycle"] = pool_recycle_s
        kwargs["connect_args"] = {"connect_timeout": connect_timeout_s}

    engine = create_engine(database_url, **kwargs)
    if is_sqlite:
        event.listen(engine, "connect", _configure_sqlite_pragmas)
    return engine


_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


def init_db_runtime(
    database_url: str | None = None,
    echo: bool | None = None,
    settings: Settings | None = None,
) -> Engine:
    """Initialize global engine and session factory from Settings or explicit override."""
    global _engine, _session_factory
    cfg = settings or get_settings()
    url = database_url or cfg.database_url
    sql_echo = cfg.sql_echo if echo is None else echo
    _engine = create_db_engine(
        url,
        echo=sql_echo,
        connect_timeout_s=cfg.db_connect_timeout_s,
        pool_size=cfg.db_pool_size,
        max_overflow=cfg.db_max_overflow,
        pool_recycle_s=cfg.db_pool_recycle_s,
    )
    _session_factory = sessionmaker(
        bind=_engine, autoflush=False, autocommit=False, expire_on_commit=False
    )
    return _engine


def get_engine() -> Engine:
    if _engine is None:
        return init_db_runtime()
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    if _session_factory is None:
        init_db_runtime()
    assert _session_factory is not None
    return _session_factory


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a transactional database session."""
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()


def lock_for_update_if_supported(stmt: Any, db: Session) -> Any:
    """Apply SELECT ... FOR UPDATE on PostgreSQL; no-op on SQLite."""
    bind = db.get_bind()
    if bind is not None and bind.dialect.name == "postgresql":
        return stmt.with_for_update()
    return stmt


def fetch_locked_row(db: Session, model_cls: Any, *criteria: Any) -> Any:
    """Fetch a single ORM row using row-level locking on PostgreSQL."""
    stmt = lock_for_update_if_supported(select(model_cls).where(*criteria), db)
    return db.execute(stmt).scalar_one_or_none()
