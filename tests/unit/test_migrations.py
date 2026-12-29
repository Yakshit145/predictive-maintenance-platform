"""Alembic migration upgrade -> downgrade -> upgrade verification on SQLite."""

from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import inspect

from backend.app.db.session import create_db_engine

EXPECTED_TABLES = {
    "machines",
    "simulation_sessions",
    "sensor_readings",
    "model_versions",
    "predictions",
    "anomaly_detections",
    "alerts",
    "machine_latest_state",
    "offline_evaluations",
    "users",
    "oauth_accounts",
    "user_sessions",
    "oauth_states",
    "audit_logs",
}


def test_alembic_upgrade_downgrade_upgrade_cycle(tmp_path: Path) -> None:
    db_file = tmp_path / "migration_test.db"
    db_url = f"sqlite:///{db_file}"

    cfg = Config(str(Path(__file__).resolve().parents[2] / "backend" / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", db_url)

    command.upgrade(cfg, "head")
    engine = create_db_engine(db_url)
    tables_up = set(inspect(engine).get_table_names())
    assert EXPECTED_TABLES.issubset(tables_up)
    engine.dispose()

    command.downgrade(cfg, "base")
    engine = create_db_engine(db_url)
    tables_down = set(inspect(engine).get_table_names())
    assert EXPECTED_TABLES.isdisjoint(tables_down)
    engine.dispose()

    command.upgrade(cfg, "head")
    engine = create_db_engine(db_url)
    tables_up_again = set(inspect(engine).get_table_names())
    assert EXPECTED_TABLES.issubset(tables_up_again)
    engine.dispose()
