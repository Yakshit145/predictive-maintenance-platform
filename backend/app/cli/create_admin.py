"""One-time administrative bootstrap command (never uses hardcoded passwords).

Usage (PowerShell):
    $env:BOOTSTRAP_ADMIN_EMAIL = "admin@example.com"
    $env:BOOTSTRAP_ADMIN_PASSWORD = "<strong-password>"
    .\\.venv\\Scripts\\python.exe -m backend.app.cli.create_admin
"""

from __future__ import annotations

import argparse
import getpass
import sys

from backend.app.core.config import get_settings
from backend.app.db.session import get_session_factory, init_db_runtime
from backend.app.services.auth_service import bootstrap_admin_user


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bootstrap an initial admin account safely.")
    parser.add_argument(
        "--promote-existing",
        action="store_true",
        help="Explicitly allow promoting an existing ordinary user account to admin.",
    )
    parser.add_argument(
        "--allow-additional-admin",
        action="store_true",
        help="Explicitly allow creating another admin when an active admin already exists.",
    )
    parser.add_argument(
        "--reset-password",
        action="store_true",
        help="Explicitly overwrite the password if the admin account already exists.",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    init_db_runtime(settings.database_url, echo=settings.sql_echo, settings=settings)

    email = settings.bootstrap_admin_email
    password = settings.bootstrap_admin_password
    display_name = settings.bootstrap_admin_display_name

    if not email:
        email = input("Admin email: ").strip()
    if not password:
        password = getpass.getpass("Admin password (min 10 chars): ")

    factory = get_session_factory()
    with factory() as db:
        admin, created = bootstrap_admin_user(
            db,
            email=email,
            password=password,
            display_name=display_name,
            allow_promote_existing=args.promote_existing,
            allow_additional_admin=args.allow_additional_admin,
            reset_password=args.reset_password,
        )
        admin_id, admin_email, admin_role = admin.id, admin.email, admin.role
    verb = "Created" if created else "Verified/Updated"
    print(f"{verb} admin user id={admin_id} email={admin_email} role={admin_role}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
