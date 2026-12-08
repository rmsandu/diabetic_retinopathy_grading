"""Admin CLI for the workbench database.

    python -m api.manage create-user --email you@example.org --role admin
    python -m api.manage list-users

Uses DATABASE_URL like the API. The password is asked for interactively (not stored in shell history).
"""

from __future__ import annotations

import argparse
import getpass

from sqlalchemy import select

from api.data import create_user
from api.db import User, get_session, init_engine


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create-user")
    c.add_argument("--email", required=True)
    c.add_argument("--role", choices=["admin", "clinician"], default="clinician")
    c.add_argument("--name", default="")
    c.add_argument("--password", help="omit to be prompted (recommended)")
    sub.add_parser("list-users")
    args = ap.parse_args(argv)

    init_engine()
    db = next(get_session())
    if args.cmd == "create-user":
        password = args.password or getpass.getpass("Password (min 8 characters): ")
        if len(password) < 8:
            print("Password too short.")
            return 1
        if db.scalar(select(User).where(User.email == args.email.strip().lower())):
            print(f"{args.email} already exists.")
            return 1
        u = create_user(db, args.email, password, args.role, args.name)
        print(f"Created {u.role} {u.email}.")
    else:
        for u in db.scalars(select(User).order_by(User.created_at)).all():
            print(f"{u.role:<10} {u.email:<40} {u.full_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
