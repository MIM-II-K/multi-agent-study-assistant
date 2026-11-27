"""Create collections, validators and indexes in the configured MongoDB database.

Usage:  python scripts/init_db.py
Reads MONGODB_URI and MONGODB_DB from the environment or .env. Safe to run repeatedly.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config.settings import Settings  # noqa: E402
from app.core.logging import configure_logging  # noqa: E402
from app.database.client import create_client, get_database, ping  # noqa: E402
from app.database.setup import ensure_schema  # noqa: E402


def main() -> int:
    settings = Settings()
    configure_logging(settings.log_level)
    db = get_database(create_client(settings), settings)
    ping(db)
    created = ensure_schema(db)
    for name, indexes in created.items():
        print(f"{name:24} indexes: {', '.join(indexes)}")
    print(f"\nDatabase '{settings.mongodb_db}' is ready ({len(created)} collections).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())