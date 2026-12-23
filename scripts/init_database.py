"""Initialize MongoDB collections and indexes for the application database.

Idempotent and non-destructive: existing collections/indexes are left untouched.

Usage:
    uv run python -m scripts.init_database
"""

from __future__ import annotations

from infrastructure.mongodb.client import Mongo
from infrastructure.mongodb.indexes import init_database
from scripts._common import banner, load_settings, run


async def main() -> int:
    settings = load_settings()
    if not settings.mongodb_configured:
        print("[error] MONGODB_URI is not configured. Copy .env.example to .env first.")
        return 1
    mongo = Mongo.from_settings(settings)
    try:
        await mongo.ping()
        banner("init_database")
        info = await init_database(mongo.db, settings.mongodb_gridfs_bucket)
        print(f"database:            {info['database']}")
        print(f"collections checked: {info['collections_checked']}")
        print(f"collections created: {len(info['collections_created'])} {info['collections_created'] or ''}")
        print(f"indexes created:     {len(info['indexes_created'])}")
        for name in info["indexes_created"]:
            print(f"  - {name}")
        print(f"checkpoint database: {mongo.checkpoint_database_name} (LangGraph MongoDBSaver; created lazily)")
        print("OK: database initialised.")
        return 0
    finally:
        await mongo.close()


if __name__ == "__main__":
    raise SystemExit(run(main))
