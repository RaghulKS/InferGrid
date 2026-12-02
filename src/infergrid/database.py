"""Select the local baseline or optional shared PostgreSQL queue."""

import os

from infergrid.store import Store


class StoreUnavailable(OSError):
    """A bounded database operation failed; its commit outcome may be unknown."""


def open_store(path=None, **options):
    target = str(
        path if path is not None else os.getenv("INFERGRID_DATABASE_URL", ".local/infergrid.db")
    )
    if target.startswith(("postgresql://", "postgres://")):
        from infergrid.postgres import PostgresStore

        return PostgresStore(target, **options)
    return Store(target, **options)
