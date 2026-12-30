"""
connection.py — The connection to our Postgres database (hosted on Neon).

Why do we need Postgres when we already have Qdrant?
    Qdrant   -> stores the document chunks and finds similar ones
    Postgres -> stores everything else: chat memory now, users and documents later

What is a connection pool?
    Opening a database connection is slow (Neon is on the internet).
    A pool keeps a few connections open and lends them out:
        request comes in -> borrow a connection -> use it -> give it back

This file only creates the pool. The chat memory that uses it is in checkpointer.py.

Usage:
    from app.database.connection import pool
    with pool.connection() as connection:
        connection.execute("SELECT 1")
"""

import atexit

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.core.config import settings

# One pool for the whole app, created once when this file is loaded.
pool = ConnectionPool(
    conninfo=settings.DATABASE_URL,
    min_size=0,      # no connection has to stay open when nobody is using the app
    max_size=5,      # never open more than 5
    # Neon closes connections that are not used for about 5 minutes. We close ours first,
    # after about 2 minutes, so we never use a dead one. (Checking the connection before
    # every use also works, but each check is an extra slow trip to Neon.)
    max_idle=120,
    open=True,
    # These settings are required by LangGraph's PostgresSaver:
    kwargs={
        "autocommit": True,        # save every change right away
        "prepare_threshold": 0,    # the value LangGraph itself uses
        "row_factory": dict_row,   # rows come back as dicts: row["id"], not row[0]
    },
)

# Close the connections when the program ends (without this, Python shows an error on exit)
atexit.register(pool.close)


# ---------------------------------------------------------------------------
# Quick isolated test: can we reach Postgres?
# Run from the project root:   python -m app.database.connection
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Connecting to Postgres...")

    with pool.connection() as connection:
        row = connection.execute("SELECT current_database() AS name").fetchone()

    print(f"  Connected to database: {row['name']}")
    pool.close()
    print("\nConnection test passed.")
