"""How many reference vectors each backbone has, counted once per change of the manifest.

Every identification asks this three times (which backbones are ready, and twice for the
index version) under the manifest lock, and the count is a full pass over the embeddings
table: about 4.4 million rows on the box, about 1 s each time (speed test, 2026-12-13).
The answer only changes when the manifest does, so it is kept until then.

"Changed" is read from SQLite itself, so no writer has to remember to say so:
  - ``conn.total_changes``: any row this connection inserted, updated or deleted (Human
    Feedback's photo exclusions and specimen crops, the permissions sync);
  - ``pragma <schema>.data_version`` for every database open on it: any commit by another
    connection or process (the nightly update writes through its own connection, and so
    does any ``mv`` command run on the box).
A release swap is a new process, so it starts with nothing kept. A mark that moves for a
reason other than the embeddings only costs one recount, as before this change.
"""
from __future__ import annotations

import sqlite3

COUNT_SQL = "select backbone, count(*) from embeddings group by 1"


def change_mark(conn: sqlite3.Connection) -> tuple:
    """Moves whenever anything in the manifest (or a database attached to it) may have
    changed since the last call on this connection."""
    schemas = [row[1] for row in conn.execute("pragma database_list")]
    return (conn.total_changes,
            tuple((s, conn.execute(f'pragma "{s}".data_version').fetchone()[0])
                  for s in schemas))


class EmbeddedCounts:
    """{backbone: vectors} from `conn`, recounted only after a change. Not thread-safe on
    its own: call it under the lock that guards `conn` (api.py's db_lock)."""

    def __init__(self) -> None:
        self._mark: tuple | None = None
        self._counts: dict[str, int] = {}

    def get(self, conn: sqlite3.Connection) -> dict[str, int]:
        mark = change_mark(conn)          # taken first: a write during the count recounts
        if mark != self._mark:
            self._counts = dict(conn.execute(COUNT_SQL).fetchall())
            self._mark = mark
        return dict(self._counts)
