"""The v2 test's cut-off (S2): 15 Jan 2027 00:00 UTC (14 Jan, 7 PM Eastern).

Records first validated at or after it are, or may become, the v2 test. They are never trained
on (dataset_release.build leaves them out of every release that is not a test release, and
aws.check_release_photos and finetune.build_trainset refuse to train on one), and no Human Feedback
queue may hold one (feedback.SealGate).

S2 is a constant, like research_public.SEAL and daily_scores.S2_STOP: no setting moves it, and
lifting it once the test has been scored is a code change.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta

from .early_answers import _parse

S2 = "2027-01-15T00:00:00+00:00"

BEFORE = "before"          # first validated before S2
AFTER = "after"            # at or after it
UNSURE = "unsure"          # only a day is known, too near S2 to tell
UNDATED = "undated"        # nothing says when


def side(first_green_at: str | None, validated_on: str | None, first_seen_at: str | None) -> str:
    """Which side of S2 a record was first validated on: by mycomap.org's first green moment when
    the manifest has one (one that can't be read is never guessed around); else by its first green
    day, which has no time zone here, so the day before S2 and S2's own day are unsure; else by
    when the nightly first listed it green. Only BEFORE may be trained on or queued."""
    s2: datetime = _parse(S2)
    if first_green_at:
        at = _parse(first_green_at)
        return UNDATED if at is None else BEFORE if at < s2 else AFTER
    day = _parse(str(validated_on)[:10]) if validated_on else None
    if day is not None:
        return BEFORE if day < s2 - timedelta(days=1) else AFTER if day > s2 else UNSURE
    seen = _parse(first_seen_at)
    return UNDATED if seen is None else BEFORE if seen < s2 else UNSURE


def date_columns(conn: sqlite3.Connection, prefix: str = "") -> str:
    """The select list of side()'s three dates, null for a column an older manifest lacks."""
    have = {r[1] for r in conn.execute("pragma table_info(records)")}
    return ", ".join(f"{prefix}{c}" if c in have else "null"
                     for c in ("first_green_at", "validated_on", "first_seen_at"))


def not_before(conn: sqlite3.Connection, keys: set[str]) -> int:
    """How many of these records the manifest does not place before S2."""
    return sum(1 for key, *dates in conn.execute(
        f"select observation_id, {date_columns(conn)} from records")
        if key in keys and side(*dates) != BEFORE)
