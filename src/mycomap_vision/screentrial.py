"""A silent trial of a cheaper not-a-fungus check (Steve, 2026-12-14). Changes no answer.

v2's gate reads v1's base model, so every photo goes through a second tower. v2's own pass
already gives its 2.5 base vector (the photo tagger reads it), and a gate on that vector can
say "surely a fungus" for most photos: those could skip the second tower. Here it only says
so in a log, beside what today's gate decided, so the two can be compared on real uploads
before anyone lets it skip anything.

MV_GATE_SCREEN_TRIAL names a folder holding the screen: an ordinary gate file
(fungus-gate.npz + .json) whose `unsure` threshold is the cut, so "fungus" means "would have
skipped". Unset: nothing runs and nothing is written.

The log (state/gate-screen-trial.sqlite) holds per photo: when, the model, the two
probabilities, today's verdict, whether it would have skipped, and how long the second pass
took. No photo, vector, name or id: a disagreement is found through the identification log
by its time.

    python -m mycomap_vision.screentrial [log]      the counts so far
"""
from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

from . import config, fungusgate

SETTING = "MV_GATE_SCREEN_TRIAL"
FILE = "gate-screen-trial.sqlite"
GIVE_UP_AFTER = 5                       # failed rows in a row, then the trial stops itself

SCHEMA = """
create table if not exists screen_trial (
    id integer primary key,
    at real not null,                   -- unix seconds
    backbone text not null,
    screen text not null,               -- the screen's fingerprint
    cut real not null,
    p_screen real not null,
    would_skip integer not null,
    verdict text not null,              -- today's gate, the one that answered
    p_fungus real,
    second_pass_ms real
);
"""


class ScreenTrial:
    def __init__(self, screen: "fungusgate.FungusGate", path: Path,
                 note: Callable[[str], None] = print, clock: Callable[[], float] = time.time):
        self.screen, self.base, self.note, self.clock = screen, screen.base, note, clock
        self.cut, self.print_ = float(screen.thresholds.unsure), screen.fingerprint()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False, timeout=1)
        self.conn.execute("pragma journal_mode = wal")
        self.conn.execute("pragma synchronous = normal")
        self.conn.executescript(SCHEMA)
        self.photos = self.would_skip = self.disagreed = self.failed = 0
        self._in_a_row, self.error = 0, None

    def record(self, backbone: str, base_vector: np.ndarray, verdict: dict,
               second_pass_ms: float | None = None) -> None:
        """One photo, after today's gate has judged it. Never raises: the answer is already
        decided, and a trial must not cost anyone theirs. Call with gpu_lock held."""
        if self._in_a_row >= GIVE_UP_AFTER:
            return
        try:
            p = float(self.screen.p_fungus(np.asarray(base_vector, np.float32)[None])[0])
            skip = p >= self.cut
            with self.conn:
                self.conn.execute(
                    "insert into screen_trial (at, backbone, screen, cut, p_screen, would_skip, "
                    "verdict, p_fungus, second_pass_ms) values (?,?,?,?,?,?,?,?,?)",
                    (self.clock(), backbone, self.print_, self.cut, p, int(skip),
                     verdict["verdict"], verdict.get("p_fungus"), second_pass_ms))
            self.photos += 1
            self.would_skip += skip
            self.disagreed += skip and verdict["verdict"] != fungusgate.FUNGUS
            self._in_a_row = 0
        except Exception as e:  # noqa: BLE001 - a trial row is never worth an answer
            self.failed += 1
            self._in_a_row += 1
            self.error = f"{type(e).__name__}: {e}"
            if self._in_a_row in (1, GIVE_UP_AFTER):
                self.note(f"[gate-screen-trial] {'stopped' if self._in_a_row > 1 else 'row lost'}"
                          f": {self.error}")

    def state(self) -> dict:
        """Since this server started (the log keeps every run's rows)."""
        return {"screen": self.print_, "cut": self.cut, "photos": self.photos,
                "would_skip": self.would_skip, "skipped_but_flagged_today": self.disagreed,
                "failed": self.failed, "stopped": self._in_a_row >= GIVE_UP_AFTER,
                "error": self.error}


def log_path() -> Path:
    """On the box state/, beside the identification log; beside the manifest elsewhere."""
    from . import identifylog
    return identifylog.default_path().parent / FILE


def from_setting(note: Callable[[str], None] = print) -> ScreenTrial | None:
    """The trial MV_GATE_SCREEN_TRIAL asks for, or None. A bad setting is said and ignored:
    the server answers as it does without the trial."""
    folder = config.setting(SETTING)
    if not folder:
        return None
    try:
        screen = fungusgate.FungusGate.load(Path(folder))
        if screen is None:
            raise FileNotFoundError(f"no {fungusgate.GATE_NAME}.npz and .json in {folder}")
        trial = ScreenTrial(screen, log_path(), note)
    except Exception as e:  # noqa: BLE001
        note(f"[gate-screen-trial] off: {type(e).__name__}: {e}")
        return None
    note(f"[gate-screen-trial] on ({trial.print_}, cut {trial.cut:.4f}): logs only, "
         "no answer changes")
    return trial


def report(path: Path, since: float = 0.0) -> dict:
    """What the log says so far: photos, how many would have skipped, and the only harm the
    screen can do, photos it would have skipped that today's gate flagged."""
    conn = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        n, skip, flagged, harm, saved, ms = conn.execute(
            "select count(*), coalesce(sum(would_skip), 0), coalesce(sum(verdict <> 'fungus'), 0), "
            "coalesce(sum(would_skip and verdict <> 'fungus'), 0), "
            "coalesce(sum(case when would_skip then second_pass_ms end), 0), avg(second_pass_ms) "
            "from screen_trial where at >= ?", (since,)).fetchone()
        rows = conn.execute("select at, verdict, p_fungus, p_screen from screen_trial where "
                            "would_skip and verdict <> 'fungus' and at >= ? order by at",
                            (since,)).fetchall()
    finally:
        conn.close()
    return {"photos": n, "would_skip": skip, "share": round(skip / n, 4) if n else None,
            "flagged_today": flagged, "skipped_but_flagged_today": harm,
            "second_pass_ms_mean": round(ms, 1) if ms is not None else None,
            "seconds_that_would_be_saved": round(saved / 1000, 1),
            "disagreements": [{"at": a, "today": v, "p_today": p, "p_screen": s}
                              for a, v, p, s in rows]}


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1]) if len(sys.argv) > 1 else log_path()), indent=1))
