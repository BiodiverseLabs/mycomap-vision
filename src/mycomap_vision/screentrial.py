"""A quick not-a-fungus check on v2's own base vector, ahead of the full one (Steve, 2026-12-14).

v2's gate reads v1's base model, so every photo goes through a second tower. v2's own pass
already gives its 2.5 base vector (the photo tagger reads it), and a gate on that vector can
say "surely a fungus" for about nine photos in ten. Two settings, each naming a folder with
the screen, an ordinary gate file (fungus-gate.npz + .json) whose `unsure` threshold is the cut:

MV_GATE_SCREEN        a photo at or over the cut is a fungus and skips the second tower
                      (Steve, 2026-12-15). Every other photo gets the full check, as before.
                      One cleared photo in MV_GATE_SCREEN_CHECK (20) gets it too, and is
                      answered by it, so what the screen lets through is always being measured.
                      Which ones is read from the photo's own vector, not drawn: the same
                      photo is answered the same way every time.
MV_GATE_SCREEN_TRIAL  logs only: every photo gets the full check and no answer changes.
                      Ignored while MV_GATE_SCREEN is set.

Both unset: nothing runs and nothing is written. A screen that can't score, or whose log
fails GIVE_UP_AFTER times in a row, stops, and every photo gets the full check again.

The log (state/gate-screen-trial.sqlite) holds per photo: when, the model, the two
probabilities, the full check's verdict ("skipped" when it didn't run), whether the screen
cleared it, and how long the second pass took. No photo, vector, name or id: a disagreement
is found through the identification log by its time.

    python -m mycomap_vision.screentrial [log]      the counts so far
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

from . import config, fungusgate

SKIP_SETTING = "MV_GATE_SCREEN"
CHECK_SETTING = "MV_GATE_SCREEN_CHECK"
SETTING = "MV_GATE_SCREEN_TRIAL"
FILE = "gate-screen-trial.sqlite"
GIVE_UP_AFTER = 5                       # failures in a row, then the screen stops itself
CHECK_EVERY = 20                        # 1 cleared photo in this many gets the full check too
SKIPPED = "skipped"                     # the log's verdict for a photo with no full check
WATCH_DAYS = 30                         # the nightly line's window, and when it warns:
WARN_AT_LEAST, WARN_SHARE = 5, 0.01     # this many flagged, and over this share of the checked

SCHEMA = """
create table if not exists screen_trial (
    id integer primary key,
    at real not null,                   -- unix seconds
    backbone text not null,
    screen text not null,               -- the screen's fingerprint
    cut real not null,
    p_screen real not null,
    would_skip integer not null,        -- the screen cleared it
    verdict text not null,              -- the full check's, or 'skipped' when it didn't run
    p_fungus real,
    second_pass_ms real
);
"""


class ScreenTrial:
    def __init__(self, screen: "fungusgate.FungusGate", path: Path,
                 note: Callable[[str], None] = print, clock: Callable[[], float] = time.time,
                 skipping: bool = False, check_every: int = CHECK_EVERY):
        if check_every < 1:
            raise ValueError(f"{CHECK_SETTING} must be 1 or more, not {check_every}")
        self.screen, self.base, self.note, self.clock = screen, screen.base, note, clock
        self.skipping, self.check_every = skipping, check_every
        self.cut, self.print_ = float(screen.thresholds.unsure), screen.fingerprint()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False, timeout=1)
        self.conn.execute("pragma journal_mode = wal")
        self.conn.execute("pragma synchronous = normal")
        self.conn.executescript(SCHEMA)
        self.photos = self.would_skip = self.skipped = self.disagreed = self.failed = 0
        self._in_a_row, self.error = 0, None

    @property
    def stopped(self) -> bool:
        return self._in_a_row >= GIVE_UP_AFTER

    def score(self, base_vector: np.ndarray) -> float | None:
        """The screen's p(fungus) for one photo; None when it has stopped or can't say, and
        the photo then gets the full check. Never raises. Call with gpu_lock held."""
        if self.stopped:
            return None
        try:
            p = float(self.screen.p_fungus(np.asarray(base_vector, np.float32)[None])[0])
            if not np.isfinite(p):
                raise ValueError(f"p(fungus) is {p}")
            return p
        except Exception as e:  # noqa: BLE001 - the full check answers instead
            self._fail(e)
            return None

    def skips(self, p: float, base_vector: np.ndarray) -> bool:
        """Whether this photo is answered without the second pass: cleared by the screen, and
        not one of the 1 in `check_every` that get the full check anyway."""
        return self.skipping and p >= self.cut and not self._checked(base_vector)

    def _checked(self, base_vector: np.ndarray) -> bool:
        digest = hashlib.sha256(np.asarray(base_vector, np.float32).tobytes()).digest()
        return int.from_bytes(digest[:8], "big") % self.check_every == 0

    def cleared(self, p: float) -> dict:
        """A skipped photo's verdict, in the gate's own form (FungusGate.judge)."""
        return {"verdict": fungusgate.FUNGUS, "p_fungus": round(p, 4),
                "message": fungusgate.MESSAGES.get(fungusgate.FUNGUS)}

    def record(self, backbone: str, p: float, verdict: dict | None = None,
               second_pass_ms: float | None = None) -> None:
        """One photo's row: the full check's `verdict`, or None when it was skipped. Never
        raises: the answer is already decided, and a row must not cost anyone theirs."""
        if self.stopped:
            return
        try:
            over = p >= self.cut
            said = SKIPPED if verdict is None else verdict["verdict"]
            with self.conn:
                self.conn.execute(
                    "insert into screen_trial (at, backbone, screen, cut, p_screen, would_skip, "
                    "verdict, p_fungus, second_pass_ms) values (?,?,?,?,?,?,?,?,?)",
                    (self.clock(), backbone, self.print_, self.cut, p, int(over), said,
                     None if verdict is None else verdict.get("p_fungus"), second_pass_ms))
            self.photos += 1
            self.would_skip += over
            self.skipped += verdict is None
            self.disagreed += over and said not in (SKIPPED, fungusgate.FUNGUS)
            self._in_a_row = 0
        except Exception as e:  # noqa: BLE001 - a row is never worth an answer
            self._fail(e)

    def _fail(self, e: Exception) -> None:
        self.failed += 1
        self._in_a_row += 1
        self.error = f"{type(e).__name__}: {e}"
        if self._in_a_row in (1, GIVE_UP_AFTER):
            what = "stopped, every photo gets the full check" if self.stopped else "a photo failed"
            self.note(f"[gate-screen] {what}: {self.error}")

    def state(self) -> dict:
        """Since this server started (the log keeps every run's rows)."""
        return {"skipping": self.skipping and not self.stopped, "screen": self.print_,
                "cut": self.cut, "check_every": self.check_every if self.skipping else None,
                "photos": self.photos, "cleared": self.would_skip, "skipped": self.skipped,
                "cleared_but_flagged": self.disagreed, "failed": self.failed,
                "stopped": self.stopped, "error": self.error}


def log_path() -> Path:
    """On the box state/, beside the identification log; beside the manifest elsewhere."""
    from . import identifylog
    return identifylog.default_path().parent / FILE


def from_setting(note: Callable[[str], None] = print) -> ScreenTrial | None:
    """The screen MV_GATE_SCREEN (skips) or MV_GATE_SCREEN_TRIAL (logs only) asks for, or
    None. A bad setting is said and ignored: every photo then gets the full check."""
    skipping = bool(config.setting(SKIP_SETTING))
    folder = config.setting(SKIP_SETTING) or config.setting(SETTING)
    if not folder:
        return None
    try:
        screen = fungusgate.FungusGate.load(Path(folder))
        if screen is None:
            raise FileNotFoundError(f"no {fungusgate.GATE_NAME}.npz and .json in {folder}")
        every = int(config.setting(CHECK_SETTING) or CHECK_EVERY) if skipping else CHECK_EVERY
        trial = ScreenTrial(screen, log_path(), note, skipping=skipping, check_every=every)
    except Exception as e:  # noqa: BLE001
        note(f"[gate-screen] off, every photo gets the full check: {type(e).__name__}: {e}")
        return None
    note(f"[gate-screen] on ({trial.print_}, cut {trial.cut:.4f}): "
         + (f"photos it clears skip the second pass, 1 in {every} checked anyway" if skipping
            else "logs only, no answer changes"))
    return trial


def report(path: Path, since: float = 0.0) -> dict:
    """What the log says: photos, how many the screen cleared and how many of those skipped
    the full check; and the only harm the screen can do, cleared photos the full check flags,
    counted over the cleared photos that got it (`cleared_and_checked`)."""
    conn = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    flagged = f"verdict not in ('{fungusgate.FUNGUS}', '{SKIPPED}')"
    try:
        n, cleared, skipped, flags, harm, ms = conn.execute(
            "select count(*), coalesce(sum(would_skip), 0), "
            f"coalesce(sum(verdict = '{SKIPPED}'), 0), "
            f"coalesce(sum({flagged}), 0), coalesce(sum(would_skip and {flagged}), 0), "
            "avg(second_pass_ms) from screen_trial where at >= ?", (since,)).fetchone()
        rows = conn.execute(f"select at, verdict, p_fungus, p_screen from screen_trial where "
                            f"would_skip and {flagged} and at >= ? order by at",
                            (since,)).fetchall()
    finally:
        conn.close()
    return {"photos": n, "cleared": cleared, "share": round(cleared / n, 4) if n else None,
            "skipped": skipped, "cleared_and_checked": cleared - skipped,
            "flagged": flags, "cleared_but_flagged": harm,
            "second_pass_ms_mean": round(ms, 1) if ms is not None else None,
            "seconds_saved": round(skipped * (ms or 0) / 1000, 1),
            "disagreements": [{"at": a, "full_check": v, "p_full": p, "p_screen": s}
                              for a, v, p, s in rows]}


def night_line(path: Path, now: float) -> str | None:
    """One line for the nightly log on the last WATCH_DAYS days, a WARNING when the full check
    flags more of the cleared photos than it did in the silent trial (3 of 1,084); None with
    no rows."""
    r = report(path, now - WATCH_DAYS * 86400)
    if not r["photos"]:
        return None
    harm, checked = r["cleared_but_flagged"], r["cleared_and_checked"]
    bad = harm >= WARN_AT_LEAST and harm > WARN_SHARE * checked
    return (f"[gate-screen] {'WARNING: ' if bad else ''}last {WATCH_DAYS} days: "
            f"{r['photos']:,} photos, {r['skipped']:,} skipped the full check; of "
            f"{checked:,} cleared photos that got it, it flagged {harm:,}")


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1]) if len(sys.argv) > 1 else log_path()), indent=1))
