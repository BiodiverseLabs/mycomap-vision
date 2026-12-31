"""The queue in front of the model (docs/api.md §5, docs/capacity.md).

One worker answers identifications one batch at a time, holding the model lock (the
nightly update takes the same lock between batches). Three rules:

- **Interactive first.** The website and app calls go ahead of developer and
  by-observation calls (Steve, 2026-10-11), and treebarkid.com's visitors (trees_api.py)
  go between the two (Steve, 2026-12-16); within each, first come first served.
- **One photo at a time behind them.** A lower-priority find gives its photos as `steps`:
  the worker reads one, then looks at the queue again, so a person who arrives meanwhile
  waits for one photo and not for the whole find (mycomap.org's finds are about 15 s each;
  Steve, 2026-12-16). The find keeps its place among the others like it.
- **One search per batch.** Scoring against the reference set costs ~1.85 s per call on
  the box whatever the number of photos (the float16 reference vectors are widened
  once per call), so the jobs waiting on the same index when the worker starts are
  embedded one after another and then scored together in one pass. Their answers are
  the same as one at a time (`identify_vectors(..., sims=)` takes each job's rows).

A job is refused up front when the work already ahead of it is estimated to take more
than `max_wait` seconds (`Busy`, with that estimate for Retry-After). The estimate uses
the measured seconds per photo embedded and per search pass, updated after each batch.
With a GPU worker (homegpu.py) it is still what this server alone would take (`displaced`):
a worker can go away at any moment, and what was let in must then be finished here.

Timing per job (apiv1.Timer): `embed_ms` its own photos, `score_ms` the shared search plus
its own scoring, `queue_ms` everything else between arriving here and its answer
(waiting for jobs ahead, and for the other jobs of its batch).
"""

from __future__ import annotations

import itertools
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Callable

import numpy as np


class Busy(RuntimeError):
    def __init__(self, wait_seconds: float):
        super().__init__(f"about {wait_seconds:.0f} s of work is ahead")
        self.wait_seconds = wait_seconds


# Who goes first (Job.rank): a person identifying a fungus, a person identifying a tree, then
# finds nobody is waiting on (developers', mycomap.org's by observation).
PERSON, TREE, AUTOMATIC = 0, 1, 2


def rank_of(interactive: bool) -> int:
    return PERSON if interactive else AUTOMATIC


@dataclass
class Job:
    key: object                                     # jobs with the same key share a search
    photos: int                                     # photos this job embeds
    embed: Callable[[], np.ndarray]                 # -> (n, d) unit vectors to score: the
                                                    # new photos' (and a session's stored ones)
    search: Callable[[np.ndarray], np.ndarray] | None  # (n, d) -> (n, reference photos);
                                                    # None: only embed (a photo sent ahead)
    finish: Callable[[np.ndarray, np.ndarray], dict]  # (vectors, their sims rows) -> answer
    interactive: bool = True
    rank: int | None = None                         # None: from `interactive`
    # False: other work than a fungus identification (trees_api.py). Its time is left out of
    # the measured seconds the wait estimates and the speed chart are made from.
    measured: bool = True
    # A lower-priority find's photos, each read on its own (one call a photo, in order)
    # before `embed`, which then only puts the vectors together. `photos` counts them all.
    steps: list[Callable[[], None]] = field(default_factory=list)
    spent: float = 0.0                              # seconds its steps have taken
    displaced: float = 0.0                          # ModelQueue.displaced's change over them
    timer: object = None                            # apiv1.Timer, or None
    seq: int = 0
    arrived: float = 0.0
    future: Future = field(default_factory=Future)

    def __post_init__(self):
        self.stepped = bool(self.steps)
        if self.rank is None:
            self.rank = rank_of(self.interactive)

    def to_read(self) -> int:
        """Photos still to embed."""
        return len(self.steps) if self.stepped else self.photos


class ModelQueue:
    def __init__(self, lock: threading.Lock, max_wait: float = 20.0,
                 max_batch_photos: int = 20, embed_seconds: float = 1.6,
                 search_seconds: float = 2.0, clock: Callable[[], float] = time.monotonic,
                 note=print, start: bool = True,
                 on_batch: Callable[[int, float], None] | None = None,
                 displaced: Callable[[], float] | None = None):
        self.lock, self.max_wait, self.max_batch_photos = lock, max_wait, max_batch_photos
        # (photos embedded, seconds embedding and searching them) after every batch: the
        # daily speed chart (speedlog.py). Never lets a failure reach the callers.
        self.on_batch = on_batch
        # A running total (homegpu.Hub.displaced_seconds): added to the time an embed took,
        # its change over the embed gives the time this server alone would have needed.
        self.displaced = displaced or (lambda: 0.0)
        self.embed_seconds, self.search_seconds = embed_seconds, search_seconds
        self.clock, self.note = clock, note
        self._jobs: list[Job] = []
        self._running_photos = 0
        self._running_later = 0                     # photos left in a find read one at a time
        self._running_rank = AUTOMATIC              # that find's
        self._busy = False                          # a batch is being answered
        self._last_seen: float | None = None        # last job arrived or finished (clock)
        self._cond = threading.Condition()
        self._seq = itertools.count()
        self.batches = 0                            # searches run (for tests and health)
        if start:
            threading.Thread(target=self._work, name="model queue", daemon=True).start()

    # --- the callers' side --------------------------------------------------------------

    def ahead_seconds(self, interactive: bool = True, rank: int | None = None) -> float:
        """Estimated seconds of work ahead of a new job of this kind."""
        with self._cond:
            return self._ahead(rank_of(interactive) if rank is None else rank)

    def _ahead(self, rank: int) -> float:
        photos = self._running_photos + sum(j.to_read() for j in self._jobs
                                            if j.rank <= rank)
        if rank >= self._running_rank:              # the find being read keeps its place
            photos += self._running_later
        if not photos:
            return 0.0
        return photos * self.embed_seconds + self.search_seconds

    def admit(self, interactive: bool = True, rank: int | None = None) -> None:
        """Raise Busy when the work ahead would take longer than `max_wait`."""
        wait = self.ahead_seconds(interactive, rank)
        if wait > self.max_wait:
            raise Busy(wait)

    def run(self, job: Job, timeout: float | None = 600.0) -> dict:
        """Queue the job and wait for its answer (its own exception, if it failed)."""
        job.seq, job.arrived = next(self._seq), self.clock()
        with self._cond:
            self._jobs.append(job)
            self._last_seen = job.arrived
            self._cond.notify()
        return job.future.result(timeout=timeout)

    def idle(self) -> bool:
        """Nothing waiting and no batch running: what lower-priority work waits for
        (looked.Worker makes its maps only then)."""
        with self._cond:
            return not self._jobs and not self._busy

    def quiet_seconds(self) -> float:
        """Seconds since the last identification arrived or was answered: 0 while one is
        waiting or running, infinite before the first. A stream of identifications sent one
        after another (mycomap.org's auto-validation asks for the next record as soon as the
        last is answered) leaves the queue idle for a moment between each, but never quiet;
        the Excluded photos preload waits for quiet (looked.Worker, Steve 2026-11-07)."""
        with self._cond:
            if self._jobs or self._busy:
                return 0.0
            if self._last_seen is None:
                return float("inf")
            return max(0.0, self.clock() - self._last_seen)

    def state(self) -> dict:
        with self._cond:
            return {"queued_jobs": len(self._jobs),
                    "queued_photos": sum(j.to_read() for j in self._jobs),
                    "embed_seconds_per_photo": round(self.embed_seconds, 2),
                    "search_seconds": round(self.search_seconds, 2),
                    "batches": self.batches}

    # --- the worker -----------------------------------------------------------------------

    def _take_batch(self) -> list[Job]:
        """The first job by priority, and the jobs waiting with the same key behind it
        (still by priority) up to max_batch_photos. A find with photos left to read one at
        a time (`steps`) comes alone, and joins no other's batch. Call holding _cond."""
        ordered = sorted(self._jobs, key=lambda j: (j.rank, j.seq))
        first = ordered[0]
        self._running_later = 0
        if first.steps:
            self._jobs.remove(first)
            self._running_photos, self._running_later = 1, len(first.steps) - 1
            self._running_rank = first.rank
            return [first]
        batch, photos = [first], first.to_read()
        for j in ordered[1:]:
            if (j.key == first.key and not j.steps
                    and photos + j.to_read() <= self.max_batch_photos):
                batch.append(j)
                photos += j.to_read()
        for j in batch:
            self._jobs.remove(j)
        self._running_photos = photos
        return batch

    def _work(self) -> None:
        while True:
            with self._cond:
                while not self._jobs:
                    self._cond.wait()
                batch = self._take_batch()
                self._busy = True
            again = False
            try:
                if batch[0].steps:
                    again = self.run_step(batch[0])
                else:
                    self.run_batch(batch)
            finally:
                with self._cond:
                    if again:                       # its old place: ordered by seq
                        self._jobs.append(batch[0])
                    self._running_photos = self._running_later = 0
                    self._busy = False
                    self._last_seen = self.clock()

    def run_step(self, job: Job) -> bool:
        """Read one photo of a find. True: queue it again, for the next photo or, after the
        last, its answer. False: the photo failed, and the find with it."""
        with self.lock:
            start, before = self.clock(), self.displaced()
            try:
                job.steps.pop(0)()
            except Exception as e:  # noqa: BLE001 - this find's photo; the others go on
                job.future.set_exception(e)
                return False
            job.spent += self.clock() - start
            job.displaced += self.displaced() - before
        return True

    def run_batch(self, batch: list[Job]) -> None:
        """Embed each job, score them all in one search, finish each. A job that fails
        fails alone."""
        with self.lock:
            done: list[tuple[Job, np.ndarray, float]] = []
            for job in batch:
                start, before = self.clock(), self.displaced()
                try:
                    vecs = np.asarray(job.embed())
                except Exception as e:  # noqa: BLE001 - this job's photos; the rest go on
                    job.future.set_exception(e)
                    continue
                done.append((job, vecs, job.spent + self.clock() - start))
                job.displaced += self.displaced() - before
            if not done:
                return
            start = self.clock()
            search = done[0][0].search
            try:
                sims = (search(np.concatenate([v for _, v, _ in done])) if search is not None
                        else np.empty((sum(len(v) for _, v, _ in done), 0)))
            except Exception as e:  # noqa: BLE001 - the whole pass failed: tell them all
                for job, _, _ in done:
                    job.future.set_exception(e)
                return
            searched = self.clock() - start
            self.batches += 1
            row = 0
            for job, vecs, embedded in done:
                rows = sims[row:row + len(vecs)]
                row += len(vecs)
                start = self.clock()
                try:
                    answer = job.finish(vecs, rows)
                except Exception as e:  # noqa: BLE001
                    job.future.set_exception(e)
                    continue
                own = self.clock() - start
                if job.timer is not None:
                    job.timer.add("embed_ms", embedded)
                    job.timer.add("score_ms", searched + own)
                    job.timer.add("queue_ms", max(0.0, self.clock() - job.arrived
                                                  - embedded - searched - own))
                    job.timer.photos_embedded += min(job.photos, len(vecs))
                    job.timer.photos_reused += max(0, len(vecs) - job.photos)
                job.future.set_result(answer)
        if not done[0][0].measured:                 # one key, so the whole batch is
            return
        self._learn(sum(min(job.photos, len(v)) for job, v, _ in done),
                    sum(max(0.0, e + job.displaced) for job, _, e in done),
                    searched if search is not None else None)
        if self.on_batch is not None:
            # Photos embedded now: a session's stored vectors are scored, not embedded.
            fresh = sum(min(job.photos, len(vecs)) for job, vecs, _ in done)
            try:
                self.on_batch(fresh, sum(e for _, _, e in done) + searched)
            except Exception as e:  # noqa: BLE001 - the answers are already given
                self.note(f"[queue] speed not recorded: {type(e).__name__}: {e}")

    def _learn(self, photos: int, embedded: float, searched: float | None,
               alpha: float = 0.3) -> None:
        """Move the estimates toward what this batch took (so throttling shows at once)."""
        if photos:
            self.embed_seconds += alpha * (embedded / photos - self.embed_seconds)
        if searched is not None:
            self.search_seconds += alpha * (searched - self.search_seconds)
