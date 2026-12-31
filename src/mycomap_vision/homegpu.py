"""Photos turned into vectors on a GPU outside the box (a trusted person's computer), with the
box's own CPU always ready to do it instead. Off unless MV_GPU_WORKER_KEY(_FILE) is set.

On the box a photo costs seconds of CPU per model pass, and the search a few hundredths. So only
the first part moves: the box prepares each photo exactly as before, sends the pixels the model
would see, and gets the vector back. The search, the names and the logs stay here. The not-a-fungus check, the photo-type tags and
the names of other life run here too, but on the vectors, so they read a worker's as well.

    worker (homeworker.py)                      box
    POST /api/gpu-worker/next      ----->       held open until there is work, or 204
                                   <-----       a job: backbone, which vectors, pixels
    POST /api/gpu-worker/result/ID ----->       the vectors

**One trip per find.** Every pass a find's photos will need (each model's, and the not-a-fungus
check's) goes out as one job before the first is read (`Hub.ahead`), each different square once
and losslessly compressed. The passes then pick their vectors up by the exact pixels, model and
kind (`WorkerFirst._run`); one that finds nothing asks for itself, or is made here, as before.
The worker still runs each photo alone, so a photo's vector never depends on its neighbours. A
worker or site from before this goes on with one job per pass.

The worker only makes outgoing HTTPS calls, so its computer opens no port.

**What leaves the box**: the model's input square (336 x 336 px, 8-bit), and nothing else: not
the file, its EXIF, the place, the date, the observation, or who asked. The square is exact:
undoing the preprocessing's normalisation gives back the 8-bit pixels it was made from.

**Nothing here can fail an identification.** No worker waiting, a slow or wrong answer, a lost
connection: the box computes the vector itself, and a failure rests the worker for COOLDOWN
seconds, so one bad connection does not slow every request.

**A worker's vectors are checked, not trusted.** It must hold the same weights file (sha256).
Its first answer for each model and kind of pass, and after that one in `check_every` picked at
random, is also computed here; the box's own is used for that photo. The worker is never told
which. One that differs (cosine below MIN_COSINE) locks its key out: a file in the state folder
says so, so neither the worker's restart nor the site's lets it back, only a person does
(`mv gpu-worker allow`, or a new key). Reference vectors are never made by a worker
(`local`, used by the nightly update).

**Which answers used a worker's vectors is kept**: `worker_photos` in the identification log and
in the early answers (identifylog.py, early_answers.py). It is never in a public answer.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import itertools
import json
import os
import secrets
import struct
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config

POLL_SECONDS = 25.0        # how long a poll is held open (Cloudflare cuts a request at 100 s)
MAX_POLLS = 4              # each holds one server thread
ALIVE_SECONDS = 3.0        # a worker heard from this recently is between two polls
GRACE_SECONDS = 0.25       # ... and is waited for this long
COOLDOWN = 60.0
WAIT_SECONDS = 1.5         # how long a trip may take: this, and WAIT_PER_PHOTO for each photo.
WAIT_PER_PHOTO = 0.5       # Over the internet the slowest normal ones took 0.9 s (1), 2.6 s (5)
MIN_COSINE = 0.999
CHECK_EVERY = 20            # one answer in this many, on average, at random
LOCK_FILE = "gpu-worker-locked-out.json"
MIN_KEY = 32
MAX_BODY = 4 * 1024 * 1024  # what a worker may send
MAX_JOB = MAX_BODY          # and is sent at once: a bigger find goes as several jobs
FIND, WEBP = "find", "webp"  # what a worker says it can do: a whole find in one job, WebP squares
KEPT_TRIPS, KEPT_CHECKS = 200, 50       # what state() reads its figures from
KINDS = {"encode": ("vector",), "encode_with_base": ("vector", "base"), "encode_base": ("base",)}


# --- the wire format: a JSON header, then the arrays' bytes (never pickle) --------------------

def pack(header: dict, arrays: dict[str, np.ndarray] | None = None) -> bytes:
    arrays = {k: np.ascontiguousarray(a) for k, a in (arrays or {}).items()}
    head = json.dumps({**header, "arrays": [[k, a.dtype.str, list(a.shape)]
                                            for k, a in arrays.items()]}).encode()
    return b"".join([struct.pack("<I", len(head)), head, *(a.tobytes() for a in arrays.values())])


def unpack(body: bytes) -> tuple[dict, dict[str, np.ndarray]]:
    if len(body) < 4:
        raise ValueError("too short")
    (n,) = struct.unpack_from("<I", body)
    header = json.loads(body[4:4 + n])
    arrays, at = {}, 4 + n
    for name, dtype, shape in header.pop("arrays"):
        if dtype not in ("|u1", "<f4"):
            raise ValueError(f"unexpected type {dtype!r}")
        if not all(isinstance(s, int) and s >= 0 for s in shape):
            raise ValueError("bad shape")
        dt = np.dtype(dtype)
        size = int(np.prod(shape, dtype=np.int64)) * dt.itemsize
        if at + size > len(body):
            raise ValueError("cut short")
        arrays[name] = np.frombuffer(body, dt, count=size // dt.itemsize, offset=at).reshape(shape)
        at += size
    if at != len(body):
        raise ValueError("trailing bytes")
    return header, arrays


# --- pixels <-> the model's input ------------------------------------------------------------

def normalisation(transform) -> tuple[np.ndarray, np.ndarray] | None:
    """(mean, std) of a preprocessing that ends by normalising, else None."""
    steps = getattr(transform, "transforms", None) or []
    last = steps[-1] if steps else None
    if not (hasattr(last, "mean") and hasattr(last, "std")):
        return None
    return tuple(np.asarray([float(v) for v in x], np.float32).reshape(-1, 1, 1)
                 for x in (last.mean, last.std))


def to_pixels(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """The 8-bit pixels a normalised (n, 3, h, w) input was made from."""
    return np.clip(np.rint((x * std + mean) * 255.0), 0, 255).astype(np.uint8)


def to_input(pixels: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """to_pixels undone, by the preprocessing's own steps (ToTensor, then Normalize)."""
    return (pixels.astype(np.float32) / np.float32(255.0) - mean) / std


def digest(pixels: np.ndarray) -> str:
    """Names one photo's square (3, h, w), exactly."""
    return hashlib.sha256(repr(pixels.shape).encode() + np.ascontiguousarray(pixels).tobytes()
                          ).hexdigest()


def can_webp() -> bool:
    try:
        from PIL import features
        return bool(features.check("webp"))
    except Exception:  # noqa: BLE001 - then squares travel uncompressed
        return False


def squeeze(pixels: np.ndarray, webp: bool) -> np.ndarray:
    """One square as it travels: lossless WebP bytes (1-D), or the pixels themselves (3-D) where
    that can't be done or saves nothing. The worker checks what it unpacks against the digest."""
    if webp and pixels.ndim == 3 and pixels.shape[0] == 3:
        try:
            from PIL import Image
            out = io.BytesIO()
            Image.fromarray(np.ascontiguousarray(pixels.transpose(1, 2, 0))).save(
                out, "WEBP", lossless=True, quality=0, method=0, exact=True)
            if out.tell() < pixels.nbytes:
                return np.frombuffer(out.getvalue(), np.uint8)
        except Exception:  # noqa: BLE001 - the plain pixels always work
            pass
    return pixels


def unsqueeze(sent: np.ndarray, want: str) -> np.ndarray:
    """squeeze undone. ValueError unless it is exactly the square the box named."""
    if sent.dtype != np.uint8 or sent.ndim not in (1, 3):
        raise ValueError(f"not a square: {sent.dtype} {sent.shape}")
    if sent.ndim == 1:
        from PIL import Image
        with Image.open(io.BytesIO(sent.tobytes()), formats=["WEBP"]) as im:
            sent = np.asarray(im.convert("RGB")).transpose(2, 0, 1)
    if digest(sent) != want:
        raise ValueError("a square did not survive the trip")
    return sent


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --- the box's side --------------------------------------------------------------------------

@dataclass
class Job:
    id: str
    backbone: str
    kind: str
    pixels: np.ndarray | None
    done: threading.Event = field(default_factory=threading.Event)
    session: str | None = None              # the worker that took it
    arrays: dict | None = None
    error: str | None = None
    needs: dict[str, str] = field(default_factory=dict)      # model -> weights it must hold
    asks: frozenset = frozenset()                             # and what it must be able to do
    # A whole find's (`FIND`): the squares as they travel, their digests, and the passes, each
    # (model, kind, which squares).
    squares: list[np.ndarray] = field(default_factory=list)
    digests: list[str] = field(default_factory=list)
    passes: list[tuple[str, str, list[int]]] = field(default_factory=list)
    asked_at: float = 0.0                   # Hub.clock: queued, taken by a worker, answered
    taken_at: float = 0.0
    done_at: float = 0.0
    worker_ms: float | None = None          # from having the job to having the answer, it says

    def fits(self, models: dict[str, str], can: frozenset) -> bool:
        return (self.asks <= can and self.backbone in models
                and all(models.get(m) == w for m, w in self.needs.items()))

    def message(self) -> tuple[dict, dict[str, np.ndarray]]:
        """What the worker is sent."""
        if not self.passes:
            return ({"id": self.id, "backbone": self.backbone, "kind": self.kind},
                    {"pixels": self.pixels})
        return ({"id": self.id, "passes": self.passes, "squares": self.digests},
                {f"s{i}": s for i, s in enumerate(self.squares)})

    def sent_bytes(self) -> int:
        return (sum(s.nbytes for s in self.squares) if self.passes else self.pixels.nbytes)


class Ahead:
    """A find's vectors, fetched before its photos are read: only while it is being read."""
    def __init__(self):
        self.found: dict[tuple[str, str, str], Job] = {}     # (model, kind, digest) -> one photo's
        self.prepared: dict[tuple[str, int], object] = {}    # (model, id(image)) -> its input


class LockedOut(RuntimeError):
    """This key's worker failed a check, and nobody has let it back in."""


def lock_path(manifest_path: Path | None = None) -> Path:
    """In state/ on the box (it outlives releases); beside the manifest elsewhere."""
    if config.RELEASE_ROOT:
        return config.RELEASE_ROOT / "state" / LOCK_FILE
    return Path(manifest_path or config.MANIFEST_PATH).parent / LOCK_FILE


def key_id(key: str) -> str:
    """Names a key in the lock file without giving it away."""
    return hashlib.sha256(b"gpu-worker:" + key.encode()).hexdigest()[:16]


def read_lock(path: Path) -> dict | None:
    """What the lock file says; {} when it is there but can't be read (still locked)."""
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
        return found if isinstance(found, dict) else {}
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return {}


class Hub:
    """The jobs waiting for a worker, and what is known about the workers."""

    def __init__(self, key: str, *, check_every: int = CHECK_EVERY, note=print,
                 poll_seconds: float = POLL_SECONDS, clock=time.monotonic,
                 lock_file: Path | None = None, draw=secrets.SystemRandom().random):
        if len(key) < MIN_KEY:
            raise ValueError(f"the GPU worker key needs {MIN_KEY} characters or more")
        self._key, self.check_every, self.note = key, max(1, check_every), note
        self.poll_seconds, self.clock = poll_seconds, clock
        self._cond = threading.Condition()
        self._waiting: list[tuple[str, dict, frozenset]] = []  # open polls: (session, its
                                                               # models, what it can do)
        self._todo: list[Job] = []
        self._taken: dict[str, Job] = {}
        self._ids = itertools.count(1)
        self._seen: dict[str, tuple[float, dict, frozenset]] = {}   # session -> (last heard, ...)
        self._ahead: Ahead | None = None                 # the find being read (gpu_lock held)
        self.lock_file, self._draw = lock_file, draw
        self._locked_here = False                        # when the file could not be written
        self._lockouts = 0                               # ends the polls open at each one
        self._passed_at: str | None = None               # the last check that passed (UTC)
        self._used_since: dict[str, dict] = {}           # session -> its answers used since then
        self._passed: dict[str, str] = {}                # session -> its own last passed check
        self._matches: deque = deque(maxlen=KEPT_CHECKS)
        self._lowest_match: float | None = None          # of the checks that passed
        self._trips: deque = deque(maxlen=KEPT_TRIPS)
        self._answers: dict[tuple[str, str, str], int] = {}
        self._rest_until = 0.0
        self.counts = {"answered": 0, "checked": 0, "failed": 0, "here": 0}
        # Read before and after a photo by whoever holds the model lock:
        self.used = 0                    # passes whose vectors came from a worker (api.embed_one)
        self.displaced = 0.0             # box seconds the workers saved, less the waits for them
        self._box_seconds: dict[tuple[str, str], float] = {}   # (model, pass) -> its own, a photo
        self.last_error: str | None = None

    @classmethod
    def from_settings(cls, note=print, lock_file: Path | None = None) -> "Hub | None":
        key, file = config.setting("MV_GPU_WORKER_KEY"), config.setting("MV_GPU_WORKER_KEY_FILE")
        try:
            if not key and file:
                key = Path(file).read_text(encoding="utf-8").strip()
            if not key:
                return None
            return cls(key, note=note, lock_file=lock_file or lock_path(),
                       check_every=int(config.setting("MV_GPU_WORKER_CHECK") or CHECK_EVERY))
        except (OSError, ValueError) as e:               # the site still starts, on its own CPU
            note(f"[gpu-worker] off: {type(e).__name__}: {e}")
            return None

    def allowed(self, authorization: str) -> bool:
        return hmac.compare_digest(authorization.encode(), f"Bearer {self._key}".encode())

    def locked_out(self) -> bool:
        """Read from the file each time, so removing it lets the worker back in at once. A file
        that can't be read, or names no key, locks every key out."""
        if self._locked_here:
            return True
        found = read_lock(self.lock_file) if self.lock_file else None
        return found is not None and found.get("key", key_id(self._key)) == key_id(self._key)

    def _lock_out(self, job: Job, cosine: float) -> None:
        about = {"key": key_id(self._key), "at": _utc(), "model": job.backbone, "pass": job.kind,
                 "cosine": round(cosine, 6), "session": short(job.session),
                 "session_last_check_passed": self._passed.get(job.session),
                 "last_check_passed": self._passed_at,
                 # Passes whose vectors were used since any session's check last passed:
                 "answers_used_since": self._used_total(),
                 "answers_used_since_from_this_session":
                     self._used_since.get(job.session, {}).get("answers", 0),
                 "answers_used_since_by_session": {short(s): u for s, u in self._used_since.items()}}
        try:
            if self.lock_file is None:
                raise OSError("no lock file")
            self.lock_file.parent.mkdir(parents=True, exist_ok=True)
            part = self.lock_file.with_suffix(".part")
            part.write_text(json.dumps(about, indent=1), encoding="utf-8")
            os.replace(part, self.lock_file)
        except OSError as e:
            self._locked_here = True
            self.note(f"[gpu-worker] lock file not written ({e}): locked out until a restart")

    def _used_total(self) -> int:
        return sum(u["answers"] for u in self._used_since.values())

    # --- a worker's calls ---

    def next_job(self, session: str, models: dict[str, str],
                 can: frozenset = frozenset()) -> Job | None:
        """Wait for a job this worker can do. None: nothing came, ask again."""
        with self._cond:
            if self.locked_out():
                raise LockedOut("this key is locked out")
            lockouts = self._lockouts
            if len(self._waiting) >= MAX_POLLS:
                raise OverflowError("too many workers are waiting")
            me = (session, models, can)
            self._waiting.append(me)
            self._heard(*me)
            self._cond.notify_all()
            end = self.clock() + self.poll_seconds
            try:
                while True:
                    # A poll open at a lockout ends with it, even if the key is let back in
                    # before the poll would have run out.
                    if self._lockouts != lockouts:
                        raise LockedOut("this key was locked out")
                    for job in self._todo:
                        if job.fits(models, can):
                            self._todo.remove(job)
                            job.session, job.taken_at = session, self.clock()
                            self._taken[job.id] = job
                            return job
                    left = end - self.clock()
                    if left <= 0:
                        return None
                    self._cond.wait(left)
            finally:
                if me in self._waiting:
                    self._waiting.remove(me)
                if self._lockouts == lockouts:           # else it is as if never heard from
                    self._heard(*me)

    def finish(self, job_id: str, session: str, arrays: dict | None, error: str | None,
               worker_ms: float | None = None) -> bool:
        """A worker's answer. False: nobody waits for it any more."""
        with self._cond:
            job = self._taken.get(job_id)
            if job is None or job.session != session:
                return False
            del self._taken[job_id]
            job.arrays, job.error = arrays, error
            job.done_at, job.worker_ms = self.clock(), worker_ms
            job.done.set()
            return True

    def _heard(self, session: str, models: dict, can: frozenset) -> None:
        now = self.clock()
        self._seen[session] = (now, models, can)
        for old in [s for s, (at, *_) in self._seen.items() if now - at > 3600]:
            del self._seen[old]
            self._passed.pop(old, None)
            self._answers = {k: n for k, n in self._answers.items() if k[0] != old}

    # --- the box's calls ---

    def _ready(self, job: Job) -> bool:
        """Whether a worker that can do this job is waiting now, or was a moment ago."""
        def fits(session, models, can):
            return job.fits(models, can)
        if any(fits(*w) for w in self._waiting):
            return True
        now = self.clock()
        if not any(now - at < ALIVE_SECONDS and job.fits(m, can)
                   for at, m, can in self._seen.values()):
            return False
        return self._cond.wait_for(lambda: any(fits(*w) for w in self._waiting), GRACE_SECONDS)

    def ask(self, backbone: str, weights: str, kind: str, pixels: np.ndarray,
            dim: int) -> tuple[Job, dict] | None:
        """A worker's vectors for these pixels, or None: compute them here."""
        job = Job(f"{next(self._ids)}", backbone, kind, pixels, needs={backbone: weights})
        if not self._put([job]):
            with self._cond:
                self.counts["here"] += 1
            return None
        problem = self._wait([job], len(pixels)) or self._wrong(job.arrays, "", kind, len(pixels), dim)
        if problem:
            return self._failed(problem)
        self._note_trip([job], len(pixels), 1)
        return job, job.arrays

    def _put(self, jobs: list[Job]) -> bool:
        """Queue these for a worker; False, and nothing queued, when none can take them now."""
        with self._cond:
            if self.clock() < self._rest_until or self.locked_out() or not self._ready(jobs[0]):
                return False
            for job in jobs:
                job.asked_at = self.clock()
                self._todo.append(job)
            self._cond.notify_all()
            return True

    def _wait(self, jobs: list[Job], photos: int) -> str | None:
        """Wait for all of them, or say what went wrong; then none is left waiting."""
        limit = WAIT_SECONDS + WAIT_PER_PHOTO * photos   # well under the box's own time
        end = time.monotonic() + limit
        problem = None
        for job in jobs:
            if not job.done.wait(max(0.0, end - time.monotonic())):
                problem = f"no answer in {limit:.1f} s"
            problem = problem or job.error
            if problem:
                break
        if problem:
            with self._cond:
                for job in jobs:
                    if job in self._todo:
                        self._todo.remove(job)
                    self._taken.pop(job.id, None)
        return problem

    @staticmethod
    def _wrong(arrays: dict | None, prefix: str, kind: str, photos: int, dim: int) -> str | None:
        for name in KINDS[kind]:
            a = (arrays or {}).get(prefix + name)
            if a is None or a.dtype != np.float32 or a.shape != (photos, dim):
                return f"{name}: not {photos} float32 vectors of {dim}"
            if not np.isfinite(a).all() or (np.linalg.norm(a, axis=1) == 0).any():
                return f"{name}: not finite, or zero"
        return None

    # --- a whole find in one trip ---

    @contextmanager
    def ahead(self, wants: list[tuple["WorkerFirst", str]], images: list):
        """While these photos are read: their vectors for every (model, kind) they will need,
        fetched in one trip when a worker can. Never raises; without it the passes ask one by one.
        Inside another, nothing (the find's trip has been made). Call with gpu_lock held."""
        if self._ahead is not None or not wants or not images:
            yield
            return
        self._ahead = Ahead()
        try:
            try:
                self._fetch(self._ahead, wants, images)
            except Exception as e:  # noqa: BLE001 - the passes then go as they always did
                self._ahead.found.clear()
                self.note(f"[gpu-worker] not sent ahead: {type(e).__name__}: {e}")
            yield
        finally:
            self._ahead = None

    def _offer(self, wants) -> tuple[list, frozenset]:
        """The passes a worker that takes whole finds can do, and what it can do; none: ([], ...)."""
        with self._cond:
            if self.clock() < self._rest_until or self.locked_out():
                return [], frozenset()
            now, best = self.clock(), ([], frozenset())
            for _, models, can in [*self._waiting, *(("", m, c) for at, m, c in self._seen.values()
                                                     if now - at < ALIVE_SECONDS)]:
                fit = [(m, k) for m, k in wants if models.get(m.inner.name) == m._weights]
                if FIND in can and len(fit) > len(best[0]):
                    best = (fit, can)
            return best

    def _fetch(self, ahead: Ahead, wants, images) -> None:
        start = time.monotonic()
        wants, can = self._offer(wants)
        if not wants:
            return
        asks = frozenset({FIND, WEBP} & can)
        prepared = time.monotonic()
        per_image = []                                   # each: [(model, kind, digest, pixels)]
        for image in images:
            per_image.append([(m, k, digest(px), px) for m, k in wants
                              for px in (to_pixels(m.prepare(image).numpy()[None], *m._norm)[0],)])
        prepare_s = time.monotonic() - prepared
        packed = time.monotonic()
        jobs, size, sent = [], 0, {}
        for passes in per_image:
            new = {d: px for _, _, d, px in passes}
            for d, px in new.items():
                if d not in sent:
                    sent[d] = squeeze(px, WEBP in asks)
            more = sum(sent[d].nbytes for d in new if not jobs or d not in jobs[-1].digests)
            if not jobs or size + more > MAX_JOB:
                jobs.append(Job(f"{next(self._ids)}", wants[0][0].inner.name, "", None, asks=asks,
                                needs={m.inner.name: m._weights for m, _ in wants},
                                passes=[(m.inner.name, k, []) for m, k in wants]))
                size, more = 0, sum(sent[d].nbytes for d in new)
            job, size = jobs[-1], size + more
            for d in new:
                if d not in job.digests:
                    job.digests.append(d)
                    job.squares.append(sent[d])
            for (_, _, which), (_, _, d, _) in zip(job.passes, passes):
                if job.digests.index(d) not in which:
                    which.append(job.digests.index(d))
        pack_s = time.monotonic() - packed
        try:
            if not self._put(jobs):
                return
            problem = self._wait(jobs, len(images))
            for job in [] if problem else jobs:
                for i, ((model, kind), (_, _, which)) in enumerate(zip(wants, job.passes)):
                    problem = problem or self._wrong(job.arrays, f"{i}.", kind, len(which),
                                                     model.inner.dim)
            if problem:
                self._failed(problem)
                return
            for job in jobs:
                for i, (name, kind, which) in enumerate(job.passes):
                    for row, square in enumerate(which):
                        ahead.found[name, kind, job.digests[square]] = Job(
                            job.id, name, kind, None, session=job.session,
                            arrays={n: job.arrays[f"{i}.{n}"][row:row + 1] for n in KINDS[kind]})
            self._note_trip(jobs, len(images), len(wants), prepare_s, pack_s)
        finally:
            # The box alone would have prepared the photos too (they are not prepared again), and
            # done none of the rest.
            self.displaced -= time.monotonic() - start - prepare_s

    def picked_up(self, backbone: str, kind: str, pixels: np.ndarray) -> tuple[Job, dict] | None:
        """This pass's vectors, when they came ahead: for exactly these pixels."""
        if self._ahead is None or not self._ahead.found or self.locked_out():
            return None
        got = [self._ahead.found.get((backbone, kind, digest(p))) for p in pixels]
        if not got or any(j is None for j in got) or len({j.session for j in got}) > 1:
            return None
        arrays = {n: np.concatenate([j.arrays[n] for j in got]) for n in KINDS[kind]}
        return Job(got[0].id, backbone, kind, pixels, session=got[0].session, arrays=arrays), arrays

    def _note_trip(self, jobs: list[Job], photos: int, passes: int, prepare_s: float = 0.0,
                   pack_s: float = 0.0) -> None:
        """Where one trip's time went. `internet_ms` is from a worker taking the job to its answer
        being here, less the time the worker says it had it."""
        asked, taken = min(j.asked_at for j in jobs), max(j.taken_at for j in jobs)
        slowest = max(jobs, key=lambda j: j.done_at - j.taken_at)
        round_trip = 1000 * (slowest.done_at - slowest.taken_at)
        ms = slowest.worker_ms
        trip = {"at": _utc(), "photos": photos, "passes": passes, "jobs": len(jobs),
                "sent_kb": round(sum(j.sent_bytes() for j in jobs) / 1000),
                "prepare_ms": round(1000 * prepare_s), "pack_ms": round(1000 * pack_s),
                "waiting_ms": round(1000 * (taken - asked)), "round_trip_ms": round(round_trip),
                "worker_ms": None if ms is None else round(ms),
                "internet_ms": None if ms is None else round(max(0.0, round_trip - ms))}
        with self._cond:
            self._trips.append(trip)
        self.note("[gpu-worker] trip: " + ", ".join(f"{k} {v}" for k, v in trip.items() if k != "at"))

    def _failed(self, why: str) -> None:
        with self._cond:
            self._rest_until = self.clock() + COOLDOWN
            self.counts["failed"] += 1
            self.last_error = why[:200]
        self.note(f"[gpu-worker] {self.last_error}; computing here for {COOLDOWN:.0f} s")
        return None

    def due_a_check(self, job: Job) -> bool:
        key = (job.session, job.backbone, job.kind)
        with self._cond:
            n = self._answers[key] = self._answers.get(key, 0) + 1
            self.counts["answered"] += 1
            return n == 1 or self._draw() * self.check_every < 1.0

    def checked(self, job: Job, here: dict[str, np.ndarray]) -> bool:
        """Compare a worker's vectors with the box's own; one that differs is locked out."""
        worst = 1.0
        for name in KINDS[job.kind]:
            a, b = job.arrays[name].astype(np.float64), np.asarray(here[name], np.float64)
            cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
            worst = min(worst, float(cos.min()))
        ok = worst >= MIN_COSINE
        with self._cond:
            self.counts["checked"] += 1
            used = self._used_total()
            if ok:
                self._passed_at, self._used_since = _utc(), {}
                self._passed[job.session] = self._passed_at
                self._lowest_match = min(worst, 1.0 if self._lowest_match is None
                                         else self._lowest_match)
                self._matches.append({"at": self._passed_at, "model": job.backbone,
                                      "pass": job.kind, "cosine": round(worst, 7),
                                      "session": short(job.session)})
            else:
                self._lock_out(job, worst)
                if self._ahead is not None:              # nor the rest of what it sent
                    self._ahead.found.clear()
                self._answers.clear()                    # let back in, it is checked at once
                self._lockouts += 1
                self._waiting.clear()                    # not ready for work from this moment
                self._seen.clear()
                self._cond.notify_all()
                self.last_error = f"{job.backbone}: cosine {worst:.4f} with the box's own vector"
        if not ok:
            self.note(f"[gpu-worker] LOCKED OUT until someone runs mv gpu-worker allow: "
                      f"{self.last_error}; session {short(job.session)}; {used} answers of this "
                      f"key were used since a check last passed, "
                      f"{self._used_since.get(job.session, {}).get('answers', 0)} of them this "
                      "session's")
        else:
            self.note(f"[gpu-worker] check passed: {job.backbone}, {job.kind}, cosine {worst:.7f}, "
                      f"session {short(job.session)}")
        return ok

    def took_theirs(self, job: Job, photos: int) -> None:
        """A worker's vectors were used, unchecked."""
        with self._cond:
            self.used += 1
            now = _utc()
            mine = self._used_since.setdefault(job.session, {"answers": 0, "first": now})
            mine["answers"], mine["last"] = mine["answers"] + 1, now
            self.displaced += photos * self._box_seconds.get((job.backbone, job.kind), 0.0)

    def took_here(self, backbone: str, kind: str, photos: int, seconds: float) -> None:
        """The box made this pass itself: what one costs it."""
        key, each = (backbone, kind), seconds / max(1, photos)
        old = self._box_seconds.get(key, each)
        self._box_seconds[key] = old + 0.3 * (each - old)

    def displaced_seconds(self) -> float:
        """Added to the time a photo took, its change gives what the box alone would have
        taken: the queue plans by that (workqueue.ModelQueue), so it never takes in work at
        the GPU's speed that the box could not finish if the worker went away."""
        return self.displaced

    def state(self) -> dict:
        with self._cond:
            now = self.clock()
            return {"waiting": len(self._waiting), **self.counts,
                    "resting": now < self._rest_until, "locked_out": self.locked_out(),
                    "last_heard_seconds": (round(now - max(at for at, *_ in self._seen.values()))
                                           if self._seen else None),
                    "last_error": self.last_error,
                    "checks_passed": {"lowest_cosine": (None if self._lowest_match is None
                                                        else round(self._lowest_match, 7)),
                                      "last": list(self._matches)},
                    "answers_used_since_a_check": {short(s): dict(u)
                                                   for s, u in self._used_since.items()},
                    "trips": {"count": len(self._trips), "typical": self._typical(),
                              "last": list(self._trips)[-5:]}}

    def _typical(self) -> list[dict]:
        """The kept trips' medians, by how many photos they carried."""
        out = []
        for photos in sorted({t["photos"] for t in self._trips}):
            mine = [t for t in self._trips if t["photos"] == photos]
            row = {"photos": photos, "trips": len(mine)}
            for k in ("sent_kb", "prepare_ms", "pack_ms", "waiting_ms", "round_trip_ms",
                      "worker_ms", "internet_ms"):
                got = [t[k] for t in mine if t[k] is not None]
                row[k] = round(float(np.median(got))) if got else None
            out.append(row)
        return out

    def wrap(self, model):
        """`model`, asking a worker first; or `model` itself when that can't be done exactly."""
        weights = weights_file(model)
        norm = normalisation(getattr(model, "transform", None))
        if weights is None or norm is None or not callable(getattr(model, "prepare", None)):
            return model
        return WorkerFirst(model, self, file_sha256(weights), norm)


def short(session: str | None) -> str:
    """A session as the logs name it; the worker prints the same at its start."""
    return (session or "")[:8]


def weights_file(model) -> Path | None:
    """A fine-tuned model's weights file (models.FinetunedBackbone), else None."""
    meta = getattr(model, "meta", None)
    if not isinstance(meta, dict) or not meta.get("weights"):
        return None
    from .finetune import models_dir
    path = models_dir() / meta["weights"]
    return path if path.is_file() else None


def local(model):
    """The box's own model, for vectors that are kept (the reference set)."""
    return model.inner if isinstance(model, WorkerFirst) else model


class WorkerFirst:
    """A loaded backbone whose passes go to a worker when one is ready. Everything else
    (prepare, dim, base_name, the tower the maps read) is the model's own."""

    def __init__(self, inner, hub: Hub, weights: str, norm: tuple[np.ndarray, np.ndarray]):
        self.inner, self._hub, self._weights, self._norm = inner, hub, weights, norm

    def __getattr__(self, name):
        return getattr(self.__dict__["inner"], name)

    def prepare(self, image):
        ahead = self._hub._ahead
        if ahead is None:
            return self.inner.prepare(image)
        key = (self.inner.name, id(image))               # the find's photos outlive its reading
        if key not in ahead.prepared:
            ahead.prepared[key] = (image, self.inner.prepare(image))
        return ahead.prepared[key][1]

    def encode(self, items):
        return self._run("encode", items)

    def encode_with_base(self, items):
        return self._run("encode_with_base", items)

    def encode_base(self, items):
        return self._run("encode_base", items)

    def _run(self, kind: str, items):
        items = [i if hasattr(i, "numpy") else self.inner.prepare(i) for i in items]
        got = None
        start = time.monotonic()
        if items:
            pixels = to_pixels(np.stack([i.numpy() for i in items]), *self._norm)
            got = (self._hub.picked_up(self.inner.name, kind, pixels)
                   or self._hub.ask(self.inner.name, self._weights, kind, pixels, self.inner.dim))
        waited = time.monotonic() - start
        self._hub.displaced -= waited
        if got is None:
            return self._here(kind, items)
        job, arrays = got
        if self._hub.due_a_check(job):
            here = self._here(kind, items)
            if here is not None:
                names = KINDS[kind]
                self._hub.checked(job, dict(zip(names, here if len(names) > 1 else (here,))))
            return here                                  # the box's own, whatever the check says
        self._hub.took_theirs(job, len(items))
        out = tuple(arrays[n] for n in KINDS[kind])
        return out if len(out) > 1 else out[0]

    def _here(self, kind: str, items):
        start = time.monotonic()
        out = getattr(self.inner, kind)(items)
        self._hub.took_here(self.inner.name, kind, len(items), time.monotonic() - start)
        return out
