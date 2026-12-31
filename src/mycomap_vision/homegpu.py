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
import itertools
import json
import os
import secrets
import struct
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config

POLL_SECONDS = 25.0        # how long a poll is held open (Cloudflare cuts a request at 100 s)
MAX_POLLS = 4              # each holds one server thread
ALIVE_SECONDS = 3.0        # a worker heard from this recently is between two polls
GRACE_SECONDS = 0.25       # ... and is waited for this long
COOLDOWN = 60.0
MIN_COSINE = 0.999
CHECK_EVERY = 20            # one answer in this many, on average, at random
LOCK_FILE = "gpu-worker-locked-out.json"
MIN_KEY = 32
MAX_BODY = 4 * 1024 * 1024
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
    pixels: np.ndarray
    done: threading.Event = field(default_factory=threading.Event)
    session: str | None = None              # the worker that took it
    arrays: dict | None = None
    error: str | None = None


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
        self._waiting: list[tuple[str, dict]] = []       # open polls: (session, its models)
        self._todo: list[Job] = []
        self._taken: dict[str, Job] = {}
        self._ids = itertools.count(1)
        self._seen: dict[str, tuple[float, dict]] = {}   # session -> (last heard, models)
        self.lock_file, self._draw = lock_file, draw
        self._locked_here = False                        # when the file could not be written
        self._lockouts = 0                               # ends the polls open at each one
        self._passed_at: str | None = None               # the last check that passed (UTC)
        self._used_since = 0                             # worker answers used since then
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
                 "cosine": round(cosine, 6), "last_check_passed": self._passed_at,
                 "answers_used_since": self._used_since}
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

    # --- a worker's calls ---

    def next_job(self, session: str, models: dict[str, str]) -> Job | None:
        """Wait for a job this worker can do. None: nothing came, ask again."""
        with self._cond:
            if self.locked_out():
                raise LockedOut("this key is locked out")
            lockouts = self._lockouts
            if len(self._waiting) >= MAX_POLLS:
                raise OverflowError("too many workers are waiting")
            me = (session, models)
            self._waiting.append(me)
            self._heard(session, models)
            self._cond.notify_all()
            end = self.clock() + self.poll_seconds
            try:
                while True:
                    # A poll open at a lockout ends with it, even if the key is let back in
                    # before the poll would have run out.
                    if self._lockouts != lockouts:
                        raise LockedOut("this key was locked out")
                    for job in self._todo:
                        if job.backbone in models:
                            self._todo.remove(job)
                            job.session = session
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
                    self._heard(session, models)

    def finish(self, job_id: str, session: str, arrays: dict | None, error: str | None) -> bool:
        """A worker's answer. False: nobody waits for it any more."""
        with self._cond:
            job = self._taken.get(job_id)
            if job is None or job.session != session:
                return False
            del self._taken[job_id]
            job.arrays, job.error = arrays, error
            job.done.set()
            return True

    def _heard(self, session: str, models: dict) -> None:
        now = self.clock()
        self._seen[session] = (now, models)
        for old in [s for s, (at, _) in self._seen.items() if now - at > 3600]:
            del self._seen[old]
            self._answers = {k: n for k, n in self._answers.items() if k[0] != old}

    # --- the box's calls ---

    def _ready(self, backbone: str, weights: str) -> bool:
        """Whether a worker with these weights is waiting now, or was a moment ago."""
        def fits(session, models):
            return models.get(backbone) == weights
        if any(fits(*w) for w in self._waiting):
            return True
        now = self.clock()
        if not any(now - at < ALIVE_SECONDS and fits(s, m) for s, (at, m) in self._seen.items()):
            return False
        return self._cond.wait_for(lambda: any(fits(*w) for w in self._waiting), GRACE_SECONDS)

    def ask(self, backbone: str, weights: str, kind: str, pixels: np.ndarray,
            dim: int) -> tuple[Job, dict] | None:
        """A worker's vectors for these pixels, or None: compute them here."""
        with self._cond:
            if (self.clock() < self._rest_until or self.locked_out()
                    or not self._ready(backbone, weights)):
                self.counts["here"] += 1
                return None
            job = Job(f"{next(self._ids)}", backbone, kind, pixels)
            self._todo.append(job)
            self._cond.notify_all()
        limit = 3.0 + 0.7 * len(pixels)                 # well under the box's own time
        if not job.done.wait(limit):
            with self._cond:
                if job in self._todo:
                    self._todo.remove(job)
                self._taken.pop(job.id, None)
            return self._failed(f"no answer in {limit:.1f} s")
        problem = job.error or self._wrong(job, dim)
        if problem:
            return self._failed(problem)
        return job, job.arrays

    @staticmethod
    def _wrong(job: Job, dim: int) -> str | None:
        for name in KINDS[job.kind]:
            a = (job.arrays or {}).get(name)
            if a is None or a.dtype != np.float32 or a.shape != (len(job.pixels), dim):
                return f"{name}: not {len(job.pixels)} float32 vectors of {dim}"
            if not np.isfinite(a).all() or (np.linalg.norm(a, axis=1) == 0).any():
                return f"{name}: not finite, or zero"
        return None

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
            if ok:
                self._passed_at, self._used_since = _utc(), 0
            else:
                self._lock_out(job, worst)
                self._answers.clear()                    # let back in, it is checked at once
                self._lockouts += 1
                self._waiting.clear()                    # not ready for work from this moment
                self._seen.clear()
                self._cond.notify_all()
                self.last_error = f"{job.backbone}: cosine {worst:.4f} with the box's own vector"
        if not ok:
            self.note(f"[gpu-worker] LOCKED OUT until someone runs mv gpu-worker allow: "
                      f"{self.last_error}; {self._used_since} of its answers were used since a "
                      "check last passed")
        return ok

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
                    "last_heard_seconds": (round(now - max(at for at, _ in self._seen.values()))
                                           if self._seen else None),
                    "last_error": self.last_error}

    def wrap(self, model):
        """`model`, asking a worker first; or `model` itself when that can't be done exactly."""
        weights = weights_file(model)
        norm = normalisation(getattr(model, "transform", None))
        if weights is None or norm is None or not callable(getattr(model, "prepare", None)):
            return model
        return WorkerFirst(model, self, file_sha256(weights), norm)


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
            got = self._hub.ask(self.inner.name, self._weights, kind, pixels, self.inner.dim)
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
        self._hub.used += 1
        self._hub._used_since += 1
        self._hub.displaced += len(items) * self._hub._box_seconds.get((self.inner.name, kind), 0.0)
        out = tuple(arrays[n] for n in KINDS[kind])
        return out if len(out) > 1 else out[0]

    def _here(self, kind: str, items):
        start = time.monotonic()
        out = getattr(self.inner, kind)(items)
        self._hub.took_here(self.inner.name, kind, len(items), time.monotonic() - start)
        return out
