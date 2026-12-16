"""Photos the Identify page sent ahead of "Identify" (Steve, 2026-12-16).

The site sends each photo as soon as it is added, so the model is already done with most of
them when the person has filled in the place and date and presses Identify. Each is kept here
under a random token, for the person who sent it only, with what the model read from it. The
identification then names the tokens instead of sending the photos again.

Nothing is answered, logged or saved until Identify is pressed. Photos live in this process's
memory and nowhere else: `ttl` after they were last used (30 min), at most `per_owner` for one
person and `max_bytes` in all (the oldest go first). A restart or deploy loses them; the page
then sends its photos as before.
"""

from __future__ import annotations

import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable

from .guards import MAX_PHOTOS


class Gone(LookupError):
    """A photo that isn't held for this person: unknown, expired, dropped, or someone else's."""


@dataclass
class Held:
    token: str
    owner: str
    body: bytes
    last: float
    # backbone -> (gate, tagger, gate pass, api.embed_one's parts): read again when any changed.
    read: dict[str, tuple] = field(default_factory=dict)

    def parts(self, ident) -> tuple | None:
        """What `ident`'s model, gate and tagger read from this photo, when they did."""
        kept = self.read.get(ident.backbone)
        if kept is None or any(a is not b for a, b in zip(kept[:3], readers_of(ident))):
            return None
        return kept[3]

    def remember(self, ident, parts: tuple) -> None:
        self.read[ident.backbone] = (*readers_of(ident), parts)


def readers_of(ident) -> tuple:
    return (getattr(ident, "gate", None), getattr(ident, "tagger", None),
            getattr(ident, "gate_pass", None))


class HeldPhotos:
    def __init__(self, ttl: float = 1800.0, per_owner: int = 2 * MAX_PHOTOS,
                 max_bytes: int = 128 * 1024 * 1024, clock: Callable[[], float] = time.monotonic):
        self.ttl, self.per_owner, self.max_bytes, self.clock = ttl, per_owner, max_bytes, clock
        self._held: OrderedDict[str, Held] = OrderedDict()       # least recently used first
        self._lock = threading.Lock()

    def add(self, owner: str, body: bytes) -> Held:
        held = Held(secrets.token_urlsafe(18), owner, body, self.clock())
        with self._lock:
            self._expire()
            mine = [t for t, h in self._held.items() if h.owner == owner]
            for token in mine[:max(0, len(mine) + 1 - self.per_owner)]:
                del self._held[token]
            self._held[held.token] = held
            while len(self._held) > 1 and self._bytes() > self.max_bytes:
                self._held.popitem(last=False)
        return held

    def get(self, owner: str, tokens: list[str]) -> list[Held]:
        """The photos, in the order asked, or Gone when any one of them isn't held."""
        with self._lock:
            self._expire()
            found = [self._held.get(t) for t in tokens]
            if any(h is None or h.owner != owner for h in found):
                raise Gone("not held")
            for h in found:
                h.last = self.clock()
                self._held.move_to_end(h.token)
            return found

    def drop(self, owner: str, token: str) -> None:
        with self._lock:
            h = self._held.get(token)
            if h is not None and h.owner == owner:
                del self._held[token]

    def _bytes(self) -> int:
        return sum(len(h.body) for h in self._held.values())

    def _expire(self) -> None:
        old = self.clock() - self.ttl
        for token in [t for t, h in self._held.items() if h.last <= old]:
            del self._held[token]
