"""The public API, v1 (docs/api.md): credentials, refusals, and the answers built for it.

Every /api/v1/ path is answered only with a credential (`Authenticator`); the website's
cookie sign-in doesn't apply there (signin.needs_session). A refusal is
`{"code", "detail"}` with its status, plus `Retry-After` when trying again later can work.

Credentials (docs/api.md §1, §6):
- mycomap.org's own server key (VISION_API_KEY on .org, MV_ORG_VISION_KEY here), for
  server-to-server reads such as the taxon counts;
- app tokens `mvt.<body>.<sig>` that mycomap.org mints for a signed-in member, signed with
  the sign-in bridge's Ed25519 key and checked here offline (`AppTokens`);
- developer tokens `vision_…` from the .org key manager, checked through .org's
  service-key introspection and cached (`Introspector`).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Callable

from fastapi.responses import JSONResponse

from .settled import GENUS_AT, OLDER_APP_GENUS_AT, SETTLED_RANKS, rating_species, settled
from .settled import rule as confident_rule

PREFIX = "/api/v1/"
RANK_KEYS = {"species": "species", "genus": "genera", "family": "families"}
APP_TOKEN_PREFIX = "mvt."
KEY_PREFIX = "vision_"
CLOCK_SKEW_SECONDS = 30
# The mobile app sends this (any value; "2" today) once a build rates finds on `rating_species`.
# An app token without it is an older build, answered on the older line (mark_confident).
ANSWER_RULE_HEADER = "x-vision-answer-rule"


def is_v1(path: str) -> bool:
    return path.startswith(PREFIX) or path == PREFIX.rstrip("/")


class V1Error(Exception):
    """A refusal, as docs/api.md §5 lists them."""

    def __init__(self, status: int, code: str, detail: str,
                 retry_after: int | None = None, **extra):
        super().__init__(detail)
        self.status, self.code, self.detail = status, code, detail
        self.retry_after, self.extra = retry_after, extra

    def response(self) -> JSONResponse:
        body = {"code": self.code, "detail": self.detail, **self.extra}
        headers = {"Cache-Control": "no-store"}
        if self.retry_after is not None:
            body["retry_after_seconds"] = self.retry_after
            headers["Retry-After"] = str(self.retry_after)
        return JSONResponse(body, status_code=self.status, headers=headers)


@dataclass(frozen=True)
class Credential:
    kind: str                       # "server" (mycomap.org) | "app" (mvt.) | "key" (vision_)
    subject: str | None = None      # whose quota: .org's opaque member id; None for the server
    key_id: str | None = None       # a developer token's id on .org
    plan: str | None = None
    limit: dict | None = field(default=None, hash=False, compare=False)
    limit_source: str | None = None
    # The member's real mycomap.org id: the app token's claim "uid", and no other credential
    # has it. Whose linked iNat account asks for iNat's suggestions (inat_suggest.py); a
    # developer token sends its `key_id` instead. Quotas stay keyed on `subject`.
    uid: str | None = field(default=None, hash=False, compare=False)
    # An app build from before the 2026-12-22 bars (no ANSWER_RULE_HEADER): never set for the
    # server key or a developer token.
    older_app: bool = field(default=False, hash=False, compare=False)

    @property
    def interactive(self) -> bool:
        """Ahead in the queue (Steve, 2026-10-11): the app's calls, not developer ones."""
        return self.kind in ("app", "server")

    @property
    def rate_key(self) -> str:
        """Whose short-window limit: a key with its own override counts alone; otherwise
        the member's pool (Steve, 2026-10-11)."""
        if self.kind == "key" and (self.limit_source == "override" or not self.subject):
            return f"key:{self.key_id}"
        return f"sub:{self.subject}" if self.subject else self.kind


def bearer(headers) -> str | None:
    """The token from `Authorization: Bearer …` (or `X-API-Key`), else None."""
    auth = headers.get("authorization") or ""
    scheme, _, token = auth.partition(" ")
    if scheme.lower() == "bearer" and token.strip():
        return token.strip()
    key = (headers.get("x-api-key") or "").strip()
    return key or None


def same_secret(given: str, expected: str) -> bool:
    """Constant-time, whatever the lengths (both are hashed first)."""
    return hmac.compare_digest(hashlib.sha256(given.encode()).digest(),
                               hashlib.sha256(expected.encode()).digest())


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def limit_of(source: dict) -> dict | None:
    """The monthly limit a token or an introspection answer gives: {"monthly": n}, or
    {"monthly": None} for unlimited (an explicit null, e.g. staff), or None when it gives
    none at all (quotas.py then applies its default)."""
    if "limit" not in source:
        return None
    limit = source["limit"]
    if limit is None:
        return {"monthly": None}
    if isinstance(limit, bool):
        return None
    if isinstance(limit, int):
        return {"monthly": limit}
    if isinstance(limit, dict) and "monthly" in limit:
        m = limit["monthly"]
        return {**limit, "monthly": m if m is None or (isinstance(m, int)
                                                        and not isinstance(m, bool)) else 0}
    return None


class AppTokens:
    """App tokens: `mvt.<base64url body>.<base64url Ed25519 signature over the body>`, made
    by mycomap.org with the sign-in bridge's key (docs/api.md §6.3). Only a body with
    typ "vision-api" and this site as its exact audience is accepted, so a bridge sign-in
    token (no typ) never works here; these carry no nonce, so they never finish a
    sign-in (signin.verify_token requires one)."""

    def __init__(self, public_key, audience: str | None,
                 clock: Callable[[], float] = time.time):
        self.public_key, self.audience, self.clock = public_key, audience, clock

    def check(self, token: str) -> Credential:
        from cryptography.exceptions import InvalidSignature
        refused = V1Error(401, "invalid_token", "This app token isn't one Vision accepts.")
        if not (self.public_key and self.audience):
            raise V1Error(401, "invalid_token", "App tokens aren't accepted on this server.")
        parts = token[len(APP_TOKEN_PREFIX):].split(".")
        if len(parts) != 2 or not all(parts):
            raise refused
        body, sig = parts
        try:
            self.public_key.verify(_unb64(sig), body.encode("ascii"))
            claims = json.loads(_unb64(body))
        except (InvalidSignature, ValueError, UnicodeError):
            raise refused
        if (not isinstance(claims, dict) or claims.get("v") != 1
                or claims.get("typ") != "vision-api" or claims.get("aud") != self.audience
                or not isinstance(claims.get("sub"), str) or not claims["sub"]
                or not isinstance(claims.get("exp"), (int, float))
                or not isinstance(claims.get("iat", 0), (int, float))):
            raise refused
        now = self.clock()
        if (claims["exp"] < now - CLOCK_SKEW_SECONDS
                or claims.get("iat", 0) > now + CLOCK_SKEW_SECONDS):
            raise V1Error(401, "token_expired", "The app token has expired; get a new one.")
        uid = claims.get("uid")
        return Credential("app", subject=claims["sub"], plan=claims.get("plan"),
                          limit=limit_of(claims), limit_source="plan",
                          uid=uid if isinstance(uid, str) and uid else None)


class Introspector:
    """Developer tokens (`vision_…`), checked through mycomap.org's
    POST /api/service-keys/introspect and cached: an answer that the token is active for
    `positive_ttl` seconds, that it isn't for `negative_ttl`. When .org can't be reached,
    a token answered active within `stale_ttl` keeps that answer; any other gets
    503 auth_unavailable, never 401 (a good token isn't reported as bad).

    `ask(token) -> dict` makes the call (tests pass a fake). The cache is keyed by the
    token's SHA-256; the token itself is never kept."""

    def __init__(self, ask: Callable[[str], dict] | None, positive_ttl: float = 60,
                 negative_ttl: float = 10, stale_ttl: float = 600,
                 clock: Callable[[], float] = time.monotonic, note=print):
        self.ask, self.clock, self.note = ask, clock, note
        self.positive_ttl, self.negative_ttl = positive_ttl, negative_ttl
        self.stale_ttl = stale_ttl
        self._cache: dict[bytes, tuple[float, dict]] = {}
        self._lock = threading.Lock()

    def check(self, token: str) -> Credential:
        if self.ask is None:
            raise V1Error(401, "invalid_token", "Developer tokens aren't accepted on this server.")
        h = hashlib.sha256(token.encode()).digest()
        now = self.clock()
        with self._lock:
            cached = self._cache.get(h)
        if cached:
            at, answer = cached
            if now - at < (self.positive_ttl if answer.get("active") else self.negative_ttl):
                return self._credential(answer)
        try:
            answer = self.ask(token)
            if not isinstance(answer, dict) or not isinstance(answer.get("active"), bool):
                raise ValueError("malformed introspection answer")
        except Exception as e:  # noqa: BLE001 - .org down, slow or odd: fall back below
            self.note(f"[v1] introspection failed: {type(e).__name__}: {e}")
            if cached and cached[1].get("active") and now - cached[0] < self.stale_ttl:
                return self._credential(cached[1])
            raise V1Error(503, "auth_unavailable", "Vision couldn't check this token with "
                          "mycomap.org; try again shortly.", retry_after=30)
        with self._lock:
            self._cache[h] = (now, answer)
            if len(self._cache) > 10_000:
                for k in [k for k, (t, _) in self._cache.items() if now - t > self.stale_ttl]:
                    del self._cache[k]
        return self._credential(answer)

    @staticmethod
    def _credential(answer: dict) -> Credential:
        if not answer.get("active"):
            reason = str(answer.get("reason") or "unknown")
            if reason == "unknown":
                raise V1Error(401, "invalid_token", "This token isn't one Vision accepts.")
            raise V1Error(403, "key_inactive", f"This token is {reason.replace('_', ' ')}.",
                          reason=reason)
        if answer.get("service") != "vision":
            raise V1Error(403, "key_inactive", "This token is for another service.",
                          reason="wrong_service")
        return Credential("key", subject=answer.get("subject") or None,
                          key_id=str(answer.get("keyId")), plan=answer.get("plan"),
                          limit=limit_of(answer), limit_source=answer.get("limit_source") or "plan")


def org_introspection(base_url: str, secret: str, timeout: float = 5.0) -> Callable[[str], dict]:
    """The real `Introspector.ask`: mycomap.org's service-key introspection."""
    import requests
    url = base_url.rstrip("/") + "/api/service-keys/introspect"
    session = requests.Session()

    def ask(token: str) -> dict:
        r = session.post(url, json={"key": token}, timeout=timeout,
                         headers={"Authorization": f"Bearer {secret}"})
        r.raise_for_status()
        return r.json()
    return ask


class Authenticator:
    # Shorter keys are treated as not configured (as .org does for VISION_API_KEY).
    MIN_KEY_LENGTH = 32

    def __init__(self, server_key: str | None, app_tokens: AppTokens | None = None,
                 introspector: Introspector | None = None):
        self.server_key = (server_key if server_key and len(server_key) >= self.MIN_KEY_LENGTH
                           else None)
        self.app_tokens, self.introspector = app_tokens, introspector

    def needs_network(self, headers) -> bool:
        """Whether checking this request's token may call mycomap.org (so run it off the
        event loop)."""
        return (bearer(headers) or "").startswith(KEY_PREFIX) and self.introspector is not None

    def check(self, headers) -> Credential:
        token = bearer(headers)
        if not token:
            raise V1Error(401, "invalid_token", "Send Authorization: Bearer <your Vision token>.")
        if token.startswith(APP_TOKEN_PREFIX) and self.app_tokens:
            return replace(self.app_tokens.check(token),
                           older_app=not (headers.get(ANSWER_RULE_HEADER) or "").strip())
        if token.startswith(KEY_PREFIX) and self.introspector:
            return self.introspector.check(token)
        if self.server_key and same_secret(token, self.server_key):
            return Credential("server")
        raise V1Error(401, "invalid_token", "This token isn't one Vision accepts.")


class PhotoWindow:
    """At most `limit` photos per key in any sliding `window` seconds (docs/api.md §6.4:
    the box's cost is per photo, while quota counts identifications)."""

    def __init__(self, limit: int, window: float = 60.0,
                 clock: Callable[[], float] = time.monotonic):
        self.limit, self.window, self.clock = limit, window, clock
        self.hits: dict[str, deque] = {}
        self.lock = threading.Lock()

    def take(self, key: str, photos: int) -> float:
        """0 if allowed (and counted), else seconds until these photos would fit."""
        if photos > self.limit:
            return self.window
        with self.lock:
            now = self.clock()
            q = self.hits.setdefault(key, deque())
            while q and q[0][0] <= now - self.window:
                q.popleft()
            free = self.limit - sum(n for _, n in q)
            if photos > free:
                for t, n in q:                      # wait for the oldest to leave the window
                    free += n
                    if free >= photos:
                        return max(t + self.window - now, 0.001)
            q.append((now, photos))
            if len(self.hits) > 10_000:
                for k in [k for k, v in self.hits.items() if not v]:
                    del self.hits[k]
            return 0.0


# Steve's answer-headline rule (settled.py; docs/api.md §4): species at 0.85, genus at 0.80
# (2026-12-22), family at 0.70 (2026-10-11).
CONFIDENT_AT = GENUS_AT    # the genus line; kept in GET /api/v1/models for compatibility
CONFIDENT_RANKS = SETTLED_RANKS     # coarse to fine
GENUS_SETTLED_HINT = "The genus looks settled"      # how identify.improvement_hints starts it


def mark_confident(result: dict, older_app: bool = False) -> dict:
    """Adds `confident` to every candidate, the top-level `answer` and `rating_species`
    (settled.rating_species: for ratings, never shown as the answer) (docs/api.md §4).
    A rank's top name is confident when the find is a fungus by the gate (or the gate
    didn't run) and it is settled (settled.py: each rank's own bar), and never a species far
    from every DNA record of it (its place cue's `far_from_known`).
    `answer` is the finest confident rank. A withheld confidence (None) is never confident, nor is any rank outside
    CONFIDENT_RANKS.

    `older_app` (Credential.older_app): the names from before 2026-12-22, for the app's builds
    that rate a find on the species named here: a species on the `rating_species` line, a
    genus at OLDER_APP_GENUS_AT."""
    gate = result.get("gate")
    fungus = gate is None or gate.get("verdict") == "fungus"
    answer = None
    for rank, cands in (result.get("ranks") or {}).items():
        top_ok = False
        if cands and fungus:
            # A species whose nearest DNA record is far away (placeprior.FAR_KM) is never the
            # answer (Steve, 2026-11-29): a top answer there was right under a third of the time.
            far = rank == "species" and (cands[0].get("place") or {}).get("far_from_known") is True
            chance = cands[0].get("confidence")
            top_ok = settled(rank, chance, result.get("photos")) and not far
            if older_app and rank == "species":
                top_ok = rating_species(result) is not None
            elif older_app and rank == "genus":
                top_ok = chance is not None and chance >= OLDER_APP_GENUS_AT
        for i, c in enumerate(cands):
            c["confident"] = bool(i == 0 and top_ok)
    for rank in CONFIDENT_RANKS:
        cands = (result.get("ranks") or {}).get(rank) or []
        if cands and cands[0]["confident"]:
            answer = {"rank": rank, "name": cands[0]["name"],
                      "confidence": cands[0]["confidence"]}
    result["answer"] = answer
    result["rating_species"] = rating_species(result)
    if older_app and answer and answer["rank"] == "species" and result.get("hints"):
        # Written for the usual bars: it would call the species just named uncertain.
        result["hints"] = [h for h in result["hints"] if not h.startswith(GENUS_SETTLED_HINT)]
    return result


class Timer:
    """The timing block (docs/api.md §4.2), in whole milliseconds."""

    FIELDS = ("queue_ms", "fetch_ms", "decode_ms", "embed_ms", "score_ms")

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self.clock = clock
        self.start = clock()
        self.ms: dict[str, int | None] = {f: 0 for f in self.FIELDS}
        self.ms["fetch_ms"] = None
        self.photos_embedded = self.photos_reused = 0

    def add(self, name: str, seconds: float) -> None:
        self.ms[name] = (self.ms.get(name) or 0) + round(seconds * 1000)

    def block(self) -> dict:
        out = dict(self.ms)
        out["model_ms"] = out["embed_ms"] + out["score_ms"]
        out["total_ms"] = round((self.clock() - self.start) * 1000)
        out["photos_embedded"], out["photos_reused"] = self.photos_embedded, self.photos_reused
        return out

    @staticmethod
    def header(block: dict) -> str:
        """The same figures as a Server-Timing header."""
        names = {"queue_ms": "queue", "fetch_ms": "fetch", "decode_ms": "decode",
                 "embed_ms": "embed", "score_ms": "score", "total_ms": "total"}
        return ", ".join(f"{n};dur={block[k]}" for k, n in names.items()
                         if block.get(k) is not None)


# What the product calls its model (Steve, 2026-10-11): never the backbone underneath.
# Backbone and method ids stay internal (logs, the full /api/health, the website's own pages).
PUBLIC_MODEL_NAME = "MycoMap Vision"
INTERNAL_MARKERS = ("bioclip", "-ft-")      # what no public health string may contain
# Models with a public name of their own beside the default one (Steve, 2026-11-24: v2 is
# the opt-in beta). The website names them the same way (web/src/lib/publicNames.ts,
# NAMED_VERSIONS and BETA_VERSIONS; tests/test_v2_beta_prefixes.py checks the two agree).
V2_BETA = "bioclip-2.5-336-ft-20261122-171257"
NAMED_MODELS = {V2_BETA: "MycoMap Vision v2"}
# A named model is "(beta)" while it is opt-in only, and drops it once it is the site's
# default (MV_SITE_DEFAULT_BACKBONE; Steve, 2026-11-24: "once we move to v2 as default it
# will no longer be beta"). The label follows the setting, never a list of its own.
BETA_MODELS = frozenset({V2_BETA})
BETA_SUFFIX = " (beta)"
OTHER_MODEL_NAME = "MycoMap Vision (another model)"


def named_model(backbone: str | None, site_default: str | None = None) -> str | None:
    """A named model's public name: "MycoMap Vision v2 (beta)" while it is opt-in only,
    "MycoMap Vision v2" while it is the site's default (`site_default`,
    MV_SITE_DEFAULT_BACKBONE); None for a model without a name of its own."""
    name = NAMED_MODELS.get(backbone) if backbone else None
    if name is None:
        return None
    return name + (BETA_SUFFIX if backbone in BETA_MODELS and backbone != site_default else "")


def public_name(backbone: str | None, default: str | None,
                site_default: str | None = None) -> str:
    """What API v1 calls the model that answered: a named model's own name (named_model:
    "(beta)" unless it is `site_default`), whether or not it is the default, so a v2 answer
    never reads like a v1 one ("every answer is associated with a model", Steve,
    2026-11-24); "MycoMap Vision" for the default one otherwise (as always: v1); else
    OTHER_MODEL_NAME: never the default's name for another model."""
    named = named_model(backbone, site_default)
    if named:
        return named
    if backbone is None or backbone == default:
        return PUBLIC_MODEL_NAME
    return OTHER_MODEL_NAME


# The fine-tunes trained on open data only (web/src/lib/publicNames.ts PUBLIC_TRAINED): "-open".
OPEN_MODELS = frozenset({"bioclip-2-336-ft-20261020-173106", "bioclip-2-ft-20261014-003539"})
_VERSIONED = re.compile(r"^(bioclip-2-336|bioclip-2)-ft-\d{8}-\d+$")


def model_label(backbone: str | None, site_default: str | None = None) -> str | None:
    """The model's own public name, the same whichever model is the default, as the website
    names it (web/src/lib/publicNames.ts visionVersion; the shared table in
    web/src/lib/modelLabels.fixture.json keeps the two alike): "MycoMap Vision v1",
    "MycoMap Vision v1-open", "MycoMap Vision v0", "MycoMap Vision v2 (beta)" (named_model).
    None for a model without such a name (a development model, a test model)."""
    named = named_model(backbone, site_default)
    if named:
        return named
    m = _VERSIONED.match(backbone or "")
    if not m:
        return None
    version = "v1" if m[1] == "bioclip-2-336" else "v0"
    return f"{PUBLIC_MODEL_NAME} {version}{'-open' if backbone in OPEN_MODELS else ''}"


def public_model_id(backbone: str | None) -> str | None:
    """What a request names a model by in `model` (Steve, 2026-11-29: "lets make the option
    live"): the version in its public label, "v1" or "v2" ("v0", "v1-open"), never a
    backbone id. None for a model without a public label, which is reached only by leaving
    `model` out (when it is the default)."""
    label = model_label(backbone)
    prefix = PUBLIC_MODEL_NAME + " "
    if not label or not label.startswith(prefix):
        return None
    token = label[len(prefix):]
    if token.endswith(BETA_SUFFIX):
        token = token[: -len(BETA_SUFFIX)]
    return token or None


def public_health(full: dict, served: str | None, backbones,
                  site_default: str | None = None) -> dict:
    """/api/health as anyone may read it: the same figures, with every backbone id (and a
    method after it, "backbone/method") replaced by a public label, and no error or reason
    text (which can name files, hosts or models). `served` is the backbone answering
    identifications ("MycoMap Vision"); any other in `backbones` is "model 2", "model 3",
    ... in name order, or its own public name (named_model: "MycoMap Vision v2 (beta)", or
    "MycoMap Vision v2" while it is `site_default`).
    Keys keep their order, so deploy.sh's read of
    `"preload":{"state":` still works, and the nightly block keeps every field
    nightly_notes reads. Anything left that still looks like an id (INTERNAL_MARKERS)
    reads "internal"."""
    others = sorted({b for b in backbones if b} - {served})
    labels = {**({served: named_model(served, site_default) or PUBLIC_MODEL_NAME}
                 if served else {}),
              **{b: named_model(b, site_default) or f"model {i}"
                 for i, b in enumerate(others, 2)}}
    ids = sorted(labels, key=len, reverse=True)
    pattern = (re.compile("|".join(re.escape(b) + r"(?:/[A-Za-z0-9+._-]+)?" for b in ids))
               if ids else None)

    def text(s: str) -> str:
        s = pattern.sub(lambda m: labels[m.group(0).split("/", 1)[0]], s) if pattern else s
        return "internal" if any(m in s.lower() for m in INTERNAL_MARKERS) else s

    def scrub(v):
        if isinstance(v, dict):
            out: dict = {}
            for k, x in v.items():
                key = base = text(k) if isinstance(k, str) else k
                n = 2
                while key in out:                   # two methods of one model: keep both
                    key, n = f"{base} ({n})", n + 1
                out[key] = scrub(x)
            return out
        if isinstance(v, list):
            return [scrub(x) for x in v]
        return text(v) if isinstance(v, str) else v

    body = json.loads(json.dumps(full, default=str))
    preload = body.get("preload")
    if isinstance(preload, dict) and preload.get("error"):
        preload["error"] = "failed to load; see the server log"
    search = body.get("search")
    if isinstance(search, dict) and search.get("last_error"):
        search["last_error"] = "see the server log"
    for state in (search.get("backbones") or {}).values() if isinstance(search, dict) else ():
        if isinstance(state, dict) and state.get("last_error"):
            state["last_error"] = "see the server log"
    # Several bases served (servedbases.py): no base, file or reason text in public.
    for name in ("fungus_gates", "photo_taggers"):
        for reader in (body.get(name) or {}).values():
            if isinstance(reader, dict):
                reader.pop("base", None)
    if body.get("fungus_gate_errors"):
        body["fungus_gate_errors"] = ["not served; see the server log"] * len(
            body["fungus_gate_errors"])
    for b in list(body.get("refused_backbones") or {}):
        body["refused_backbones"][b] = "not served; see the server log"
    for state in (body.get("embed") or {}).values():
        if isinstance(state, dict):
            state.pop("reason", None)
    for name in ("fungus_gate", "photo_tagger"):
        reader = body.get(name)
        if isinstance(reader, dict):
            reader.pop("base", None)
            if reader.get("error"):
                reader["error"] = "not served; see the server log"
    return scrub(body)


def id_date(stamped: str | None) -> str | None:
    """An id that starts with a stamp ('20261008-012435-…') as that date, '2026-10-08'."""
    m = re.match(r"(\d{4})(\d{2})(\d{2})-", stamped or "")
    return f"{m[1]}-{m[2]}-{m[3]}" if m else None


def public_model(card: dict | None, calibration_id: str | None = None,
                 name: str = PUBLIC_MODEL_NAME, own_card: bool = True,
                 label: str | None = None) -> dict:
    """The `model` block of every v1 answer (docs/api.md §4): a name; `label`, the model's
    own public name ("MycoMap Vision v1", "MycoMap Vision v2 (beta)": model_label), when
    given, so every answer says which model gave it, card or no card (Steve, 2026-11-24);
    the version of the training data behind it and that snapshot's size (modelcard.py); the
    date its confidence was last calibrated. Nothing names a backbone or method. `own_card`
    False (the card describes another model: modelcard.belongs_to): `version` and `data`
    are null, never another model's card."""
    named = {"name": name, **({"label": label} if label is not None else {})}
    if not own_card:
        return {**named, "version": None, "data": None,
                "calibrated_on": id_date((calibration_id or "")[:16] + "-")}
    card = card or {}
    data = card.get("data") or {"snapshot": None, "records": 0, "species": 0, "genera": 0}
    return {**named, "version": card.get("version"),
            "data": {k: data.get(k) for k in ("snapshot", "records", "species", "genera")},
            "calibrated_on": id_date((calibration_id or "")[:16] + "-")}


ANSWER_RANKS = ("species", "genus", "family", "order", "class", "phylum")


LIKELY_RANKS = ("species", "genus", "family")


def likely_coverage(calibration: dict | None) -> dict:
    """{species, genus, family}: how often each rank's likely set held the right name on
    calibration records held back from its fit (likely.stated_coverage: achieved, never the
    target alone), to 2 decimals; null for a rank with no fitted set."""
    from .likely import stated_coverage
    sets = (calibration or {}).get("sets") or {}
    return {rank: (round(float(stated_coverage(sets[rank])), 2) if sets.get(rank) else None)
            for rank in LIKELY_RANKS}


def model_entry(model: dict, reference: dict, calibration: dict | None, *, default: bool,
                model_id: str | None) -> dict:
    """One model in GET /api/v1/models: its public `model` block, `id` (what a request
    sends as `model` to get it: public_model_id; null for a model reached only as the
    default), whether it is the default, its reference set, the ranks it answers, the
    confident rule and how often its likely sets held the right name."""
    return {**model, "id": model_id, "default": default,
            "reference": {k: reference.get(k) for k in ("records", "species", "photos")},
            "ranks": list(ANSWER_RANKS),
            "confident_at": CONFIDENT_AT,
            "confident_rule": confident_rule(),
            "likely_coverage": likely_coverage(calibration)}


def models_doc(model: dict, reference: dict, limits: dict, features: dict,
               calibration: dict | None = None, *, model_id: str | None = None,
               others: list[dict] | None = None) -> dict:
    """GET /api/v1/models (docs/api.md §2): the default model first, by its public name
    (public_model: version, data, calibration date), the reference set it compares with,
    how often its likely sets held the right name (likely_coverage), then every other
    model this credential may name in `model` (`others`, model_entry: the v2 beta while
    MV_API_V1_BACKBONES lets it through), what a request may send, and which parts of the
    API are on here. Never a backbone or method id (Steve, 2026-10-11): a model is named by
    its `id`, "v1" or "v2"."""
    return {"models": [model_entry(model, reference, calibration, default=True,
                                   model_id=model_id), *(others or [])],
            "limits": limits,
            "features": features}


def usage_doc(cred: "Credential", usage: dict | None, mode: str) -> dict:
    """GET /api/v1/usage (docs/api.md §6.4): this credential's use this month, the same
    `usage` block every answer carries, and what kind of pool it counts against.
    `usage` is None when quotas are off or the caller has no pool (mycomap.org's key)."""
    pool = ("none" if cred.kind == "server"
            else "key" if cred.kind == "key" and (cred.limit_source == "override"
                                                  or not cred.subject)
            else "member")
    return {"usage": usage, "quotas": mode, "pool": pool,
            "limit_source": cred.limit_source if cred.kind != "server" else None}


def taxon_counts(rank_counts: dict, *, records: int, model: dict,
                 nightly_version: int | None, generated_at: datetime | None = None) -> dict:
    """GET /api/v1/taxon-counts (docs/api.md §7): DNA-validated reference records per
    name, from the served index's own counts (Identifier.rank_counts), so every number is
    what the live model knows. A record with no name at a rank isn't counted there."""
    out = {"generated_at": (generated_at or datetime.now(timezone.utc))
           .isoformat(timespec="seconds").replace("+00:00", "Z"),
           "model": model,
           "nightly_version": nightly_version,
           "counts_are": "reference_records"}
    totals = {"records": records}
    for rank, key in RANK_KEYS.items():
        counts = {name: int(n) for name, n in sorted((rank_counts.get(rank) or {}).items(),
                                                      key=lambda kv: str(kv[0]))
                  if name and n > 0}
        out[key] = counts
        totals[key] = len(counts)
    out["totals"] = totals
    return out


def etag_of(body: bytes) -> str:
    return '"' + hashlib.sha256(body).hexdigest()[:32] + '"'


def encode(doc: dict) -> bytes:
    return json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
