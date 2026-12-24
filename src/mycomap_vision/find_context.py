"""What a find would add, for the context panel under a run's answer (Steve, 2026-11-29,
layout B): for the top species and the runner-up, which number DNA-validated MycoMap record
the find would be in its county, state, country and continent (the find page's record
chips); and mycomap.org's collection recommendation, shown to anyone who can see the run
(Steve, 2026-11-30; it was the owner's alone at first).

mycomap.org works both out (`POST /api/vision/find-context`, its Vision key). This module
only asks, server to server, and sends no more than the panel needs: the run's place as
the page already shows it (rounded to 0.1 degree), the two species names, the photo count,
Vision's own top names and chances, and the run owner's mycomap.org id (mycomap.org makes
the recommendation only when it is named). Never a photo, a date, or the id of whoever is
looking.

Off unless MV_FIND_CONTEXT is set. A failure shows no panel; it is never an error for the
person. Answers are kept a few minutes per run, since the numbers change only with
mycomap.org's nightly build.
"""
from __future__ import annotations

import threading
import time
from typing import Callable

from . import config
from .settled import rating_species

ENDPOINT = "/api/vision/find-context"
TIMEOUT = 8.0
KEEP_SECONDS = 600
KEEP_AT_MOST = 2000
TOP_EACH = 3                     # Vision's top names per rank sent for the recommendation

Post = Callable[[dict], "dict | None"]


def enabled() -> bool:
    return (config.setting("MV_FIND_CONTEXT") or "").lower() in {"1", "on", "true", "yes"}


def _species_level(name: str | None) -> bool:
    """A species (or a temporary species code), never a genus: two words or more."""
    return bool(name) and len(str(name).split()) >= 2


def request_body(run: dict, owner_id: str | None) -> dict | None:
    """What mycomap.org is asked for one run, or None when there is nothing to ask: no
    place, no served answer, or photos that are not a fungus."""
    used = run.get("context_used") or {}
    lat, lng = used.get("latitude"), used.get("longitude")
    parts = run.get("models") or []
    if lat is None or lng is None or not parts:
        return None
    result = parts[0].get("result") or {}
    gate = (result.get("gate") or {}).get("verdict")
    if gate == "not_fungus":
        return None
    ranks = result.get("ranks") or {}
    species = [c for c in ranks.get("species") or [] if isinstance(c, dict)]
    names = [str(c["name"]) for c in species if _species_level(c.get("name"))][:2]

    def tops(rank: str) -> list[dict]:
        out = []
        for c in (ranks.get(rank) or [])[:TOP_EACH]:
            if isinstance(c, dict) and c.get("name"):
                score = c.get("confidence")
                out.append({"name": str(c["name"]), "rank": rank,
                            **({"score": float(score)} if score is not None else {})})
        return out
    answer = result.get("answer") or {}
    # A website run's result carries no `answer`, so this is what tells mycomap.org which
    # species the find counts as; null says none does.
    counts_as = rating_species({**result, "photos": run.get("photos") or result.get("photos")})
    body = {
        "latitude": round(float(lat), 1), "longitude": round(float(lng), 1),
        "names": names,
        "photoCount": max(0, min(50, int(run.get("photos") or result.get("photos") or 0))),
        "vision": {"visionTop": tops("species") + tops("genus"),
                   "answerRank": answer.get("rank") if answer.get("rank") in
                   {"species", "genus", "family"} else None,
                   "answerName": answer.get("name"),
                   "ratingSpecies": counts_as["name"] if counts_as else None,
                   "gateVerdict": gate if gate in {"fungus", "unsure"} else None},
    }
    if owner_id:
        body["org_user_id"] = str(owner_id)
    return body


def org_poster(base_url: str, key: str, timeout: float = TIMEOUT) -> Post:
    """POSTs one body to mycomap.org; its JSON answer, or None for anything but a 200."""
    import requests
    url = base_url.rstrip("/") + ENDPOINT
    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {key}", "User-Agent": config.USER_AGENT})

    def post(body: dict) -> dict | None:
        r = session.post(url, json=body, timeout=timeout)
        if r.status_code != 200:
            return None
        got = r.json()
        return got if isinstance(got, dict) else None
    return post


def shown(answer: dict) -> dict:
    """The panel's part of mycomap.org's answer: records with at least one number, and the
    recommendation as it came."""
    records = []
    for r in answer.get("records") or []:
        if not isinstance(r, dict) or not r.get("taxon"):
            continue
        levels = {k: r.get(k) for k in ("county", "state", "country", "continent")
                  if isinstance(r.get(k), dict) and r[k].get("rank")}
        if levels:
            records.append({"taxon": r["taxon"], **{k: levels.get(k) for k in
                                                    ("county", "state", "country", "continent")}})
    imp = answer.get("importance")
    return {"records": records, "importance": imp if isinstance(imp, dict) else None}


class FindContext:
    def __init__(self, post: Post, note: Callable[[str], None] = print,
                 clock: Callable[[], float] = time.monotonic):
        self.post, self.note, self.clock = post, note, clock
        self.kept: dict[str, tuple[float, dict]] = {}
        self.lock = threading.Lock()

    @classmethod
    def from_settings(cls, note=print) -> "FindContext | None":
        """On when MV_FIND_CONTEXT is set and mycomap.org's address and key are."""
        if not enabled():
            return None
        from .permissions import org_key
        base_url, key = config.setting("MV_ORG_BASE_URL"), org_key()
        if not base_url or not key:
            note("[find-context] MV_FIND_CONTEXT is on but MV_ORG_BASE_URL / "
                 "MV_ORG_VISION_KEY(_FILE) are not set: off")
            return None
        return cls(org_poster(base_url, key), note=note)

    def for_run(self, rid: str, run: dict) -> dict | None:
        """The panel for one run, the same for everyone who looks; None when there is
        nothing to show or mycomap.org could not answer."""
        body = request_body(run, (run.get("owner") or {}).get("id"))
        if body is None:
            return None
        key = rid
        now = self.clock()
        with self.lock:
            hit = self.kept.get(key)
            if hit and now - hit[0] < KEEP_SECONDS:
                return hit[1]
        try:
            answer = self.post(body)
        except Exception as e:  # noqa: BLE001 - no panel, never an error for the person
            self.note(f"[find-context] ask failed: {type(e).__name__}")
            return None
        if answer is None:
            return None
        got = shown(answer)
        with self.lock:
            if len(self.kept) >= KEEP_AT_MOST:
                for k in sorted(self.kept, key=lambda k: self.kept[k][0])[:KEEP_AT_MOST // 4]:
                    del self.kept[k]
            self.kept[key] = (now, got)
        return got

    def recommendation(self, rid: str, run: dict) -> dict:
        """The run's collection recommendation for the Check a list page, or why there is none:
        {"status": "ready", "importance": ...}, or "not_fungus", "no_place", "no_owner" (a run
        nobody signed in made, which mycomap.org rates for no one) or "unavailable"."""
        parts = run.get("models") or []
        gate = ((parts[0].get("result") or {}).get("gate") or {}) if parts else {}
        if gate.get("verdict") == "not_fungus":
            return {"status": "not_fungus"}
        used = run.get("context_used") or {}
        if used.get("latitude") is None or used.get("longitude") is None:
            return {"status": "no_place"}
        if not (run.get("owner") or {}).get("id"):
            return {"status": "no_owner"}
        got = self.for_run(rid, run)
        if got is None or got["importance"] is None:
            return {"status": "unavailable"}
        return {"status": "ready", "importance": got["importance"]}
