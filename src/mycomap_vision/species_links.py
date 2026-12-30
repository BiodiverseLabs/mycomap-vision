"""Where else on MycoMap a species has a page: its habitat map in Atlas, its DNA finds in
DataMine and its original description in Library, as small links beside the species names of
a kept run.

mycomap.org knows which exist (`GET /api/species-links?name=`, public, no key). This module
asks it server to server, because the pages may only read this site (connect-src 'self'), and
sends nothing but the species name: no key, no place, no photo, nothing about the run or
whoever is looking. Only the names a kept run answered with are asked about, so nobody can
use this site to look up others.

On wherever MV_ORG_BASE_URL is set; MV_SPECIES_LINKS=0 turns it off. Links never change an
answer. A species mycomap.org doesn't have, or a failure, shows no links; it is never an error
for the person.
"""
from __future__ import annotations

import threading
import time
from typing import Callable
from urllib.parse import urlsplit

from . import config

ENDPOINT = "/api/species-links"
TIMEOUT = 5.0
KEEP_SECONDS = 6 * 3600
KEEP_AT_MOST = 5000
REST_SECONDS = 60                # after a failure nothing is asked for this long
NAMES = 3                        # the answer shows at most this many species

#: The key of each link, mycomap.org's field for it, and the hosts it may lead to.
SITES = {"atlas": ("atlasUrl", {"atlas.mycomap.org"}),
         "datamine": ("dataMineUrl", {"mycomap.org", "datamine.mycomap.org"}),
         "library": ("libraryUrl", {"library.mycomap.org"})}

Get = Callable[[str], dict]


def names_of(run: dict) -> list[str]:
    """The species names a run's answer can show: the first model's top few. None for photos
    that are not a fungus."""
    parts = run.get("models") or []
    result = (parts[0].get("result") or {}) if parts else {}
    if (result.get("gate") or {}).get("verdict") == "not_fungus":
        return []
    species = (result.get("ranks") or {}).get("species") or []
    names = [str(c["name"]) for c in species[:NAMES] if isinstance(c, dict) and c.get("name")]
    return [n for n in names if len(n.split()) >= 2]


def shown(answer: dict) -> dict[str, str]:
    """The links in mycomap.org's answer: https addresses of MycoMap's own sites only."""
    links = {}
    for key, (field, hosts) in SITES.items():
        url = answer.get(field)
        if not isinstance(url, str):
            continue
        try:
            parts = urlsplit(url)
        except ValueError:
            continue
        if parts.scheme == "https" and parts.netloc in hosts:
            links[key] = url
    return links


def org_getter(base_url: str, timeout: float = TIMEOUT) -> Get:
    """Asks mycomap.org about one name: its JSON answer, {} for a species it doesn't have.
    Anything else raises."""
    import requests
    url = base_url.rstrip("/") + ENDPOINT

    def get(name: str) -> dict:
        r = requests.get(url, params={"name": name}, timeout=timeout, allow_redirects=False,
                         headers={"User-Agent": config.USER_AGENT})
        if r.status_code == 404:
            return {}
        if r.status_code != 200:
            raise RuntimeError(f"status {r.status_code}")
        got = r.json()
        if not isinstance(got, dict):
            raise ValueError("not an object")
        return got
    return get


class SpeciesLinks:
    def __init__(self, get: Get, note: Callable[[str], None] = print,
                 clock: Callable[[], float] = time.monotonic):
        self.get, self.note, self.clock = get, note, clock
        self.kept: dict[str, tuple[float, dict[str, str]]] = {}
        self.resting_until: float | None = None
        self.lock = threading.Lock()

    @classmethod
    def from_settings(cls, note=print) -> "SpeciesLinks | None":
        base_url = config.setting("MV_ORG_BASE_URL")
        if not base_url or config.setting("MV_SPECIES_LINKS") == "0":
            return None
        return cls(org_getter(base_url), note=note)

    def for_run(self, run: dict) -> dict[str, dict[str, str]]:
        """{species name: {site: address}} for the names that have any link."""
        found = {name: self.of(name) for name in names_of(run)}
        return {name: links for name, links in found.items() if links}

    def of(self, name: str) -> dict[str, str]:
        now = self.clock()
        with self.lock:
            hit = self.kept.get(name)
            if hit and now - hit[0] < KEEP_SECONDS:
                return hit[1]
            if self.resting_until is not None and now < self.resting_until:
                return hit[1] if hit else {}
        try:
            links = shown(self.get(name))
        except Exception as e:  # noqa: BLE001 - no links, never an error for the person
            self.note(f"[species-links] ask failed: {type(e).__name__}")
            with self.lock:
                self.resting_until = self.clock() + REST_SECONDS
            return hit[1] if hit else {}
        with self.lock:
            if len(self.kept) >= KEEP_AT_MOST:
                for k in sorted(self.kept, key=lambda k: self.kept[k][0])[:KEEP_AT_MOST // 4]:
                    del self.kept[k]
            self.kept[name] = (now, links)
        return links
