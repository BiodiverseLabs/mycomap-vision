"""mycomap.org's synonym list, kept as a pinned snapshot for the "mycomap" scoring column
(name_equiv.Synonymy; Steve, 2026-12-09: scoring only, never labels or releases).

`mv fetch-synonymy` reads GET <.org>/api/species/synonymy (public, no key) once, with
config.USER_AGENT and a timeout, and writes the answer with the time it was fetched
(`fetchedAt`) and where from (`url`) into one file, atomically. A report that scores with
it cites the file's sha256, generatedAt and fetchedAt (Synonymy.cite).

The snapshot held is kept, and the reason said, when the read fails, the answer is not JSON
or not the export's shape, or it lists fewer than half the names of the held one (a broken
or partial export must not quietly shrink the column). Nothing here ever raises for .org.

Where: <release root>/state/mycomap-synonymy.json on the box, beside the other state files
(the name-change cursor, the Human Feedback queue); on a laptop beside the manifest.
Read-only toward mycomap.org.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import requests

from . import config

FILE = "mycomap-synonymy.json"
ENDPOINT = "/api/species/synonymy"
TIMEOUT = 30.0


def default_path(manifest_path: Path | None = None) -> Path:
    """state/mycomap-synonymy.json on the box; beside the manifest elsewhere."""
    if config.RELEASE_ROOT:
        return config.RELEASE_ROOT / "state" / FILE
    return Path(manifest_path or config.MANIFEST_PATH).parent / FILE


def url(base_url: str | None = None) -> str:
    from .feedback_org import ORG_SITE
    return (base_url or config.setting("MV_ORG_BASE_URL") or ORG_SITE).rstrip("/") + ENDPOINT


def problem(body) -> str | None:
    """Why an answer is not a usable export, or None."""
    if not isinstance(body, dict) or not isinstance(body.get("names"), list):
        return "not the synonymy export (no names list)"
    if not body["names"]:
        return "the export lists no names"
    for e in body["names"]:
        if (not isinstance(e, dict) or not isinstance(e.get("earlierName"), str)
                or not isinstance(e.get("currentNames"), list)):
            return "an entry without earlierName and currentNames"
    return None


def held_names(path: Path) -> list | None:
    """The held snapshot's names list; None when there is none (or it is unreadable)."""
    try:
        body = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return None if problem(body) else body["names"]


def held_count(path: Path) -> int | None:
    """How many names the held snapshot lists; None when there is none (or it is unreadable)."""
    names = held_names(path)
    return None if names is None else len(names)


def fetch(path: Path | None = None, base_url: str | None = None, http=None,
          timeout: float = TIMEOUT, now: datetime | None = None) -> dict:
    """Fetch the export into `path` (default_path). {"kept": "new" | "same" | "held" |
    "none", "path", "url", "names", "held_names", "reason"?}: "same" leaves the held snapshot
    untouched because .org lists the same names (so its sha256, which reports cite, changes
    only when the list does), "held" keeps the earlier snapshot, "none" means there is none
    yet. `http`: a requests.Session or a fake with .get."""
    path = Path(path or default_path())
    where = url(base_url)
    held_list = held_names(path)
    held = None if held_list is None else len(held_list)
    out = {"path": str(path), "url": where, "held_names": held}

    def keep(reason: str) -> dict:
        return {**out, "kept": "held" if held is not None else "none", "reason": reason,
                "names": held}

    try:
        r = (http or requests).get(where, headers={"User-Agent": config.USER_AGENT,
                                                   "Accept": "application/json"},
                                   timeout=timeout)
    except requests.RequestException as e:
        return keep(f"read failed: {type(e).__name__}: {e}"[:300])
    if r.status_code != 200:
        return keep(f"mycomap.org answered HTTP {r.status_code}")
    try:
        body = json.loads(r.content.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return keep("the answer is not JSON")
    why = problem(body)
    if why:
        return keep(why)
    n = len(body["names"])
    if held is not None and n < held / 2:
        return keep(f"the answer lists {n:,} names, under half the {held:,} held")
    if held_list is not None and body["names"] == held_list:
        return {**out, "kept": "same", "names": n, "generatedAt": body.get("generatedAt")}
    fetched = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds").replace(
        "+00:00", "Z")
    doc = {"fetchedAt": fetched, "url": where, **{k: v for k, v in body.items()
                                                  if k not in ("fetchedAt", "url")}}
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes(json.dumps(doc, ensure_ascii=False, indent=1).encode("utf-8"))
        os.replace(tmp, path)
    except OSError as e:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return keep(f"could not write {path.name}: {e}"[:300])
    return {**out, "kept": "new", "names": n, "generatedAt": body.get("generatedAt"),
            "fetchedAt": fetched}


DEFAULT_EVERY_HOURS = 6.0


def schedule_hours(setting: float | None, base_url: str | None, release_root) -> float | None:
    """How often the served API fetches the list (`MV_SYNONYMY_FETCH_HOURS`, default 6), or
    None: only on a box (a release root, so the file lands in its state/) with mycomap.org's
    address set, so a test or a laptop never asks .org; 0 or less turns it off."""
    hours = DEFAULT_EVERY_HOURS if setting is None else float(setting)
    if hours <= 0 or not base_url or not release_root:
        return None
    return hours


def summary(result: dict) -> str:
    """One log line for a scheduled fetch."""
    kept, names = result.get("kept"), result.get("names")
    if kept == "new":
        return f"new snapshot, {names:,} names (generated {result.get('generatedAt')})"
    if kept == "same":
        return f"unchanged, {names:,} names"
    return f"kept {'the held snapshot' if kept == 'held' else 'nothing'}: {result.get('reason')}"
