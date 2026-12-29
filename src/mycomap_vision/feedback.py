"""Human Feedback: a review queue of the places where Vision and our reference data disagree,
for mycomap.org's admins, project leaders and contributors to clean up (Steve, 2026-10-18).

Most of the work is cleanup: one name written three ways, a group label, a retired name, a
record whose own DNA says something else, a photo of a field slip. Each queue item says which
RULE picked it (never "the model got this wrong" on its own: the outside review of 2026-10-18,
model disagreement alone is no reason to change a label), what a reviewer needs to see, and the
decisions it allows. A decision is stored here with who made it; where it takes effect is part
of the decision:

    org       a name update on mycomap.org (its Name Update / Validate Records flows; the page
              links there in a new tab) and, through .org, on the legacy .com site
    vision    applied by Vision itself (a photo left out of the reference, a twin counted once)
    note      recorded only (a look-alike pair, a hard but valid example)

Fairness (the paper coordinator, 2026-10-18): a fix found here applies to every record of the
name or rule, not only where Vision missed, so name-level items carry every record of the
name; and model-flagged queues are mixed with a seeded blind sample of finds Vision got right,
shown the same way, so the error rate reviewers find is measured, not assumed.

The queue lives in a SQLite file kept across releases (<release root>/state/, like the usage
counts). `mv feedback seed <tsv>` loads the review lists (the v1 miss review's
review_queue_seed.tsv and crosswalk_candidates.tsv); a seed never duplicates an item.
"""

from __future__ import annotations

import csv
import json
import random
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import research_public, writing_split


@dataclass(frozen=True)
class Option:
    code: str
    label: str
    applies: str               # org | vision | note
    needs_value: bool = False  # e.g. the name to rename to
    # Options shown under one heading on the page (e.g. "Duplicate observation" > "Use iNat",
    # "Use MO"): the heading, the option's short name there, and a line on what it does.
    # `label` stays the whole decision, for the history and the change list.
    group: str | None = None
    short: str | None = None
    hint: str | None = None


@dataclass(frozen=True)
class ItemType:
    code: str
    title: str
    about: str                 # one paragraph shown above the queue
    shows: tuple[str, ...]     # what a reviewer sees on each item
    options: tuple[Option, ...]
    model_flagged: bool = False
    granularity: str = "record"


KEEP = Option("keep", "Keep as it is", "note")
RENAME = Option("rename", "Rename the record(s) to…", "org", needs_value=True)
# A name item whose rename mycomap.org has already made (Steve, 2026-11-18: the Lanmaoa
# pallidorosea item was seeded before .org renamed its 71 records). Offered only while no
# record Vision serves still carries the old name (feedback_org.already_done; the API refuses
# it otherwise); recorded only, so it sends nothing and opens no Name Update. The code is
# kept for good once decisions use it.
DONE_AT_SOURCE = Option("done_at_source", "Already done on mycomap.org", "note",
                        hint="No record uses the old name now; nothing is sent")
SEE = ("photos", "label now on mycomap.org", "Vision's top 5", "sequences with BLAST",
       "the rule that picked it")

TYPES: dict[str, ItemType] = {t.code: t for t in (
    ItemType("name_writing_split", "One name, several writings",
             "The same taxon is written more than one way (var. / subsp. / ssp., IN7 / IN07, "
             "hyphens). Vision counts them as one name already; the records should still use "
             "one writing.",
             ("every writing with its record count", "the proposed writing"),
             (Option("use_writing", "Use this writing for all", "org", needs_value=True),
              Option("different", "These are different taxa", "note"), DONE_AT_SOURCE),
             granularity="name group"),
    ItemType("group_label", "Group or complex labels",
             "A label like 'Laccaria laccata group' names no single species, so no answer can "
             "be right. Rename it at source to a species or a provisional code.",
             ("records under the label", "photos", "sequences with BLAST", "Vision's top 5"),
             (RENAME, Option("keep_group", "Keep the group (no species decision possible)",
                             "note"), DONE_AT_SOURCE), granularity="name"),
    ItemType("name_retired", "Names retired on MycoMap's synonym list",
             "Records still use a name MycoMap's own synonym list retires.",
             ("the retired and accepted names", "each name on iNat, linked",
              "MycoMap's synonym list", "records under the retired name"),
             (Option("accept", "Use the accepted name for all", "org"), KEEP, RENAME,
              DONE_AT_SOURCE),
             granularity="name"),
    ItemType("name_inactive_on_inat", "Names iNaturalist no longer uses",
             "iNaturalist has made the taxon inactive, usually pointing to a current name; a "
             "few point nowhere. Each item shows how iNat and MycoMap's synonym list hold "
             "the names.",
             ("each name on iNat, linked", "iNat's current name", "MycoMap's synonym list",
              "records under the name"),
             (Option("accept", "Use iNat's current name for all", "org"), KEEP, RENAME,
              DONE_AT_SOURCE),
             granularity="name"),
    ItemType("crosswalk", "Provisional code and formal name: one lineage?",
             "A provisional code and a formal (or group) name that may be the same lineage, or "
             "one inside the other: their DNA, a shared epithet, a name authority or Vision "
             "link them. Decided at source, never in scoring alone.",
             ("both names with record counts", "the shared DNA and example sequences",
              "Vision's confusions between them", "name authorities"),
             (Option("same", "Same lineage: rename one to the other", "org", needs_value=True),
              Option("nested", "Nested: the code is a lineage within the formal name", "org"),
              Option("different", "Different lineages", "note")),
             granularity="name pair"),
    ItemType("label_vs_own_dna", "The record's own DNA names another taxon",
             "A sequence of this record carries another name. Often the sequence's name is the "
             "stale one (a code refined later); sometimes the label is wrong or the sequence is "
             "a contaminant. Open the BLAST results before deciding.",
             SEE, (Option("label_right", "Label is right (the sequence's name is stale)", "org"),
                   RENAME,
                   Option("bad_sequence", "The sequence is a contaminant or the wrong specimen",
                          "org"),
                   Option("unsure", "Needs another look (BLAST, microscopy)", "note"))),
    ItemType("photos_unlike_label", "Photos unlike the label",
             "Vision ranks the label far down although it knows the species well, and no photo "
             "even reaches the label's genus: the photos may show another organism or no "
             "usable specimen.",
             SEE, (RENAME,
                   Option("exclude_photos", "Wrong or unusable photos: leave them out of Vision",
                          "vision"),
                   Option("hard_example", "Label and photos are right (a hard example)", "note")),
             model_flagged=True),
    ItemType("vision_names_same_taxon", "Vision may name the same taxon",
             "Vision's first answer looks like the same taxon under another name (a variant, a "
             "synonym, a code on the same epithet).",
             SEE, (Option("same", "Same taxon: rename the label to Vision's name", "org"),
                   Option("crosswalk", "A code/formal-name question: send to the crosswalk",
                          "note"),
                   Option("different", "Different taxa: Vision is wrong", "note")),
             model_flagged=True),
    ItemType("reference_label_doubt", "Reference records in doubt",
             "A reference record that pulled other finds to its name, and whose own DNA or "
             "later name disagrees with its label.",
             SEE, (Option("label_right", "Label is right", "note"), RENAME,
                   Option("exclude_record", "Leave it out of Vision's reference until fixed",
                          "vision")),
             model_flagged=True),
    ItemType("non_specimen_photo", "Photo Tag Review",
             "Micrographs, microscope set-ups, field slips, habitat scenes, or photos the "
             "not-a-fungus gate turns away. Useful on the record, but not for matching photos.",
             ("the photo", "why it was flagged"),
             (Option("exclude_photo", "Leave this photo out of Vision", "vision"),
              Option("keep_photo", "Keep it (it shows the specimen)", "note")),
             granularity="photo"),
    # Steve, 2026-10-26 (recovered_labels.py): a field-slip photo a person left out, where the
    # specimen detector found the specimen. Its crop goes back into Vision unless rejected.
    ItemType("recovered_label", "Recovered labels",
             "Field-slip photos people left out, where the specimen detector found the "
             "specimen on the slip. Each crop goes back into Vision unless you reject it; the "
             "photo itself stays left out, and no new image is made.",
             ("the photo with the crop boxes", "each crop"),
             (Option("include_crops", "Use these crops in Vision", "vision", needs_value=True),
              Option("reject_crops", "No usable crop: use none", "vision")),
             model_flagged=True, granularity="photo"),
    ItemType("twin_location_conflict", "One find, two places",
             "Two records, one on Mushroom Observer and one on iNaturalist, with the same label "
             "and photo but placed more than 5 km apart, so maps and the Atlas count one find "
             "as two sites. Compare the two copies' photos: if they are one find, say which "
             "copy's place is right; if they are two finds, leave both.",
             ("both records' photos", "both records' links", "how far apart (km)",
              "how each copy is placed", "which copy looks wrong"),
             # Codes kept stable: a later .org hand-off may act on them (the coordinator).
             # Steve, 2026-10-21: the choices are "Duplicate observation" (use iNat / use MO)
             # and "Not duplicate - leave both"; the code says which copy gets fixed.
             (Option("fix_mo_location", "Duplicate observation: use the iNat copy's place",
                     "org", group="Duplicate observation", short="Use iNat",
                     hint="The MO copy's place is the one to fix"),
              Option("fix_inat_location", "Duplicate observation: use the MO copy's place",
                     "org", group="Duplicate observation", short="Use MO",
                     hint="The iNat copy's place is the one to fix"),
              Option("both_right", "Not a duplicate: leave both", "note",
                     group="Not duplicate", short="Leave both",
                     hint="Two finds in two places; nothing changes")),
             granularity="record pair"),
    ItemType("photo_view", "Photo views",
             "What each photo shows: cap top, gills, stem and base, growing in place, several "
             "specimens… The photo-type tagger suggests tags; confirm them, add or remove any, "
             "and save. Nothing here leaves a photo out of Vision: a photo that shows no "
             "specimen goes to \"Photo Tag Review\".",
             ("the photo", "the suggested views"),
             (Option("confirm_views", "Views confirmed", "note", needs_value=True),
              Option("no_specimen", "Shows no specimen: send to the exclusion review", "note")),
             granularity="photo"),
    ItemType("species_rank_split", "A species and its own varieties",
             "Labels that are one species at species rank (Vision's answer key): the species "
             "and its variety or subspecies, or one variety written several ways. Vision counts "
             "them as one answer already (Steve, 2026-10-18: species rank counts, varieties are "
             "extra suggestions); the records should still say which name they keep.",
             ("every label with its record count", "the most used label, proposed"),
             (Option("use_name", "Use this name for all", "org", needs_value=True),
              Option("keep_apart", "Keep them apart: the variety is a distinct taxon", "note")),
             granularity="name group"),
    ItemType("crosspost_twin", "One find posted to both iNaturalist and Mushroom Observer",
             "Two records with the same name and the same photo. Vision should count them as "
             "one specimen.",
             ("both records' photos", "both links"),
             (Option("same_find", "Same find: count once", "vision"),
              Option("different_finds", "Different finds", "note")),
             granularity="record pair"),
)}

# Two kinds of work (Steve, 2026-10-18), shown as two sections of the page:
#   cleanup     mechanical fixes a rule picked; the answer is usually plain once seen, so the
#               queue is built for speed and hides nothing
#   validation  is this record's label right? Needs evidence (photos, DNA/BLAST, Vision) and a
#               curator's judgment; the blind queues (BLIND_TYPES) live here
SECTIONS: dict[str, tuple[str, str, str]] = {
    "cleanup": ("Data cleanup", "Fix what a rule found: photos that show no specimen, one name "
                "written several ways, retired or inactive names, one find posted twice or "
                "placed in two places.", "Fast: cards, bulk actions, keyboard."),
    "views": ("Photo views", "Say what each photo shows (cap top, gills, stem and base, in "
              "situ, …): confirm or correct the suggested tags.", "Fast: a grid, tap a tag to "
              "toggle it, save the page."),
    "validation": ("Data validation", "Is the record's label right? Look at the photos, its DNA "
                   "and BLAST results, and decide as a curator.", "Some queues are reviewed "
                   "blind: Vision's answer stays hidden unless you choose to see it."),
}
SECTION_OF: dict[str, str] = {
    "non_specimen_photo": "cleanup", "recovered_label": "cleanup",
    "name_writing_split": "cleanup",
    "name_retired": "cleanup", "name_inactive_on_inat": "cleanup",
    "crosspost_twin": "cleanup", "twin_location_conflict": "cleanup",
    "species_rank_split": "cleanup", "photo_view": "views",
    "photos_unlike_label": "validation", "reference_label_doubt": "validation",
    "label_vs_own_dna": "validation", "vision_names_same_taxon": "validation",
    "crosswalk": "validation", "group_label": "validation",
}

# Who looked at Vision's answer before deciding a blind item ("Show Vision's answer"): the
# decision still counts as a fix, but not in the blind measure. decide() fixes
# decisions.seen_answer from this table when the decision is saved.
REVEALS_SCHEMA = """
create table if not exists reveals (
  id integer primary key, item_id integer not null references items(id),
  by_user text not null, at real not null, answer text not null default '{}'
);
create index if not exists reveals_item on reveals (item_id, by_user);
"""

# A decision row `d` that is its item's latest. Looked up per item through decisions_item:
# `d.id in (select max(id) from decisions group by item_id)` took 28 s on the live store
# (29k items, 10k decisions; 2026-10-21) and blocked every Human Feedback page behind it.
LATEST_DECISION = "d.id = (select max(x.id) from decisions x where x.item_id = d.item_id)"

# Queues whose items are flags on one photo: a later seed adds its flag to an open item
# (Store.seed) instead of leaving it out. The photo review reads every flag of an item.
FLAG_MERGE_TYPES = {"non_specimen_photo"}

SCHEMA = """
create table if not exists items (
  id integer primary key, item_type text not null, subject text not null,
  granularity text not null, rule text not null, model_flagged integer not null default 0,
  blind integer not null default 0, record_keys text not null default '[]',
  links text not null default '[]', current text, proposed text,
  evidence text not null default '{}', projects text not null default '[]',
  records integer not null default 1, status text not null default 'open',
  seed text not null, created_at real not null,
  unique (item_type, subject)
);
create index if not exists items_type_status on items (item_type, status);
create table if not exists decisions (
  id integer primary key, item_id integer not null references items(id), decision text not null,
  value text, note text, photo_keys text not null default '[]', applies text not null,
  by_user text not null, by_name text, at real not null,
  applied integer not null default 0, applied_at real, applied_by text
);
create index if not exists decisions_item on decisions (item_id);
create table if not exists refreshes (
  id integer primary key, item_id integer not null references items(id), at real not null,
  by_user text not null, name_now text, top5 text not null default '[]',
  still_disagrees integer
);
create table if not exists seeds (
  name text primary key, file_sha256 text, rows integer, added integer, at real not null
);
-- A whole-name decision's Name Update request on mycomap.org (feedback_org.py).
create table if not exists org_requests (
  decision_id integer primary key references decisions(id), request_id integer,
  status text not null, url text, counts text not null default '{}', note text,
  payload text not null default '{}', sent_at real, checked_at real
);
"""


# Queues reviewed blind: a reviewer judges the label from the photos and the record, Vision's
# answer, the rule and the outcome evidence hidden until they decide, so the finds Vision got
# right that are mixed in (blind_sample) look exactly like the others.
BLIND_TYPES = ("photos_unlike_label", "reference_label_doubt")
MASKED_EVIDENCE = ("in_v1", "v1_val_outcome", "evidence")


def reviewer_view(item: dict) -> dict:
    """An item as reviewers receive it: the blind-sample marks never leave the server, and an
    open item of a BLIND_TYPES queue carries no Vision answer, rule or outcome evidence."""
    out = {k: v for k, v in item.items() if k not in ("blind", "seed", "hidden_until_decided")}
    masked = item["item_type"] in BLIND_TYPES and item["status"] == "open"
    out["masked"] = masked
    if masked:
        out["rule"] = "label check"
        out["proposed"] = ""
        out["evidence"] = {k: v for k, v in (item.get("evidence") or {}).items()
                           if k not in MASKED_EVIDENCE}
        out["refreshes"] = []
    return out


def blind_order(subject: str) -> str:
    """The order a BLIND_TYPES queue is shown in: a fixed shuffle by subject. The blind sample
    is seeded after the model-flagged items, so listing by id would put every blind item last
    and give it away."""
    import hashlib
    return hashlib.sha256(f"blind-order:{subject}".encode()).hexdigest()


class FeedbackError(ValueError):
    pass


class PublicItems(frozenset):
    """The items of the Photos tab, for everyone who is not a mycomap.org Contributor or higher
    (Steve, 2026-11-20: "any .org member should be able to work with photos. Only contributors
    or higher should see and be able to alter things on the taxonomy tab"): every photo item
    (PUBLIC_PHOTO_TYPES), whatever its project, and no record or name item. A signed-out
    visitor browses them read-only; a signed-in account decides them (feedback_api.viewer).
    Each photo is still shown only as the photo rule allows (feedback_public.py), and the
    photos it does not show are left out of these lists (feedback_api.ShownPhotos). Passed
    where a reviewer's projects go; a Contributor or higher passes None (every item)."""


PUBLIC_ITEMS = PublicItems()
# The photo queues (one photo per item: the Photos tab), open to everyone in every project.
PUBLIC_PHOTO_TYPES = frozenset(t.code for t in TYPES.values() if t.granularity == "photo")


STORE_FILE = "human-feedback.sqlite"


def default_path(manifest_path: Path | None = None) -> Path:
    """Where the review queue lives: <release root>/state/ on the box (kept across
    releases), else beside the manifest (a laptop; a test's own temporary manifest). Never
    the data folder by itself: a test run must not reach a laptop's real queue."""
    from . import config
    if config.RELEASE_ROOT:
        return config.RELEASE_ROOT / "state" / STORE_FILE
    return Path(manifest_path or config.MANIFEST_PATH).parent / STORE_FILE


class _Rows:
    """A statement's rows, read in full while the connection was held (LockedConnection)."""

    def __init__(self, cur: sqlite3.Cursor):
        self.rowcount, self.lastrowid = cur.rowcount, cur.lastrowid
        self._rows = cur.fetchall() if cur.description is not None else []
        self._next = 0

    def fetchone(self):
        if self._next >= len(self._rows):
            return None
        self._next += 1
        return self._rows[self._next - 1]

    def fetchall(self) -> list:
        rest, self._next = self._rows[self._next:], len(self._rows)
        return rest

    def __iter__(self):
        return iter(self.fetchall())


class LockedConnection:
    """The store's one connection, shared by every request thread: each statement runs
    and reads its rows while holding the store's lock, so two requests never step on one
    another's statements (a summary read once came back empty that way, 2026-10-22)."""

    def __init__(self, conn: sqlite3.Connection, lock: threading.RLock):
        self._conn, self._lock = conn, lock

    def execute(self, sql: str, params=()) -> _Rows:
        with self._lock:
            return _Rows(self._conn.execute(sql, params))

    def executemany(self, sql: str, rows) -> _Rows:
        with self._lock:
            return _Rows(self._conn.executemany(sql, rows))

    def executescript(self, script: str) -> None:
        with self._lock:
            self._conn.executescript(script)

    def __enter__(self):
        self._lock.acquire()
        try:
            return self._conn.__enter__()
        except BaseException:
            self._lock.release()
            raise

    def __exit__(self, *exc):
        try:
            return self._conn.__exit__(*exc)
        finally:
            self._lock.release()

    def __getattr__(self, name):
        return getattr(self._conn, name)

    def __setattr__(self, name, value):
        if name in ("_conn", "_lock"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._conn, name, value)


@dataclass
class Store:
    path: Path
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    # The paper's seal on the queues (SealGate): set where the store is opened on the box and
    # by seed_files; None only in tests that seed records with no dates on purpose.
    gate: "SealGate | None" = field(default=None, repr=False)
    # Told after a write that the kept item lists cannot simply patch (a seed), or that is
    # worth bringing them up to date for before a person asks (a reopen, a system close):
    # feedback_lists.Warmer. Each is called with the event's name and must not block.
    listeners: list = field(default_factory=list, repr=False)

    def notify(self, event: str) -> None:
        for listen in list(self.listeners):
            try:
                listen(event)
            except Exception:  # noqa: BLE001 - a listener never fails the write
                pass

    def __post_init__(self):
        self.path = Path(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = LockedConnection(sqlite3.connect(self.path, check_same_thread=False),
                                     self._lock)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("pragma journal_mode=wal")
        self.conn.executescript(SCHEMA)
        self.conn.executescript(REVEALS_SCHEMA)
        # Added after the store went live: set at decision time (decide), never later.
        cols = {r[1] for r in self.conn.execute("pragma table_info(decisions)")}
        if "seen_answer" not in cols:
            self.conn.execute("alter table decisions add column seen_answer integer not null "
                              "default 0")

    # --- seeding ------------------------------------------------------------------------------
    def seed(self, rows: list[dict], name: str, file_sha256: str | None = None) -> dict:
        """Add queue items (dicts with item_type, subject, rule and optionally granularity,
        model_flagged, blind, record_keys, links, current, proposed, evidence, projects,
        records). An item already queued (same type and subject) is left as it is, decisions
        and all, with one exception: in a queue of FLAG_MERGE_TYPES an OPEN item gains the row's
        rule as another flag ("rule; new rule"), so a photo already queued for one kind of flag
        also shows in the new flag's tab ("flags_added"). A decided item never changes and is
        never reopened ("already_decided"). Refuses an unknown item type.

        With a seal gate (SealGate), a row whose record was first green after the seal (the
        paper's sealed v1-test), or whose date the box cannot tell, is not added: the result
        counts them ("refused_sealed", "refused_unknown") and names their records. A row with
        a held record (SealGate.held, whatever the seal) is not added either and only counted
        ("refused_held"): the hold list is private, so its records are never named."""
        now = time.time()
        added = flags_added = already_decided = 0
        refused = {"held": [], "sealed": [], "unknown": []}
        with self._lock, self.conn:
            for r in rows:
                t = TYPES.get(r["item_type"])
                if t is None:
                    raise FeedbackError(f"unknown item type {r['item_type']!r}")
                if self.gate is not None:
                    verdict, key = self.gate.judge_row(r)
                    if verdict != "ok":
                        refused[verdict].append(key)
                        continue
                cur = self.conn.execute(
                    "insert or ignore into items (item_type, subject, granularity, rule, "
                    "model_flagged, blind, record_keys, links, current, proposed, evidence, "
                    "projects, records, seed, created_at) values (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (t.code, r["subject"], r.get("granularity") or t.granularity, r["rule"],
                     int(bool(r.get("model_flagged", t.model_flagged))), int(bool(r.get("blind"))),
                     json.dumps(r.get("record_keys") or []), json.dumps(r.get("links") or []),
                     r.get("current"), r.get("proposed"), json.dumps(r.get("evidence") or {}),
                     json.dumps(r.get("projects") or []), int(r.get("records") or 1), name, now))
                added += cur.rowcount
                if cur.rowcount or t.code not in FLAG_MERGE_TYPES:
                    continue
                old = self.conn.execute("select id, rule, status from items where item_type = ? "
                                        "and subject = ?", (t.code, r["subject"])).fetchone()
                if old["status"] != "open":
                    already_decided += 1
                elif r["rule"] not in [x.strip() for x in old["rule"].split(";")]:
                    self.conn.execute("update items set rule = ? where id = ?",
                                      (f"{old['rule']}; {r['rule']}", old["id"]))
                    flags_added += 1
            self.conn.execute("insert or replace into seeds values (?,?,?,?,?)",
                              (name, file_sha256, len(rows), added, now))
        self.notify("seed")
        out = {"seed": name, "rows": len(rows), "added": added}
        if any(TYPES.get(r["item_type"]) and r["item_type"] in FLAG_MERGE_TYPES for r in rows):
            out.update(flags_added=flags_added, already_decided=already_decided)
        if self.gate is not None:
            out.update(refused_held=len(refused["held"]),
                       refused_sealed=len(refused["sealed"]),
                       refused_unknown=len(refused["unknown"]),
                       refused_records=sorted(set(refused["sealed"] + refused["unknown"]))[:50])
        return out

    # --- reading -------------------------------------------------------------------------------
    def summary(self, projects: set[str] | None = None) -> list[dict]:
        """Per item type: its title, description and open / decided counts (within
        `projects` when given: a leader or contributor sees their projects' items)."""
        counts: dict[str, dict] = {}
        lists: dict[str, dict] = {}
        if projects is None:
            # Every item: counted by SQLite from the (item_type, status) index, and only the
            # split queue's rows read (all 200,000 rows took 1.7 s on the box, 2026-11-20).
            for t, st, n in self.conn.execute("select item_type, status, count(*) from items "
                                              "group by item_type, status"):
                c = counts.setdefault(t, {"open": 0, "decided": 0})
                c["open" if st == "open" else "decided"] += n
            rows = self.conn.execute("select item_type, status, current, proposed from items "
                                     "where item_type = 'name_writing_split'").fetchall()
        else:
            rows = self._visible("select item_type, status, projects, current, proposed "
                                 "from items", (), projects)
        for r in rows:
            status = "open" if r["status"] == "open" else "decided"
            if projects is not None:
                counts.setdefault(r["item_type"], {"open": 0, "decided": 0})[status] += 1
            if r["item_type"] == "name_writing_split":     # its two lists (writing_split.py)
                kind = writing_split.classify(r["current"], r["proposed"]).kind
                lists.setdefault(kind, {"open": 0, "decided": 0})[status] += 1
        out = [{"type": t.code, "title": t.title, "about": t.about,
                "granularity": t.granularity, "model_flagged": t.model_flagged,
                "section": SECTION_OF[t.code], "blind": t.code in BLIND_TYPES,
                **counts.get(t.code, {"open": 0, "decided": 0})} for t in TYPES.values()]
        for t in out:
            if t["type"] == "name_writing_split":
                t["lists"] = {k: lists.get(k, {"open": 0, "decided": 0})
                              for k in writing_split.LISTS}
        return out

    def items(self, item_type: str, status: str = "open", offset: int = 0, limit: int = 25,
              projects: set[str] | None = None, query: str = "", list_: str = "") -> dict:
        """A page of a queue; `list_` one of a split queue's lists (writing_split.LISTS)."""
        if item_type not in TYPES:
            raise FeedbackError(f"unknown item type {item_type!r}")
        if list_ and (item_type != "name_writing_split" or list_ not in writing_split.LISTS):
            raise FeedbackError(f"{item_type} has no list {list_!r}")
        sql = ("select * from items where item_type = ? and status = ?"
               + (" and (subject like ? or current like ? or proposed like ?)" if query else "")
               + " order by records desc, id")
        params: tuple = (item_type, status) + ((f"%{query}%",) * 3 if query else ())
        rows = self._visible(sql, params, projects)
        if list_:
            rows = [r for r in rows
                    if writing_split.classify(r["current"], r["proposed"]).kind == list_]
        if item_type in BLIND_TYPES:
            rows = sorted(rows, key=lambda r: blind_order(r["subject"]))
        return {"total": len(rows),
                "items": [self._item(r) for r in rows[offset:offset + limit]]}

    def items_of(self, item_type: str, projects: set[str] | None = None) -> list[dict]:
        """Every item of a type (within `projects` when given), each with its latest decision
        as "last_decision" (None while undecided): the photo review groups them by record.

        One query (the item and its latest decision side by side), read as plain tuples, each
        project list parsed once per distinct text: the photo queue's 150,024 items took 14 s
        on the box as two queries, sqlite3.Row objects and five JSON parses an item
        (2026-11-20)."""
        if item_type not in TYPES:
            raise FeedbackError(f"unknown item type {item_type!r}")
        items = self._with_latest("i.item_type = ?", (item_type,))
        return items if projects is None else [i for i in items if self.visible(i, projects)]

    def items_by_id(self, ids, item_type: str | None = None) -> list[dict]:
        """These items (of `item_type` when given) exactly as items_of gives them, by id."""
        ids = sorted({int(i) for i in ids})
        out: list[dict] = []
        for k in range(0, len(ids), 500):
            chunk = ids[k:k + 500]
            where = f"i.id in ({','.join('?' * len(chunk))})"
            params: tuple = tuple(chunk)
            if item_type is not None:
                where, params = where + " and i.item_type = ?", params + (item_type,)
            out += self._with_latest(where, params)
        return out

    LATEST_SQL = ("select i.*, d.* from items i left join decisions d on d.id = "
                  "(select max(x.id) from decisions x where x.item_id = i.id) ")

    def _rows(self, sql: str, params: tuple) -> tuple["RowShape", list[tuple]]:
        """LATEST_SQL rows as plain tuples (no sqlite3.Row per row), with their shape."""
        with self._lock:
            cur = self.conn._conn.cursor()
            try:
                cur.row_factory = None
                n = len(cur.execute("select * from items limit 0").description)
                cur.execute(sql, params)
                shape = RowShape(n, [c[0] for c in cur.description])
                rows = cur.fetchall()
            finally:
                cur.close()
        return shape, rows

    def _with_latest(self, where: str, params: tuple) -> list[dict]:
        shape, rows = self._rows(self.LATEST_SQL + f"where {where} order by i.id", params)
        memo: dict = {}
        return [shape.item(r, memo) for r in rows]

    def latest_ranges(self, item_types, step: int = 20_000, pause: float = 0.0):
        """Every item of these types with its latest decision, as LATEST_SQL rows in id order,
        read in one pass over the table by id range and yielded a range at a time as (shape,
        rows): the store's lock is held for one range (`step` ids), never the whole read, so
        saves go on between ranges, and `pause` seconds are left between them
        (feedback_lists.Warmer). A caller that turns each range into items as it comes never
        holds the whole table's rows at once."""
        types = tuple(item_types)
        top = self.conn.execute("select max(id) from items").fetchone()[0] or 0
        marks = ",".join("?" * len(types))
        # `+i.item_type`: the id range is the index here, not (item_type, status).
        sql = (self.LATEST_SQL + f"where i.id > ? and i.id <= ? and +i.item_type in ({marks}) "
               "order by i.id")
        lo = 0
        while lo < top:
            yield self._rows(sql, (lo, lo + step, *types))
            lo += step
            if pause and lo < top:
                time.sleep(pause)

    def quick_mark(self) -> tuple:
        """The part of change_mark that says a list must be read whole (items added or
        removed, a seed, another connection's commit), cheap enough to ask every few seconds."""
        return tuple(self.conn.execute(
            "select (select count(*) from items), (select max(id) from items), "
            "(select count(*) from seeds), (select total(at) from seeds), "
            "(select data_version from pragma_data_version())").fetchone())

    # --- what changed (feedback_lists.ItemLists keeps the queues' item lists across saves) ---
    def change_mark(self) -> dict:
        """What the item lists depend on, as counts and high-water marks: an item list read
        after this mark is current up to it, and what changed since is found from it
        (changed_since). "data_version" changes when another connection (another process: a
        `mv feedback` command, or sqlite3 by hand on the box) commits to the file: its writes
        are not all Store's own, so they are never traced item by item."""
        r = self.conn.execute(
            "select (select count(*) from items), (select max(id) from items), "
            "(select count(*) from decisions), (select max(id) from decisions), "
            "(select max(applied_at) from decisions), "
            "(select coalesce(sum(applied), 0) from decisions), "
            "(select count(*) from seeds), (select total(at) from seeds), "
            "(select data_version from pragma_data_version())").fetchone()
        return {"items": (r[0], r[1]), "decisions": r[2], "decision_max": r[3] or 0,
                "applied_at": r[4], "applied": r[5], "seeds": (r[6], r[7]),
                "data_version": r[8]}

    def changed_since(self, old: dict, new: dict) -> set[int] | None:
        """The ids of the items whose latest decision may differ between two marks (a decision
        added, or one applied since), or None when the change is not one of those (items
        added or removed, a seed, a decision removed, anything another process wrote): the
        list must be read again whole. A reopen changes no mark here: the caller counts open
        items (open_count)."""
        if (new["items"] != old["items"] or new["seeds"] != old["seeds"]
                or new["data_version"] != old["data_version"]):
            return None
        added = [r[0] for r in self.conn.execute(
            "select item_id from decisions where id > ?", (old["decision_max"],))]
        if new["decisions"] - old["decisions"] != len(added) or new["decision_max"] < old["decision_max"]:
            return None
        out = set(added)
        if (new["applied"], new["applied_at"]) != (old["applied"], old["applied_at"]):
            if new["applied"] != old["applied"] and new["applied_at"] == old["applied_at"]:
                return None                            # applied without a time: not traceable
            since = old["applied_at"]
            out.update(r[0] for r in (
                self.conn.execute("select item_id from decisions where applied_at is not null")
                if since is None else
                self.conn.execute("select item_id from decisions where applied_at >= ?",
                                  (since,))))
        return out

    def open_count(self, item_type: str) -> int:
        return self.conn.execute("select count(*) from items where item_type = ? and "
                                 "status = 'open'", (item_type,)).fetchone()[0]

    def statuses(self, item_type: str) -> dict[int, str]:
        return {r[0]: r[1] for r in self.conn.execute(
            "select id, status from items where item_type = ?", (item_type,))}

    @staticmethod
    def visible(item: dict, projects) -> bool:
        """_in for an item as items_of gives it (its projects already a list)."""
        if projects is None:
            return True
        mine = item["projects"]
        if isinstance(projects, PublicItems):
            return item["item_type"] in PUBLIC_PHOTO_TYPES
        return not projects.isdisjoint(mine)

    def get(self, item_id: int, projects: set[str] | None = None) -> dict:
        r = self.conn.execute("select * from items where id = ?", (item_id,)).fetchone()
        if r is None or (projects is not None and not self._in(r, projects)):
            raise KeyError(item_id)
        item = self._item(r)
        item["decisions"] = [dict(d) | {"photo_keys": json.loads(d["photo_keys"])}
                             for d in self.conn.execute(
                                 "select * from decisions where item_id = ? order by at",
                                 (item_id,))]
        item["refreshes"] = [dict(x) | {"top5": json.loads(x["top5"])} for x in self.conn.execute(
            "select * from refreshes where item_id = ? order by at", (item_id,))]
        return item

    # --- writing -------------------------------------------------------------------------------
    def decide(self, item_id: int, decision: str, person: dict, value: str | None = None,
               note: str | None = None, photo_keys: list[str] | None = None,
               projects: set[str] | None = None) -> dict:
        item = self.get(item_id, projects)
        t = TYPES[item["item_type"]]
        opt = next((o for o in t.options if o.code == decision), None)
        if opt is None:
            raise FeedbackError(f"{decision!r} is not a decision for {t.code} "
                                f"({', '.join(o.code for o in t.options)})")
        if opt.needs_value and not (value or "").strip():
            raise FeedbackError(f"{decision!r} needs a value (the name to use)")
        with self._lock, self.conn:
            # seen_answer is the server's record, fixed here: did this person reveal Vision's
            # answer for this item at any time before this decision? No caller can set it, and
            # once they have looked, every later decision of theirs on the item says so.
            seen = self.conn.execute("select 1 from reveals where item_id = ? and by_user = ? "
                                     "limit 1", (item_id, str(person["sub"]))).fetchone()
            self.conn.execute(
                "insert into decisions (item_id, decision, value, note, photo_keys, applies, "
                "by_user, by_name, at, seen_answer) values (?,?,?,?,?,?,?,?,?,?)",
                (item_id, decision, (value or "").strip() or None, note,
                 json.dumps(photo_keys or []), opt.applies, str(person["sub"]),
                 person.get("name"), time.time(), int(seen is not None)))
            self.conn.execute("update items set status = 'decided' where id = ?", (item_id,))
        return self.get(item_id, projects)

    def close_by_system(self, item_id: int, decision: str, by: str, applied_by: str,
                        note: str | None = None) -> bool:
        """Decide an open item for a system, never a person (feedback_org.close_done_formats:
        "mycomap.org"), applied at once. Only an item nobody has decided: one a person decided
        or reopened is theirs. False when it was not closed."""
        with self._lock, self.conn:
            r = self.conn.execute("select item_type, status from items where id = ?",
                                  (item_id,)).fetchone()
            if r is None or r["status"] != "open" or self.conn.execute(
                    "select 1 from decisions where item_id = ? limit 1", (item_id,)).fetchone():
                return False
            opt = next((o for o in TYPES[r["item_type"]].options if o.code == decision), None)
            if opt is None:
                raise FeedbackError(f"{decision!r} is not a decision for {r['item_type']}")
            now = time.time()
            self.conn.execute(
                "insert into decisions (item_id, decision, note, applies, by_user, by_name, at, "
                "applied, applied_at, applied_by, seen_answer) values (?,?,?,?,?,?,?,1,?,?,0)",
                (item_id, decision, note, opt.applies, by, by, now, now, applied_by))
            self.conn.execute("update items set status = 'decided' where id = ?", (item_id,))
        self.notify("system close")
        return True

    def reopen(self, item_id: int, projects: set[str] | None = None) -> dict:
        self.get(item_id, projects)
        with self._lock, self.conn:
            self.conn.execute("update items set status = 'open' where id = ?", (item_id,))
        self.notify("reopen")
        return self.get(item_id, projects)

    def record_refresh(self, item_id: int, person: dict, name_now: str | None,
                       top5: list, still_disagrees: bool | None) -> None:
        with self._lock, self.conn:
            self.conn.execute(
                "insert into refreshes (item_id, at, by_user, name_now, top5, still_disagrees) "
                "values (?,?,?,?,?,?)", (item_id, time.time(), str(person["sub"]), name_now,
                                         json.dumps(top5), None if still_disagrees is None
                                         else int(still_disagrees)))

    def mark_applied(self, decision_id: int, person: dict) -> None:
        with self._lock, self.conn:
            self.conn.execute("update decisions set applied = 1, applied_at = ?, applied_by = ? "
                              "where id = ?", (time.time(), str(person["sub"]), decision_id))

    def reveal(self, item_id: int, person: dict, answer: dict) -> dict:
        """Record that this person saw Vision's answer for a blind item before deciding."""
        now = time.time()
        with self._lock, self.conn:
            self.conn.execute("insert into reveals (item_id, by_user, at, answer) values "
                              "(?,?,?,?)", (item_id, str(person["sub"]), now, json.dumps(answer)))
        return {"at": now, "answer": answer}

    def revealed(self, item_id: int, user: str) -> dict | None:
        """This person's latest reveal of the item ({at, answer}), or None."""
        r = self.conn.execute("select at, answer from reveals where item_id = ? and by_user = ? "
                              "order by id desc limit 1", (item_id, str(user))).fetchone()
        return {"at": r["at"], "answer": json.loads(r["answer"])} if r else None

    def mark_applied_by(self, decision_id: int, applied_by: str) -> bool:
        """Applied by something other than a person here (feedback_org.py: mycomap.org's
        Name Update). False when it was already applied."""
        with self._lock, self.conn:
            cur = self.conn.execute("update decisions set applied = 1, applied_at = ?, "
                                    "applied_by = ? where id = ? and applied = 0",
                                    (time.time(), applied_by, decision_id))
        return cur.rowcount > 0

    # --- outputs ---------------------------------------------------------------------------------
    def changes(self, applies: str | None = None, pending_only: bool = True) -> list[dict]:
        """Decisions to carry out (on .org, or by Vision), newest last, with the item."""
        sql = ("select d.*, i.item_type, i.subject, i.current, i.proposed, i.record_keys, "
               "i.records, i.rule, i.blind from decisions d join items i on i.id = d.item_id "
               f"where {LATEST_DECISION}")
        params: list = []
        if applies:
            sql += " and d.applies = ?"
            params.append(applies)
        if pending_only:
            sql += " and d.applied = 0"
        return [dict(r) | {"record_keys": json.loads(r["record_keys"]),
                           "photo_keys": json.loads(r["photo_keys"]),
                           "seen_answer": bool(r["seen_answer"])}
                for r in self.conn.execute(sql + " order by d.at", params)]

    def excluded_photos(self) -> set[str]:
        """Photo keys a current decision leaves out of Vision (applied by Vision itself)."""
        out: set[str] = set()
        for c in self.changes(applies="vision", pending_only=False):
            if c["decision"] == "exclude_photo":
                out.add(c["subject"])
            elif c["decision"] == "exclude_photos":
                out.update(c["photo_keys"])
        return out

    # --- helpers ---------------------------------------------------------------------------------
    def _visible(self, sql, params, projects):
        rows = self.conn.execute(sql, params).fetchall()
        return rows if projects is None else [r for r in rows if self._in(r, projects)]

    @staticmethod
    def _in(row, projects: set[str]) -> bool:
        if isinstance(projects, PublicItems):
            return row["item_type"] in PUBLIC_PHOTO_TYPES
        mine = set(json.loads(row["projects"] or "[]"))
        return bool(mine & projects)

    @staticmethod
    def _item(r) -> dict:
        return Store._finish(dict(r))

    @staticmethod
    def _finish(d: dict, memo: dict | None = None) -> dict:
        """An items row (a dict of its columns) as reviewers' code reads it. `memo` keeps the
        project lists already parsed in one read: the photo queue's 150,024 items share a few
        thousand, each ~560 characters (2026-11-20). Each item still gets its own list."""
        d["record_keys"] = _json_list(d["record_keys"])
        d["links"] = _json_list(d["links"])
        d["projects"] = _json_list(d["projects"], memo)
        ev = d["evidence"]
        d["evidence"] = {} if not ev or ev == "{}" else json.loads(ev)
        d["model_flagged"] = bool(d["model_flagged"])
        split = writing_split.of_item(d)
        if split is not None:
            # Its list, and the proposal in MycoMap's current format, worked out on every read;
            # the stored item keeps what the seed proposed (shown as proposed_seeded).
            d["list"], d["list_reason"] = split.kind, split.reason
            if split.proposal and split.proposal != (d.get("proposed") or ""):
                d["proposed_seeded"] = d.get("proposed")
                d["proposed"] = split.proposal
        d["blind"] = bool(d["blind"])
        if d["blind"]:
            d["hidden_until_decided"] = d["status"] == "open"
        return d


@dataclass(frozen=True)
class RowShape:
    """Where an item's columns end and its latest decision's begin in a LATEST_SQL row."""
    n: int
    cols: list

    def item(self, r: tuple, memo: dict | None = None) -> dict:
        """The row as Store.items_of gives an item."""
        n = self.n
        d = Store._finish(dict(zip(self.cols[:n], r[:n])), memo)
        d["last_decision"] = dict(zip(self.cols[n:], r[n:])) if r[n] is not None else None
        return d


def _json_list(text, memo: dict | None = None):
    """json.loads(text or "[]"), with "[]" and a one-string list such as a photo item's link
    (["https://…"]: nothing escaped in it) read without the parser and, given a `memo`, a
    list of strings parsed once per distinct text (each caller gets its own copy)."""
    if not text or text == "[]":
        return []
    if len(text) >= 4 and text[:2] == '["' and text[-2:] == '"]':
        inner = text[2:-2]
        if '"' not in inner and "\\" not in inner and inner.isprintable():
            return [inner]
    if memo is None:
        return json.loads(text)
    hit = memo.get(text)
    if hit is None:
        hit = json.loads(text)
        if not (isinstance(hit, list) and all(type(x) is str for x in hit)):
            return hit                                 # only flat lists are shared out
        memo[text] = hit
    return list(hit)


def type_catalogue() -> list[dict]:
    """The item types, what reviewers see and the decisions with where each applies."""
    return [{"type": t.code, "title": t.title, "about": t.about, "shows": list(t.shows),
             "granularity": t.granularity, "model_flagged": t.model_flagged,
             "section": SECTION_OF[t.code], "blind": t.code in BLIND_TYPES,
             "options": [{"code": o.code, "label": o.label, "applies": o.applies,
                          "needs_value": o.needs_value, "group": o.group, "short": o.short,
                          "hint": o.hint} for o in t.options]}
            for t in TYPES.values()]


# --- seed files ----------------------------------------------------------------------------------

def link(record_key: str) -> str:
    return (f"https://mushroomobserver.org/obs/{record_key[3:]}" if record_key.startswith("mo:")
            else f"https://www.inaturalist.org/observations/{record_key}")


def rows_from_queue_seed(path: Path) -> list[dict]:
    """review_queue_seed.tsv (the v1 miss review, s15) as queue rows."""
    out = []
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            keys = [k for k in r["subject"].replace(" + ", "\n").split("\n")
                    if r["granularity"] in ("record", "record pair")]
            out.append({"item_type": r["item_type"], "subject": r["subject"],
                        "granularity": r["granularity"], "rule": r["selection_rule"],
                        "model_flagged": r["model_flagged"] == "1", "record_keys": keys,
                        "links": [x.strip() for x in r["link"].split(";") if x.strip()],
                        "current": r["current"], "proposed": r["proposed"],
                        "records": int(r["records"] or 1),
                        "evidence": {"evidence": r["evidence"], "in_v1": r["in_v1"],
                                     "v1_val_outcome": r["v1_val_outcome"]}})
    return out


def rows_from_crosswalk(path: Path) -> list[dict]:
    """crosswalk_candidates.tsv (s16) as queue rows."""
    out = []
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out.append({"item_type": "crosswalk", "subject": f"{r['name_a']} <-> {r['name_b']}",
                        "rule": "crosswalk: " + r["evidence"],
                        "model_flagged": r["evidence"] == "vision",
                        "current": r["name_a"], "proposed": r["name_b"],
                        "records": int(r["records_a"] or 0) + int(r["records_b"] or 0),
                        "evidence": {k: r[k] for k in (
                            "kind_a", "records_a", "kind_b", "records_b", "evidence",
                            "v1_val_misses_resolved", "misses_detail", "dna_records",
                            "dna_detail", "example_sequences", "name_authority",
                            "shared_stem", "inat_status")}})
    return out


def rows_from_twin_locations(path: Path) -> list[dict]:
    """The Atlas lane's twins whose copies are over 5 km apart (columns distance_km,
    mo_org_id, mo_number, mo_placement, inat_org_id, inat_number, inat_accuracy_m, taxon,
    likely_wrong_copy). No coordinates are read or kept: only the distance, how each copy
    is placed, and which one looks wrong."""
    out = []
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="	"):
            mo, inat = f"mo:{r['mo_number']}", str(r["inat_number"])
            km = float(r["distance_km"])
            out.append({
                "item_type": "twin_location_conflict", "subject": f"{mo} + {inat}",
                "rule": "MO <-> iNat twins (same label, same photo) placed over 5 km apart",
                "record_keys": [mo, inat], "links": [link(mo), link(inat)],
                "current": r["taxon"], "proposed": r["likely_wrong_copy"], "records": 2,
                "evidence": {"distance_km": f"{km:.0f}" if km >= 10 else f"{km:.1f}",
                             "mo_placement": r["mo_placement"],
                             "inat_accuracy_m": r["inat_accuracy_m"] or "not recorded",
                             "likely_wrong_copy": r["likely_wrong_copy"]}})
    return out


def rows_from_answer_key_groups(path: Path, store: "Store | None" = None) -> list[dict]:
    """The paper lead's answer-key groups (columns answer_key, labels_in_group, label,
    records_train, records_val, kind): every answer key the label vocabulary writes with more
    than one label. A group whose labels all sit in one "One name, several writings" item is
    queued there already and is left out; one that shares some labels with such an item says so."""
    groups: dict[str, list[dict]] = {}
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="	"):
            groups.setdefault(r["answer_key"], []).append(r)
    from .feedback_org import writings
    splits = [set(writings(i.get("current"))) for i in
              (store.items_of("name_writing_split") if store is not None else [])]
    out = []
    for key, rows in sorted(groups.items()):
        labels = {r["label"] for r in rows}
        if len(labels) < 2 or any(labels <= w for w in splits):
            continue
        n = {r["label"]: int(r["records_train"] or 0) + int(r["records_val"] or 0) for r in rows}
        order = sorted(labels, key=lambda lab: (-n[lab], lab))
        trains = {r["label"]: int(r["records_train"] or 0) for r in rows}
        out.append({
            "item_type": "species_rank_split", "subject": "; ".join(sorted(labels)),
            "rule": "R9 one answer key (species rank) written with 2+ labels in the v1 "
                    "vocabulary (r4)",
            "current": " | ".join(f"{lab} ({n[lab]})" for lab in order), "proposed": order[0],
            "records": sum(n.values()),
            "evidence": {"answer_key": key,
                         "kinds": ", ".join(f"{r['label']}: {r['kind']}" for r in rows),
                         "labels_without_train_records": ", ".join(
                             sorted(lab for lab in labels if trains[lab] == 0)
                             if any(trains.values()) else []),
                         "also_in_writing_split": ", ".join(sorted(
                             lab for lab in labels if any(lab in w for w in splits)))}})
    return out


def blind_sample(hits: list[dict], item_type: str, n: int, seed: int) -> list[dict]:
    """A seeded sample of finds Vision got right, queued like the model-flagged items of
    `item_type` (blind = 1), so reviewers' error rate on them can be compared."""
    rng = random.Random(seed)
    pick = rng.sample(hits, min(n, len(hits)))
    return [{"item_type": item_type, "subject": h["record_key"], "rule": "blind sample of "
             f"finds Vision answered right (seed {seed})", "model_flagged": True, "blind": True,
             "record_keys": [h["record_key"]], "links": [link(h["record_key"])],
             "current": h["label"], "proposed": "", "evidence": {}} for h in pick]


def read_hits(path: Path) -> list[dict]:
    """Finds Vision answered right, for the blind sample (TSV: record_key, label)."""
    with open(path, encoding="utf-8", newline="") as f:
        return [{"record_key": r["record_key"], "label": r["label"]}
                for r in csv.DictReader(f, delimiter="	")]


def with_projects(rows: list[dict], conn: sqlite3.Connection) -> list[dict]:
    """Each row's projects, from the manifest: its records' green projects, and for a
    name-level item every record under any of its names (a leader sees a name-level item
    when any record of the name is in their project)."""
    by_record, by_name = {}, {}
    for key, name, green in conn.execute(
            "select observation_id, scientific_name, green_projects from records"):
        ps = set(json.loads(green or "[]"))
        by_record[key] = ps
        if name:
            by_name.setdefault(name, set()).update(ps)
    for r in rows:
        ps = set(r.get("projects") or [])
        for k in r.get("record_keys") or []:
            ps |= by_record.get(k, set())
        if not r.get("record_keys"):
            names = {r.get("current"), r.get("proposed"), *str(r["subject"]).replace(
                " <-> ", "; ").split("; ")}
            for n in names:
                ps |= by_name.get((n or "").strip(), set())
        r["projects"] = sorted(ps)
    return rows


def seed_files(store: Store, conn: sqlite3.Connection, queue: Path | None = None,
               crosswalk: Path | None = None, hits: Path | None = None,
               blind_ratio: float = 0.25, seed: int = 20261018,
               twin_locations: Path | None = None,
               answer_key_groups: Path | None = None,
               slip_crops: Path | None = None,
               priority: Path | None = None,
               logo_crops: Path | None = None) -> list[dict]:
    """Seed the queue from the miss review's files. With `hits`, every model-flagged type
    also gets a blind sample of finds Vision answered right: blind_ratio of its items. Every
    row passes the paper's seal (SealGate, from this manifest when the store has none).
    `slip_crops` is the specimen detector's file (`mv feedback slip-crops`): only photos a
    person still leaves out as a field slip are queued ("not_slip_excluded" counts the rest).
    `priority` is the Recovered labels priority list (recovered_labels.seed_priority), read after
    `slip_crops` so it can mark the photos that file adds; it only marks items. `logo_crops`
    lists the crops that show only a slip's printed logo (recovered_labels.seed_logo_crops)."""
    import hashlib
    if store.gate is None:
        store.gate = SealGate.from_manifest(conn)
    out = []
    if slip_crops is not None:
        from . import recovered_labels as rl
        rows, counts = rl.rows_from_slip_crops(Path(slip_crops))
        slips = rl.slip_exclusions(store)
        for r in rows:              # the slip item's projects: the same reviewers see both
            r["projects"] = (slips.get(r["subject"]) or {}).get("projects") or []
        keep = [r for r in rows if r["subject"] in slips]
        sha = hashlib.sha256(Path(slip_crops).read_bytes()).hexdigest()
        done = store.seed(with_projects(keep, conn), Path(slip_crops).name, sha)
        out.append(done | counts | {"not_slip_excluded": len(rows) - len(keep)})
    if priority is not None:
        from . import recovered_labels as rl
        out.append(rl.seed_priority(store, Path(priority)))
    if logo_crops is not None:
        from . import recovered_labels as rl
        out.append(rl.seed_logo_crops(store, Path(logo_crops)))
    for path, reader in ((queue, rows_from_queue_seed), (crosswalk, rows_from_crosswalk),
                         (twin_locations, rows_from_twin_locations),
                         (answer_key_groups, lambda p: rows_from_answer_key_groups(p, store))):
        if path is None:
            continue
        sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        rows = with_projects(reader(Path(path)), conn)
        out.append(store.seed(rows, Path(path).name, sha))
        if hits is not None:
            pool = read_hits(Path(hits))
            for t in TYPES.values():
                n = sum(1 for r in rows if r["item_type"] == t.code and r.get("model_flagged"))
                if t.code in BLIND_TYPES and n:
                    blind = with_projects(blind_sample(pool, t.code, round(n * blind_ratio),
                                                       seed), conn)
                    out.append(store.seed(blind, f"blind-{t.code}-{seed}"))
    return out


# --- photos Vision leaves out (decisions it applies itself) ------------------------------------
# Synced into the manifest Vision serves from, at startup and before each nightly update, so
# the reference set is rebuilt at most once a night, not on every decision. evaluate.load_records
# skips these photos (the served index and training); a frozen dataset release is not affected.
EXCLUSIONS_SCHEMA = """
create table if not exists feedback_photo_exclusions (
  photo_id integer primary key, photo_key text not null
);
"""
MO_PHOTO_ID_OFFSET = 1_000_000_000_000      # manifest photo ids of MO photos


def ensure_exclusions_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(EXCLUSIONS_SCHEMA)


def photo_id_of(key: str) -> int | None:
    """The manifest photo id of a photo key ('inat:123', 'mo:45'), or None."""
    source, _, number = (key or "").partition(":")
    if not number.isdigit():
        return None
    if source == "inat":
        return int(number)
    if source == "mo":
        return MO_PHOTO_ID_OFFSET + int(number)
    return None


def sync_exclusions(store: Store, conn: sqlite3.Connection) -> dict:
    """Make the manifest's exclusion table the decisions' current set."""
    import hashlib
    keys = sorted(store.excluded_photos())
    rows = [(photo_id_of(k), k) for k in keys if photo_id_of(k) is not None]
    ensure_exclusions_schema(conn)
    with conn:
        conn.execute("delete from feedback_photo_exclusions")
        conn.executemany("insert or ignore into feedback_photo_exclusions values (?, ?)", rows)
    return {"photos": len(rows), "fingerprint": exclusions_fingerprint(conn),
            "unreadable_keys": len(keys) - len(rows)}


def exclusions_fingerprint(conn: sqlite3.Connection) -> str:
    """Changes whenever the set of excluded photos changes (the index is then rebuilt)."""
    import hashlib
    try:                      # read on every index lookup: no schema work here
        ids = [r[0] for r in conn.execute("select photo_id from feedback_photo_exclusions "
                                          "order by photo_id")]
    except sqlite3.OperationalError:          # never synced on this manifest: none
        ids = []
    return hashlib.sha1(",".join(map(str, ids)).encode()).hexdigest()[:12]


# --- specimen crops of excluded slip photos (recovered_labels.py) -----------------------------
# The boxes Vision uses, as fractions of the photo (l, t, r, b), synced before each nightly update
# (not at startup: sync_crops). Each crop is embedded as a vector of its own
# (embed.crop_vector_id: a negative id, never a real photo's) and evaluate.load_records counts
# it as one of the record's photos. A frozen dataset release is not affected.
CROPS_SCHEMA = """
create table if not exists feedback_photo_crops (
  photo_id integer not null, n integer not null, photo_key text not null,
  l real not null, t real not null, r real not null, b real not null,
  version text not null default '',
  primary key (photo_id, n)
);
"""


def ensure_crops_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(CROPS_SCHEMA)


def sync_crops(store: Store, conn: sqlite3.Connection) -> dict:
    """Make the manifest's crop table the queue's current crops (recovered_labels.accepted_crops):
    every crop kept on a photo a person still leaves out as a field slip. A crop whose box
    changed (a reviewer moved it) loses its vectors, so the next night embeds it afresh: a
    crop's vector id (embed.crop_vector_id) names the photo and crop, not the box.

    Each vector is deleted by the embeddings table's whole key (backbone, photo_id), one
    backbone at a time: a delete by photo_id alone scans the whole table (millions of rows),
    and 1,100 of them held the server's startup for 5 min 20 s (2026-10-27, 235 GB read). Run
    before each nightly update, never at startup (api.py)."""
    from .embed import SCHEMA as EMBED_SCHEMA
    from .embed import crop_vector_id
    from .recovered_labels import accepted_crops
    rows = [(photo_id_of(key), n, key, *box, c["version"])
            for key, c in sorted(accepted_crops(store).items()) for n, box in c["boxes"]
            if photo_id_of(key) is not None]
    ensure_crops_schema(conn)
    conn.executescript(EMBED_SCHEMA)
    before = {(r[0], r[1]): tuple(r[2:]) for r in conn.execute(
        "select photo_id, n, l, t, r, b from feedback_photo_crops")}
    moved = [(pid, n) for pid, n, _k, *box, _v in rows
             if (pid, n) in before and before[(pid, n)] != tuple(box)]
    with conn:
        conn.execute("delete from feedback_photo_crops")
        conn.executemany("insert or ignore into feedback_photo_crops values (?,?,?,?,?,?,?,?)",
                         rows)
        if moved:
            backbones = [r[0] for r in conn.execute("select distinct backbone from embeddings")]
            conn.executemany("delete from embeddings where backbone = ? and photo_id = ?",
                             [(b, crop_vector_id(pid, n)) for b in backbones for pid, n in moved])
    return {"crops": len(rows), "photos": len({r[0] for r in rows}), "moved": len(moved),
            "fingerprint": crops_fingerprint(conn)}


def crops_fingerprint(conn: sqlite3.Connection) -> str:
    """Changes whenever the crops Vision uses change (the index is then rebuilt)."""
    import hashlib
    try:                      # read on every index lookup: no schema work here
        rows = conn.execute("select photo_id, n, l, t, r, b from feedback_photo_crops "
                            "order by photo_id, n").fetchall()
    except sqlite3.OperationalError:          # never synced on this manifest: none
        rows = []
    return hashlib.sha1(repr([tuple(r) for r in rows]).encode()).hexdigest()[:12]


# --- the paper's seal on the queues -----------------------------------------------------------
# No review queue may hold a v1-test record: one first green after dataset release v1's label
# snapshot (prospective.seal_time(); MV_PROSPECTIVE_SEAL, "off" after the paper's freeze). The
# box knows a record's earliest green date (manifest records.validated_on, a day), not its
# time, so a record green on the seal's own day, or with no date, or unknown to the manifest,
# is refused as unknown, unless it is on the pinned list of v1's record keys
# (MV_FEEDBACK_V1_KEYS: one key a line, `mv dataset record-keys`). (The coordinator and the paper
# coordinator, 2026-10-20, after 3 v1-test records were found queued.)
#
# Held keys (the paper coordinator): a fixed private list of record keys (an
# upcoming blind label check) is held out of every queue whatever the seal says, until the list
# is emptied: MV_FEEDBACK_HOLD_KEYS (one key a line) pinned by MV_FEEDBACK_HOLD_SHA256 (of the
# file's raw bytes). It fails closed: a list that is named but missing or unreadable, a sha256
# that is unset or does not match, or a sha256 with no list, holds every record. The list is
# private: a held record's key is never named in a seed's output, a log or a check.
#
# Which queues the setting opens (the paper coordinator's ruling of 15 Nov 2026, "until
# submission; lifting it is a code change"): only the photo queues, which show no species
# answer, may take records first green after the paper's seal once MV_PROSPECTIVE_SEAL is off.
# Every other queue stays cut at the fixed research_public.SEAL whatever the setting says,
# because public Human Feedback shows Vision's top 5 beside a record's name. A judgement with no
# item type is made the strict way.
#
# The v2 test (Stephen, 29 Dec 2026): whatever the setting says, the photo queues too stop at its
# cut-off, cutoff.S2 (15 Jan 2027 00:00 UTC). A record first validated at or after it is
# refused as sealed, and one whose dates can't place it before it as unknown. The nightly keeps
# the tags it could not queue and tries them again each night, so they are queued by themselves
# once the test is scored and the stop is lifted (a code change).
POST_SEAL_QUEUES = ("non_specimen_photo", "photo_view")

def record_of_link(link: str) -> str | None:
    """The record key a record link names (MO 'mo:<n>', iNat '<n>')."""
    import re
    if m := re.search(r"mushroomobserver\.org/(?:obs|observations)/(\d+)", link or ""):
        return f"mo:{m.group(1)}"
    if m := re.search(r"inaturalist\.org/observations/(\d+)", link or ""):
        return m.group(1)
    return None


def row_records(row: dict) -> list[str]:
    """The records an item names: its record_keys, else the record its first link names (a
    photo item). A name-level item names none."""
    keys = [k for k in (row.get("record_keys") or []) if k]
    if keys:
        return keys
    for link in row.get("links") or []:
        if key := record_of_link(link):
            return [key]
    return []


def read_hold_keys(path: str | Path | None,
                   sha256: str | None) -> tuple[frozenset, bool, str | None]:
    """The held record keys in `path`, pinned by `sha256` (hex, of the file's raw bytes):
    (keys, hold_all, problem). Never raises: anything wrong holds every record (hold_all) and
    says why in `problem`, which names no key."""
    import hashlib
    if not path and not sha256:
        return frozenset(), False, None
    if not path:
        return frozenset(), True, "MV_FEEDBACK_HOLD_SHA256 is set but no hold list is named"
    if not sha256:
        return frozenset(), True, "a hold list is named but MV_FEEDBACK_HOLD_SHA256 is not set"
    try:
        raw = Path(path).read_bytes()
    except OSError as e:
        return frozenset(), True, f"the hold list can't be read ({type(e).__name__})"
    if hashlib.sha256(raw).hexdigest() != sha256.strip().lower():
        return frozenset(), True, "the hold list's sha256 does not match MV_FEEDBACK_HOLD_SHA256"
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return frozenset(), True, "the hold list is not UTF-8"
    return frozenset(x.strip() for x in text.split("\n") if x.strip()), False, None


@dataclass
class SealGate:
    """Is a record first green before the seal? `validated(key)` gives the manifest's earliest
    green date (ISO, a day) or None; `v1_keys` the pinned v1 record keys (or empty); `seal`
    the setting's seal moment (prospective.seal_time(); None: lifted). The setting's seal applies
    only to the POST_SEAL_QUEUES; every other queue, and a judgement with no item type, is cut
    at the earlier of it and the fixed research_public.SEAL, even with the setting lifted
    (strict_seal). `held`: record keys held out of every queue whatever the seal (judged
    "held" before anything else); `hold_all`: the hold list could not be trusted, so every
    record is held (`hold_problem` says why). `dates(key)`: the record's first green moment, first
    green day and first nightly listing (cutoff.side), for the v2 test's cut-off; without it
    the day from `validated` decides."""
    validated: Callable[[str], str | None]
    v1_keys: frozenset = frozenset()
    seal: str | None = None
    held: frozenset = field(default=frozenset(), repr=False)
    hold_all: bool = False
    hold_problem: str | None = None
    dates: Callable[[str], tuple | None] | None = None

    def test_side(self, key: str) -> str:
        """Which side of the v2 test's cut-off the record was first validated on."""
        from . import cutoff
        found = self.dates(key) if self.dates is not None else (None, self.validated(key), None)
        return cutoff.side(*(found or (None, None, None)))

    def strict_seal(self) -> str:
        """The seal every queue but the photo queues keeps until submission."""
        fixed = research_public.SEAL
        return fixed if self.seal is None else min(self.seal, fixed)

    def seal_for(self, item_type: str | None) -> str | None:
        """The seal a queue of `item_type` is judged against (None: no item type, strict)."""
        return self.seal if item_type in POST_SEAL_QUEUES else self.strict_seal()

    def judge(self, key: str, item_type: str | None = None) -> str:
        """A record's verdict for a queue of `item_type`; with none, the strict way."""
        if self.hold_all or key in self.held:
            return "held"
        seal = self.seal_for(item_type)
        if key in self.v1_keys:
            return "ok"
        if item_type in POST_SEAL_QUEUES:       # every other queue stops at an earlier seal
            from . import cutoff
            side = self.test_side(key)
            if side != cutoff.BEFORE:
                return "sealed" if side == cutoff.AFTER else "unknown"
        if seal is None:
            return "ok"
        day = (self.validated(key) or "")[:10]
        seal_day = seal[:10]
        if day and day < seal_day:
            return "ok"
        if day and day > seal_day:
            return "sealed"
        return "unknown"                  # the seal's own day, no date, or not in the manifest

    def judge_row(self, row: dict, item_type: str | None = None) -> tuple[str, str | None]:
        """("ok"|"held"|"sealed"|"unknown", the deciding record): the worst of the row's
        records, "held" the worst of all, judged for the queue `item_type` (default the row's
        own item_type; a row with none is judged the strict way)."""
        queue = item_type or row.get("item_type")
        verdicts = [(self.judge(key, queue), key) for key in row_records(row)]
        for worst in ("held", "sealed", "unknown"):
            for v, key in verdicts:
                if v == worst:
                    return v, key
        return "ok", None

    @classmethod
    def from_manifest(cls, conn: sqlite3.Connection, seal: str | None = None,
                      v1_keys_path: str | Path | None = None,
                      lock: threading.Lock | None = None,
                      hold_keys_path: str | Path | None = None,
                      hold_sha256: str | None = None) -> "SealGate":
        """The gate for a manifest: each record's date read when asked (under `lock`, the
        API's manifest lock, when given), the seal from prospective.seal_time() unless given,
        the v1 keys from `v1_keys_path` or MV_FEEDBACK_V1_KEYS (read with the seal lifted too:
        the strict queues still need them), and the held keys, whatever the
        seal, from `hold_keys_path` and `hold_sha256` or MV_FEEDBACK_HOLD_KEYS and
        MV_FEEDBACK_HOLD_SHA256 (read_hold_keys: never raises, fails closed)."""
        import contextlib
        from . import config, prospective
        seal_at = prospective.seal_time() if seal is None else seal

        def validated(key: str) -> str | None:
            with lock or contextlib.nullcontext():
                r = conn.execute("select validated_on from records where observation_id = ?",
                                 (key,)).fetchone()
            return r[0] if r else None

        from . import cutoff
        columns = cutoff.date_columns(conn)

        def dates(key: str) -> tuple | None:
            with lock or contextlib.nullcontext():
                return conn.execute(f"select {columns} from records where observation_id = ?",
                                    (key,)).fetchone()
        path = v1_keys_path or config.setting("MV_FEEDBACK_V1_KEYS")
        keys = frozenset(x.strip() for x in Path(path).read_text(encoding="utf-8").split("\n")
                         if x.strip()) if path else frozenset()
        held, hold_all, problem = read_hold_keys(
            hold_keys_path or config.setting("MV_FEEDBACK_HOLD_KEYS"),
            hold_sha256 or config.setting("MV_FEEDBACK_HOLD_SHA256"))
        return cls(validated, keys, seal_at, held, hold_all, problem, dates)


def seal_check(store: Store, gate: SealGate) -> dict:
    """Every queue's items judged by the seal, with the decisions on any that fail: the check
    the re-seed procedure runs (`mv feedback seal-check`), each by its own queue's rule
    (SealGate.judge_row: only POST_SEAL_QUEUES follow the setting). A held item is listed by its
    item id only, never its record (the hold list is private), and any held item fails the
    check."""
    per: dict[str, dict] = {}
    decided = dict(store.conn.execute("select item_id, count(*) from decisions group by 1"))
    bad: dict[str, list] = {}
    for r in store.conn.execute("select * from items"):
        it = Store._item(r)
        c = per.setdefault(it["item_type"], {"items": 0, "held": 0, "sealed": 0, "unknown": 0,
                                             "decisions_on_failing": 0})
        c["items"] += 1
        verdict, key = gate.judge_row(it)
        if verdict != "ok":
            c[verdict] += 1
            c["decisions_on_failing"] += decided.get(it["id"], 0)
            entry = {"item": it["id"], "type": it["item_type"]}
            if verdict != "held":
                entry["record"] = key
            bad.setdefault(verdict, []).append(entry)
    return {"seal": gate.seal, "strict_seal": gate.strict_seal(),
            "post_seal_queues": list(POST_SEAL_QUEUES), "v1_keys": len(gate.v1_keys),
            "held_keys": len(gate.held),
            "hold_all": gate.hold_all, "hold_problem": gate.hold_problem, "queues": per,
            "held": bad.get("held", [])[:200],
            "sealed": bad.get("sealed", []), "unknown": bad.get("unknown", [])[:200],
            "ok": not bad.get("held") and not bad.get("sealed") and not bad.get("unknown")}


def write_record_keys(release, path: Path) -> dict:
    """The release's record keys (train and val, included), one a line, sorted, never
    overwritten; with its sha256 for pinning. Every one was green at the release's label
    snapshot, so the seal accepts them whatever their manifest date says."""
    import hashlib
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists: a pinned list is never rewritten")
    keys = sorted({r[0] for r in release.db.execute(
        "select record_key from records where included = 1 and split in ('train', 'val')")})
    body = ("\n".join(keys) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return {"file": path.name, "records": len(keys), "sha256": hashlib.sha256(body).hexdigest(),
            "release": release.id}
