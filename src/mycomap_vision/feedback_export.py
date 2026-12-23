"""The photo exclusions people made in Human Feedback, as a file the paper can freeze by its
sha256 (the paper coordinator's E34, 2026-10-21; cut-off 2026-11-14 23:59 UTC).

One row per photo item of the "Photos that show no specimen" queue that a person decided on or
before `as_of`: its LATEST such decision. A decision saved after `as_of` changes nothing, so a
run after the cut-off gives the same bytes. Items nobody decided (a flag alone) are not in it.

It reads a COPY of the store (made with sqlite3's .backup), opened read-only; it never opens
the live store and writes nothing to the copy. Reviewers appear only as an HMAC pseudonym (a key
the caller holds), never by name or id; the summary gives the key's fingerprint,
HMAC(key, "mycomap-e34"), and a run given --expect-key-fingerprint refuses any other key.

Every run names its mode; there is no default (the paper coordinator's ruling of 15 Nov 2026,
research f02ad4a: "the choice is an explicit argument with refusal as the default"):
  paper    for a v1 paper row. Refuses the whole export if any decided photo is on a v1-test
           record. (The exporter that wrote the frozen E34 (c5fc1d13...) and E35 (2321d187...)
           files meant to refuse these, but it read only release v1, which has no test split,
           so its refusal could never fire; this one reads the v1-test release.) With no such
           photo its bytes are that exporter's, byte for byte. The frozen files are never
           regenerated: every paper config takes its exclusion file by pinned sha256.
  serving  for a served or later model (v2.1, v2.2), which trains on every record and is
           never scored on v1-test. Includes the decided photos on v1-test records, with
           v1_split "test", counted in the summary (v1_test_photos, v1_test_records).
Which photos are v1-test, decided by record first: a photo whose item names a record the
v1-test release lists (included or not; its record keys and links both count) is v1-test;
else a photo release v1 puts in train or val keeps that split (when the v1-test release also
lists its key, a copy dropped there as copy_in_base, it is counted in shared_with_v1_test);
else a photo the v1-test release lists, or one of release v1's own test split, is v1-test.
Every other photo comes out as "none". Only keys and splits of the releases are read. The
v1-test release must say it is the test release of this release v1 (info test_for "v1" and
test_for_release_hash equal to the release_hash in the MANIFEST.json beside --release, whose
listed sha256 for the release file must match it), and with --expect-v1-test-sha256 be that
file.
Both modes need a verified hold list (MV_FEEDBACK_HOLD_KEYS, pinned by MV_FEEDBACK_HOLD_SHA256:
the records held out of every queue, the E17 blind check's); after the check closes, an empty
list pinned by its sha256 is the way to say none is held, never a missing one. A decided photo
on a held record (the item's records, or the record either release files the photo under)
refuses the export in either mode, and no refusal names a held record's photo; a hold list
that is missing or can't be trusted (feedback.read_hold_keys) refuses it too. The summary
records the mode, its rule, the v1 release_hash and the v1-test release's sha256.

Columns (fixed, pinned by the paper coordinator in curation_v1_1):
  photo_key, manifest_photo_id, record_key, v1_split, decision, reason, decision_id,
  decided_at, reviewer_pseudonym, confirmation, flag_source
`confirmation` comes from the decision's note: "shown" for the Summary's default Exclude saved
once the photo had been on screen ("summary: shown", Auto-save on), "saved" for that default
saved by the reviewer pressing Save ("summary: saved", Auto-save off), "flipped" for any other
Summary save (the reviewer changed the tile or picked a reason), and "record" for a save in the
record view.
`flag_source` is what brought the photo to review: each part of the item's rule without its
numbers ("R6 micrograph probe; R7 uv probe"), or the reviewer's own pick for a photo no rule
flagged."""

from __future__ import annotations

import csv
import hashlib
import hmac
import io
import json
import re
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from . import feedback as fb
from . import photo_review as pr
from .dataset_release import sha256_file

COLUMNS = ("photo_key", "manifest_photo_id", "record_key", "v1_split", "decision", "reason",
           "decision_id", "decided_at", "reviewer_pseudonym", "confirmation", "flag_source")
NOTE_SHOWN = "summary: shown"
NOTE_SAVED = "summary: saved"      # Auto-save off: the default Exclude saved by the reviewer's Save
FINGERPRINT_LABEL = b"mycomap-e34"      # the paper pins HMAC(key, this), never the key
_NUMBERS = re.compile(r"\s*(p(\(fungus\))?=[0-9.]+|\([^)]*\))")


MODES = ("paper", "serving")
MODE_RULES = {
    "paper": "for a v1 paper row: any decided photo on a v1-test record refuses the export "
             "(ruling of 15 Nov 2026, research f02ad4a); v1 train, val and other photos as "
             "before",
    "serving": "for a served or later model (v2.1, v2.2): decided photos on v1-test records "
               "included as v1_split test and counted (ruling of 15 Nov 2026, research "
               "f02ad4a); a held record still refuses the export",
}


class ExportError(Exception):
    pass


def parse_as_of(text: str) -> float:
    """An ISO time with a zone ('2026-11-14T23:59:59Z') as epoch seconds."""
    t = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise ExportError("give --as-of with its zone, e.g. 2026-11-14T23:59:59Z")
    return t.timestamp()


def confirmation(note: str | None) -> str:
    note = (note or "").strip()
    if note == NOTE_SHOWN:
        return "shown"
    if note == NOTE_SAVED:
        return "saved"
    if note.startswith("summary:"):
        return "flipped"
    return "record"


def flag_source(rule: str) -> str:
    parts = [_NUMBERS.sub("", p).strip() for p in (rule or "").split(";")]
    return "; ".join(p for p in parts if p)


def key_fingerprint(key: bytes) -> str:
    """What the paper's config records for the key: HMAC(key, "mycomap-e34")."""
    return hmac.new(key, FINGERPRINT_LABEL, hashlib.sha256).hexdigest()


def pseudonym(key: bytes, user: str) -> str:
    return hmac.new(key, (user or "").encode("utf-8"), hashlib.sha256).hexdigest()[:16]


def _open_copy(path: Path, live: Path | None) -> sqlite3.Connection:
    path = Path(path)
    if not path.exists():
        raise ExportError(f"no store copy at {path}")
    if live is not None and path.resolve() == Path(live).resolve():
        raise ExportError("that is the live store: export from a copy made with "
                          "sqlite3 <store> '.backup <copy>'")
    for side in ("-wal", "-shm"):
        if Path(str(path) + side).exists():
            raise ExportError(f"{path.name} has a {side} file beside it, so it is a live "
                              "database, not a .backup copy")
    conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro&immutable=1", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _splits(release: Path) -> dict[str, str]:
    """photo_key -> its record's v1 split, from release v1 (every photo it lists)."""
    rel = sqlite3.connect(f"file:{Path(release).as_posix()}?mode=ro", uri=True)
    split = dict(rel.execute("select record_key, split from records"))
    return {k: split.get(rk) or "" for k, rk in rel.execute(
        "select photo_key, record_key from photos")}


def _photo_records(release: Path) -> dict[str, str]:
    """photo_key -> the record release v1 files it under."""
    rel = sqlite3.connect(f"file:{Path(release).as_posix()}?mode=ro", uri=True)
    try:
        return dict(rel.execute("select photo_key, record_key from photos"))
    finally:
        rel.close()


def _release_hash(release: Path) -> str:
    """Release v1's release_hash, from the MANIFEST.json beside it (dataset_release.
    write_release), refused unless that manifest lists the release file with its sha256."""
    release = Path(release)
    man = release.parent / "MANIFEST.json"
    try:
        manifest = json.loads(man.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ExportError(f"no readable MANIFEST.json beside {release.name} ({type(e).__name__}): "
                          "its release_hash pins which v1 the v1-test release is for") from None
    listed = {f.get("path"): f.get("sha256") for f in manifest.get("files") or []}
    if listed.get(release.name) != sha256_file(release):    # streamed: v1 is ~600 MB
        raise ExportError(f"{release.name} is not the file its MANIFEST.json lists (sha256)")
    rh = (manifest.get("hashes") or {}).get("release") or manifest.get("release_hash")
    if not rh:
        raise ExportError(f"the MANIFEST.json beside {release.name} gives no release_hash")
    return rh


def _v1_test(path: Path | None, v1_hash: str,
             expect_sha256: str | None = None) -> tuple[frozenset, dict, str]:
    """(record keys, {photo key: its record}, sha256 of the file) of the v1-test release,
    opened read-only: only its keys, splits and info are read, never a label, prediction or
    score. Refused unless it is the test release of the release v1 whose release_hash is
    `v1_hash` (info test_for "v1", test_for_release_hash), and, with `expect_sha256`, that
    file."""
    if path is None:
        raise ExportError("name the v1-test release (research-releases/v1-test/release.sqlite): "
                          "without it a v1-test photo can be neither refused nor counted")
    path = Path(path)
    if not path.exists():
        raise ExportError(f"no v1-test release at {path}")
    sha = sha256_file(path)
    if expect_sha256 is not None and sha != expect_sha256.strip().lower():
        raise ExportError(f"{path.name}: sha256 {sha[:12]}, not the expected "
                          f"{expect_sha256.strip()[:12]}: not the v1-test release named")
    rel = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        try:
            info = {k: json.loads(v) for k, v in rel.execute("select key, value from info")}
        except (sqlite3.Error, ValueError):
            info = {}
        records = list(rel.execute("select record_key, split from records"))
        photos = dict(rel.execute("select photo_key, record_key from photos"))
    finally:
        rel.close()
    if info.get("test_for") != "v1":
        raise ExportError(f"{path.name} does not say it is v1's test release (info test_for "
                          f"{info.get('test_for')!r}): not the v1-test release")
    if info.get("test_for_release_hash") != v1_hash:
        raise ExportError(f"{path.name} is the test release of another v1 (test_for_release_hash "
                          f"{str(info.get('test_for_release_hash'))[:12]}, --release has "
                          f"{v1_hash[:12]}): not the v1-test release")
    if any(sp in ("train", "val") for _, sp in records):
        raise ExportError(f"{path.name} has train or val records: it is not the v1-test release")
    if not records:
        raise ExportError(f"{path.name} lists no record: it is not the v1-test release")
    return frozenset(k for k, _ in records), photos, sha


def export(store_copy: Path, release: Path, as_of: str, key: bytes,
           live: Path | None = None, expect_fingerprint: str | None = None, *,
           mode: str, v1_test_release: Path | None,
           hold_keys: str | Path | None, hold_sha256: str | None,
           expect_v1_test_sha256: str | None = None
           ) -> tuple[bytes, dict]:
    """The export's bytes (UTF-8, LF, a header row, rows sorted by photo_key) and a summary
    with its sha256, its mode and counts by decision, reason, confirmation and v1 split.
    `mode` ("paper" or "serving", MODES) has no default; see the module's docstring.
    `hold_keys`/`hold_sha256`: the held records' list and its pin (feedback.read_hold_keys),
    required in both modes (an empty list, pinned, holds none)."""
    if mode not in MODES:
        raise ExportError(f"name the export's mode, one of {', '.join(MODES)} (no default: "
                          "the paper coordinator's ruling of 15 Nov 2026)")
    if not hold_keys or not hold_sha256:
        raise ExportError("name the hold list and its sha256 (--hold-keys and --hold-sha256, or "
                          "MV_FEEDBACK_HOLD_KEYS and MV_FEEDBACK_HOLD_SHA256): every export "
                          "checks that no decided photo is a held record's; once none is held, "
                          "pin an empty list")
    held, hold_all, problem = fb.read_hold_keys(hold_keys, hold_sha256)
    if hold_all:
        raise ExportError(f"the hold list can't be trusted, so every record is held: {problem}")
    v1_hash = _release_hash(release)
    test_records, test_photos, test_sha = _v1_test(v1_test_release, v1_hash,
                                                   expect_v1_test_sha256)
    if not key:
        raise ExportError("no HMAC key: reviewers are exported only as pseudonyms")
    if expect_fingerprint is not None and key_fingerprint(key) != expect_fingerprint.strip():
        raise ExportError("the HMAC key's fingerprint is not the one expected: a different key "
                          "would give different pseudonyms")
    cut = parse_as_of(as_of)
    conn = _open_copy(store_copy, live)
    split_of = _splits(release)
    v1_record_of = _photo_records(release)
    items = {r["id"]: dict(r) for r in conn.execute(
        "select id, subject, rule, record_keys, links from items where item_type = ?",
        (pr.ITEM_TYPE,))}
    latest: dict[int, sqlite3.Row] = {}
    for d in conn.execute("select * from decisions where at <= ? order by at, id", (cut,)):
        if d["item_id"] in items:
            latest[d["item_id"]] = d                       # the last one on or before the cut
    rows, test, n_held, shared = [], [], 0, 0
    for item_id, d in latest.items():
        it = items[item_id]
        key_ = it["subject"]
        sp = split_of.get(key_, "")
        where = {"record_keys": json.loads(it["record_keys"] or "[]"),
                 "links": json.loads(it["links"] or "[]")}
        rk = pr.record_of_item(where) or ""
        records = ({rk} | set(fb.row_records(where))
                   | {r for link in where["links"] if (r := fb.record_of_link(link))}) - {""}
        filed = {r for r in (v1_record_of.get(key_), test_photos.get(key_)) if r}
        if (records | filed) & held:
            n_held += 1                                    # never named: the list is private
            continue
        if records & test_records:                         # by record first
            is_test = True
        elif sp in ("train", "val"):                       # v1's own photo keeps its split
            is_test = False
            shared += key_ in test_photos                  # its copy_in_base twin in v1-test
        else:
            is_test = key_ in test_photos or sp == "test"
        if is_test:
            if mode == "paper":
                test.append(key_)
                continue
            sp = "test"
        pid = fb.photo_id_of(key_)
        rows.append({
            "photo_key": key_, "manifest_photo_id": "" if pid is None else str(pid),
            "record_key": rk, "v1_split": sp or "none", "decision": d["decision"],
            "reason": (d["value"] or "") if d["decision"] == "exclude_photo" else "",
            "decision_id": str(d["id"]),
            "decided_at": datetime.fromtimestamp(d["at"], timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%S.%fZ"),
            "reviewer_pseudonym": pseudonym(key, d["by_user"]),
            "confirmation": confirmation(d["note"]), "flag_source": flag_source(it["rule"])})
    conn.close()
    if n_held:
        raise ExportError(f"{n_held} decided photo(s) belong to records held out of every queue "
                          "(MV_FEEDBACK_HOLD_KEYS; their keys are private): no export may "
                          "carry them; run mv feedback seal-check")
    if test:                       # the hold check ran and none of these is a held record's
        raise ExportError(f"{len(test)} decided photo(s) belong to v1-test records, which a "
                          "paper-mode export refuses (it is for a v1 paper row; a served "
                          f"model's export is --mode serving): {sorted(test)[:20]}")
    rows.sort(key=lambda r: r["photo_key"])
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLUMNS, delimiter="\t", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    data = buf.getvalue().encode("utf-8")
    summary = {"mode": mode, "mode_rule": MODE_RULES[mode],
               "as_of": as_of, "rows": len(rows), "sha256": hashlib.sha256(data).hexdigest(),
               "key_fingerprint": key_fingerprint(key),
               "by_decision": dict(sorted(Counter(r["decision"] for r in rows).items())),
               "exclusions_by_confirmation": dict(sorted(Counter(
                   r["confirmation"] for r in rows if r["decision"] == "exclude_photo").items())),
               "exclusions_by_reason": dict(sorted(Counter(
                   r["reason"] for r in rows if r["decision"] == "exclude_photo").items())),
               "by_split": dict(sorted(Counter(r["v1_split"] for r in rows).items())),
               "records_by_split": {s: len({r["record_key"] for r in rows
                                            if r["v1_split"] == s})
                                    for s in sorted({r["v1_split"] for r in rows})},
               "v1_test_photos": sum(r["v1_split"] == "test" for r in rows),
               "v1_test_exclusions": sum(r["v1_split"] == "test"
                                         and r["decision"] == "exclude_photo" for r in rows),
               "v1_test_records": len({r["record_key"] for r in rows
                                       if r["v1_split"] == "test"}),
               "shared_with_v1_test": shared,
               "v1_release_hash": v1_hash,
               "v1_test_release_sha256": test_sha,
               "hold": {"checked": True, "held_keys": len(held)}}
    return data, summary


# --- the specimen crops kept on excluded slip photos (Recovered labels) -----------------------
# A file of its own (Steve and the coordinator, 2026-10-26): the exclusion export above never
# changes because of a crop, and a training run reads this one only with --photo-crops, pinned
# by its sha256, in a crop arm declared before any result.

CROP_COLUMNS = ("photo_key", "manifest_photo_id", "record_key", "v1_split", "n", "l", "t", "r",
                "b", "width", "height", "detector", "box_source", "det_l", "det_t", "det_r",
                "det_b", "decision", "decision_id", "decided_at", "reviewer_pseudonym")


def export_crops(store_copy: Path, release: Path, as_of: str, key: bytes,
                 live: Path | None = None, expect_fingerprint: str | None = None
                 ) -> tuple[bytes, dict]:
    """One row per crop the Recovered labels queue kept as of `as_of`: on a photo whose latest
    "Photos that show no specimen" decision by then leaves it out as a field slip, of an item
    seeded by then; an item nobody had decided keeps every crop ("default"), a decided one the
    crops of its latest decision by then. Boxes are fractions of the photo (l, t, r, b), to 6
    places, always the square the model reads (recovered_labels.effective_box): the
    reviewer's when they moved or resized it ("box_source" reviewer), else the detector's
    ("detector": its box's central square). det_l..det_b are the detector's own box as it
    proposed it (raw, before squaring), so what reviewers changed can be studied. Same rules as `export`: a .backup copy opened read-only, reviewers as HMAC
    pseudonyms, a v1-test photo refused; rows sorted by photo_key, then n."""
    from . import recovered_labels as rl
    if not key:
        raise ExportError("no HMAC key: reviewers are exported only as pseudonyms")
    if expect_fingerprint is not None and key_fingerprint(key) != expect_fingerprint.strip():
        raise ExportError("the HMAC key's fingerprint is not the one expected: a different key "
                          "would give different pseudonyms")
    cut = parse_as_of(as_of)
    conn = _open_copy(store_copy, live)
    split_of = _splits(release)
    latest: dict[int, sqlite3.Row] = {}
    for d in conn.execute("select * from decisions where at <= ? order by at, id", (cut,)):
        latest[d["item_id"]] = d
    slips = {r["subject"] for r in conn.execute("select id, subject from items where "
                                                "item_type = ?", (pr.ITEM_TYPE,))
             if (d := latest.get(r["id"])) is not None and d["decision"] == "exclude_photo"
             and d["value"] == rl.SLIP_REASON}
    rows, test = [], []
    logos = {k: {n: m for n, m in v.items() if m[1] <= cut}      # marks made by as_of
             for k, v in rl.logo_marks(conn).items()}
    for it in conn.execute("select * from items where item_type = ? and created_at <= ?",
                           (rl.ITEM_TYPE, cut)):
        photo = it["subject"]
        if photo not in slips:
            continue
        if split_of.get(photo, "") == "test":
            test.append(photo)
            continue
        d = latest.get(it["id"])
        item = {"status": "decided" if d is not None else "open",
                "evidence": json.loads(it["evidence"] or "{}"),
                "last_decision": dict(d) if d is not None else None}
        item["logo_crops"] = rl.logo_crops(item, logos.get(photo, {}))
        ev = item["evidence"]
        w, h = int(ev.get("width") or 0), int(ev.get("height") or 0)
        keep = set(rl.kept(item))
        now = rl.boxes_now(item)
        rk = pr.record_of_item({"record_keys": json.loads(it["record_keys"] or "[]"),
                                "links": json.loads(it["links"] or "[]")}) or ""
        pid = fb.photo_id_of(photo)
        for c in rl.crops_of(item):
            if c["n"] not in keep or not (w and h):
                continue
            l, t, r, b = now[c["n"]]
            rows.append({
                "photo_key": photo, "manifest_photo_id": "" if pid is None else str(pid),
                "record_key": rk, "v1_split": split_of.get(photo, "") or "none",
                "n": str(c["n"]), "l": f"{l / w:.6f}", "t": f"{t / h:.6f}",
                "r": f"{r / w:.6f}", "b": f"{b / h:.6f}", "width": str(w), "height": str(h),
                "detector": ev.get("version") or "",
                "box_source": rl.box_source(item, c["n"]),
                "det_l": f"{c['box'][0] / w:.6f}", "det_t": f"{c['box'][1] / h:.6f}",
                "det_r": f"{c['box'][2] / w:.6f}", "det_b": f"{c['box'][3] / h:.6f}",
                "decision": d["decision"] if d is not None else "default",
                "decision_id": "" if d is None else str(d["id"]),
                "decided_at": "" if d is None else datetime.fromtimestamp(
                    d["at"], timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                "reviewer_pseudonym": "" if d is None else pseudonym(key, d["by_user"])})
    conn.close()
    if test:
        raise ExportError(f"{len(test)} crop photo(s) belong to v1-test records, which no "
                          f"queue may hold (the paper's seal): {sorted(test)[:20]}")
    rows.sort(key=lambda r: (r["photo_key"], int(r["n"])))
    buf = io.StringIO()
    w_ = csv.DictWriter(buf, fieldnames=CROP_COLUMNS, delimiter="\t", lineterminator="\n")
    w_.writeheader()
    w_.writerows(rows)
    data = buf.getvalue().encode("utf-8")
    summary = {"as_of": as_of, "rows": len(rows), "photos": len({r["photo_key"] for r in rows}),
               "sha256": hashlib.sha256(data).hexdigest(), "key_fingerprint": key_fingerprint(key),
               "by_decision": dict(sorted(Counter(r["decision"] for r in rows).items())),
               "by_split": dict(sorted(Counter(r["v1_split"] for r in rows).items()))}
    return data, summary
