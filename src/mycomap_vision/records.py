"""Export the DNA-validated ("green in a project") records from mycomap.org.

The source is the live .org database through a read-only SQL route reached over
SSH (host named by MV_ORG_SQL_SSH_HOST): it takes one SQL statement and answers a
header line followed by rows.

A record is a training candidate when any of its three flattened validation slots
says 'yes'. Its source (iNat, Mushroom Observer, MyCoPortal, ...) is .org's
observations.source, stored explicitly (sources.py); ids are never read for it. Records validated in a fourth or later project and in none of the first
three are missed; that gap is small and noted in the README.
"""

from __future__ import annotations

import json
import re
import sqlite3
import subprocess
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

from . import config, holdouts, sources
from .dates import real_date

EXPORT_SQL = """
select row_to_json(t)::text from (
  select observation_id, source, scientific_name, phylum, class, "order", family, genus, species,
         infraspecies, latitude, longitude, observed_on, state, country, continent,
         sequence_id,
         validation_project_1, validation_status_1, validation_date_1,
         validation_project_2, validation_status_2, validation_date_2,
         validation_project_3, validation_status_3, validation_date_3
  from observations
  where 'yes' in (coalesce(validation_status_1, ''), coalesce(validation_status_2, ''),
                  coalesce(validation_status_3, ''))
  order by observation_id
) t
"""

# North America as the project scopes it: the continent plus Central America and
# the Caribbean. Used only when .org's own continent column is blank.
NA_COUNTRIES = {
    "US", "CA", "MX", "GL", "BM", "PM",
    "GT", "BZ", "SV", "HN", "NI", "CR", "PA",
    "PR", "VI", "VG", "CU", "DO", "HT", "JM", "BS", "TC", "KY", "AG", "BB", "DM",
    "GD", "KN", "LC", "VC", "TT", "AW", "CW", "SX", "MF", "BL", "GP", "MQ", "AI", "MS",
}


def is_north_america(continent: str | None, country: str | None,
                     lat: float | None, lng: float | None) -> bool:
    if continent:
        return continent == "North America"
    if country:
        return country.upper() in NA_COUNTRIES
    if lat is not None and lng is not None:
        return 7.0 <= lat <= 84.0 and -170.0 <= lng <= -50.0
    return False


_MDY = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})")


def parse_validation_date(s: str | None) -> str | None:
    """.org stores validation dates as text, usually 'M/D/YYYY ...'. Returns ISO or None
    (also for the 1970-01-01 placeholder, see dates.py)."""
    if not s:
        return None
    s = s.strip()
    m = _MDY.match(s)
    try:
        if m:
            iso = date(int(m.group(3)), int(m.group(1)), int(m.group(2))).isoformat()
        else:
            iso = date.fromisoformat(s[:10]).isoformat()
    except ValueError:
        return None
    return real_date(iso)


# Fields mycomap.org's green-records feed may carry beyond EXPORT_SQL's columns (additive; the
# names are .org's and are kept here only, so a rename there is a one-line change here):
#
# VISION_ASSISTED_FIELD: the record was green-checked by .org's "DNA + MycoMap Vision" rule
#   (Vision's top species above 50% and equal to the DNA analysis's species, accepted with a
#   low DNA score; Steve, 2026-10-23). Scoring Vision against such a verdict is circular, so
#   the benchmark of Vision's answers leaves these records out (early_answers.py). Read
#   leniently: true, a method string equal to VISION_ASSISTED_METHOD, or a list holding it.
#   PROVISIONAL NAME: .org's feat/vision-agreement-autovalidate fixes the final one.
# HELD_BY_VISION_FIELD: .org's auto-validation once held the record for a person because Vision
#   was confident of another genus (kept when a person later validated it; .org's
#   visionGreenRecords.ts VISION_FIELDS, a boolean). Read into records.held_by_vision for the
#   paper; nothing here acts on it yet. Read leniently like VISION_ASSISTED_FIELD (true, 1,
#   "true"/"yes"/"1", or a list holding one); missing is 0.
# VISION_GENUS_ONLY_FIELD: .org's DNA + Vision rule went green because Vision matched the DNA's
#   genus, and nothing else vouches for the species (.org's visionGreenRecords.ts VISION_FIELDS, a
#   boolean; Steve, 2026-11-04). Vision only confirmed the genus, so the record is a record of the
#   genus here, whatever species .org holds it under: its label is the one word, which every
#   reader of the label already treats as genus rank (taxonomy.labels_for). names_json keeps the
#   name .org gave. Read leniently like HELD_BY_VISION_FIELD; missing is 0. .org sends it true
#   when every validation of the record is its automatic DNA + Vision rule, no person confirming,
#   with Vision's agreement at genus or within its top list, not at the species. The flag is read
#   afresh every export and night: a record stored under the species is renamed to the genus
#   (save_records' and nightly.changes' ordinary rename), and back once the flag drops. The
#   paired daily scores then judge it at genus and family only (daily_scores.judge_lists; such a
#   record is Vision-assisted, so in that group, never the primary).
# FIRST_GREEN_FIELD: the moment (UTC, ISO 8601) the record first turned green, when the feed
#   gives one. Without it only the day (validation_date_N) is known. Also provisional.
# ROUTE_METHOD_FIELD, ROUTE_RULES_FIELD, VISION_ROLES_FIELD, VISION_CALLED_FIELD: how the record's
#   FIRST green validation was made, for the paired v1/v2 scores (daily_scores.route_of; the
#   Paper Coordinator's ruling of 24 Nov 2026, conditions a and b): "manual" or "auto", the
#   auto-validation rules version ("1.4"), the kinds of .org's vision_decision_events for the
#   record up to that validation (agreement_validated, penalty_lift, second_source_vision,
#   vision_shown_at_manual_validation, ...; [] for none), and whether .org called Vision for it
#   at all. NOT IN THE FEED YET: proposed in docs/proposals/org-green-records-validation-route.md;
#   these names are provisional. Without them a record's route is unknown (validation_route null).
VISION_ASSISTED_FIELD = "validated_with_vision"
VISION_ASSISTED_METHOD = "DNA + MycoMap Vision"
HELD_BY_VISION_FIELD = "held_by_vision"
VISION_GENUS_ONLY_FIELD = "vision_genus_only"
FIRST_GREEN_FIELD = "first_green_at"
ROUTE_METHOD_FIELD = "first_green_method"
ROUTE_RULES_FIELD = "first_green_rules_version"
VISION_ROLES_FIELD = "vision_roles"
VISION_CALLED_FIELD = "vision_called"
ROUTE_METHODS = ("manual", "auto")


def validation_route(rows: list[dict]) -> str | None:
    """A record's validation route from its feed rows (ROUTE_METHOD_FIELD and beside it), as
    JSON {"method": manual | auto | mixed | null, "rules_version", "vision_roles" (a list, or
    null when not every row gives one), "vision_called" (null unless every row says)}; None
    when no row gives a method (the feed does not carry the route)."""
    given = [g for g in rows if g.get(ROUTE_METHOD_FIELD) not in (None, "")]
    if not given:
        return None
    methods = {str(g[ROUTE_METHOD_FIELD]).strip().lower() for g in given}
    method = (None if not methods <= set(ROUTE_METHODS)
              else "mixed" if len(methods) > 1 else next(iter(methods)))
    roles_given = [g.get(VISION_ROLES_FIELD) for g in given]
    roles = (sorted({str(x) for r in roles_given for x in r})
             if all(isinstance(r, list) and all(isinstance(x, str) for x in r)
                    for r in roles_given) else None)
    rules = sorted({str(g.get(ROUTE_RULES_FIELD)).strip() for g in given
                    if g.get(ROUTE_RULES_FIELD) not in (None, "")})
    called = [g.get(VISION_CALLED_FIELD) for g in given]
    return json.dumps({"method": method, "rules_version": ",".join(rules) or None,
                       "vision_roles": roles,
                       "vision_called": any(called) if all(isinstance(c, bool) for c in called)
                       else None}, sort_keys=True)


def vision_assisted(value) -> bool:
    """Whether a feed row's VISION_ASSISTED_FIELD says the verdict came with Vision's help."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value == 1
    if isinstance(value, str):
        v = " ".join(value.split()).lower()
        return v in ("true", "yes", "1", VISION_ASSISTED_METHOD.lower())
    if isinstance(value, (list, tuple)):
        return any(vision_assisted(v) for v in value)
    return False


def genus_of_row(row: dict) -> str | None:
    """A feed row's genus: its genus column, else the first word of its name."""
    genus = " ".join((row.get("genus") or "").split())
    if genus:
        return genus
    words = (row.get("scientific_name") or "").split()
    return words[0] if words else None


def held_by_vision(value) -> bool:
    """Whether a feed row's HELD_BY_VISION_FIELD says auto-validation held it for a person."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value == 1
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "1")
    if isinstance(value, (list, tuple)):
        return any(held_by_vision(v) for v in value)
    return False


def _moment(value) -> str | None:
    """An ISO 8601 moment as UTC 'YYYY-MM-DDTHH:MM:SS+00:00', or None when unreadable."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        t = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return t.astimezone(timezone.utc).isoformat(timespec="seconds")


def _num(v) -> float | None:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def green_slots(row: dict) -> list[tuple[str | None, str | None]]:
    """(project, ISO date) for each validation slot marked 'yes'."""
    out = []
    for i in (1, 2, 3):
        if (row.get(f"validation_status_{i}") or "").strip().lower() == "yes":
            out.append((row.get(f"validation_project_{i}"),
                        parse_validation_date(row.get(f"validation_date_{i}"))))
    return out


def build_records(rows: list[dict], exported_at: str) -> list[dict]:
    """Collapse export rows to one record per (source, observation_id).

    .org can hold several rows for one observation (e.g. two sequences). When they
    disagree on the name the record is flagged as a label conflict and kept out of
    training until someone resolves it. Rows of different sources are different
    records even when their ids are equal (an iNat and an MO observation numbered
    alike): the key is sources.record_key, `<source>:<id>` for every source but iNat.
    A row without a source .org names is source 'unknown' and gets no photos.
    """
    by_id: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        sid = str(r.get("observation_id") or "").strip()
        if sid:
            by_id[sources.record_key(sources.normalise(r.get("source")), sid)].append(r)

    records = []
    for oid, group in by_id.items():
        first = group[0]
        org_source = (first.get("source") or "").strip() or None
        # held_by_vision reads a boolean field leniently; the same reading serves this one.
        genus_only = any(held_by_vision(g.get(VISION_GENUS_ONLY_FIELD)) for g in group)
        org_names = sorted({(g.get("scientific_name") or "").strip() for g in group} - {""})
        names = sorted({genus_of_row(g) or "" for g in group} - {""}) if genus_only else org_names
        projects: list[str] = []
        dates: list[str] = []
        for g in group:
            for project, d in green_slots(g):
                if project and project not in projects:
                    projects.append(project)
                if d:
                    dates.append(d)
        lat, lng = _num(first.get("latitude")), _num(first.get("longitude"))
        seq = first.get("sequence_id")
        greens = [m for g in group if (m := _moment(g.get(FIRST_GREEN_FIELD)))]
        records.append({
            "observation_id": oid,
            "source": sources.normalise(org_source),
            "org_source": org_source,
            "source_id": str(first.get("observation_id")).strip(),
            "scientific_name": names[0] if len(names) == 1 else (
                genus_of_row(first) if genus_only else first.get("scientific_name") or None),
            "phylum": first.get("phylum"), "class": first.get("class"),
            "order": first.get("order"), "family": first.get("family"),
            "genus": genus_of_row(first) if genus_only else first.get("genus"),
            "species": None if genus_only else first.get("species"),
            "infraspecies": None if genus_only else first.get("infraspecies"),
            "latitude": lat, "longitude": lng,
            # 1970-01-01 is .org's placeholder for "no date": stored as none, so
            # evaluation falls back to iNat's date.
            "observed_on": real_date(first.get("observed_on")),
            "state": first.get("state"), "country": first.get("country"),
            "continent": first.get("continent"),
            "north_america": int(is_north_america(first.get("continent"), first.get("country"), lat, lng)),
            "sequence_id": int(seq) if seq not in (None, "") else None,
            "green_projects": json.dumps(projects),
            "validated_on": min(dates) if dates else None,
            "label_conflict": int(len(names) > 1),
            "names_json": json.dumps(org_names),
            "exported_at": exported_at,
            # Any of its rows green by the DNA + Vision rule marks the record.
            "vision_assisted": int(any(vision_assisted(g.get(VISION_ASSISTED_FIELD))
                                       for g in group)),
            # Likewise any of its rows held for a person because Vision named another genus.
            "held_by_vision": int(any(held_by_vision(g.get(HELD_BY_VISION_FIELD))
                                      for g in group)),
            "vision_genus_only": int(genus_only),
            "first_green_at": min(greens) if greens else None,
            # How it was first validated, when the feed says (daily_scores.route_of).
            "validation_route": validation_route(group),
        })
    return records


def parse_export(text: str) -> list[dict]:
    """The SQL route answers a header line, then one JSON object per line."""
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("{"):
            rows.append(json.loads(line))
    return rows


def fetch_export(sql: str = EXPORT_SQL) -> str:
    """Run one read-only statement on the .org route; the answer is a header line and
    one JSON object per line (see parse_export)."""
    result = subprocess.run(
        ["ssh", config.required("MV_ORG_SQL_SSH_HOST", "the read-only SQL route for records"),
         " ".join(sql.split())],
        capture_output=True, text=True, encoding="utf-8", check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"export failed ({result.returncode}): {result.stderr.strip()}")
    return result.stdout


_COLUMNS = [
    "observation_id", "source", "org_source", "source_id", "scientific_name", "phylum", "class", "order", "family",
    "genus", "species", "infraspecies", "latitude", "longitude", "observed_on", "state",
    "country", "continent", "north_america", "sequence_id", "green_projects", "validated_on",
    "label_conflict", "names_json", "exported_at", "vision_assisted", "first_green_at",
    "held_by_vision", "validation_route", "vision_genus_only",
]
# Columns a record dict built by older code may lack, and what they are then.
_LATER_DEFAULTS = {"vision_assisted": 0, "first_green_at": None, "held_by_vision": 0,
                   "validation_route": None, "vision_genus_only": 0}


def save_records(conn: sqlite3.Connection, records: list[dict]) -> dict:
    """Upsert the export. Records no longer green on .org leave the candidate list;
    their iNat metadata and photos stay in the manifest in case they turn green again.

    Returns what changed: records new to the list (stamped first_seen_at with this
    export), records removed, and records whose name changed on .org (a new label).

    A record frozen into a benchmark (holdouts.py) is never stored, so nothing that
    reads the records table can train on it, index it or download its photos; one
    stored by older code leaves with this export.

    Nor is an iNat record that is a Mushroom Observer find in disguise (sources.mo_twins:
    same number, same validation project as an MO record; its name and photos are an
    unrelated iNat observation): one stored before leaves with this export, so the
    served index loses it at the next nightly (`mo_twins_dropped` counts them).

    The first export into a manifest written by older code (sources guessed from the
    id) also takes the iNat photos fetched for its non-iNat records off them, with an
    audit trail, and marks the manifest migrated (sources.migrate_legacy), all in the
    same transaction as the new records.
    """
    records, held_out = holdouts.drop_held_out(conn, records)
    records, mo_twins = sources.drop_mo_twins(records)
    sources.ensure_schema(conn)
    migration = None
    before = dict(conn.execute("select observation_id, scientific_name from records"))
    cols = ", ".join(f'"{c}"' for c in _COLUMNS) + ', "first_seen_at"'
    marks = ", ".join("?" for _ in _COLUMNS) + ", ?"
    # first_seen_at is set on insert only, never on update.
    updates = ", ".join(f'"{c}" = excluded."{c}"' for c in _COLUMNS if c != "observation_id")
    with conn:
        if not sources.migrated(conn):
            migration = sources.migrate_legacy(conn, records, config.code_version())
        conn.executemany(
            f"insert into records ({cols}) values ({marks}) "
            f"on conflict(observation_id) do update set {updates}",
            [[r[c] if c in r else _LATER_DEFAULTS[c] for c in _COLUMNS] + [r["exported_at"]]
             for r in records],
        )
        keep = {r["observation_id"] for r in records}
        stale = [oid for oid in before if oid not in keep]
        conn.executemany("delete from records where observation_id = ?", [(s,) for s in stale])
    out = {
        "new": sum(r["observation_id"] not in before for r in records),
        "removed": len(stale),
        "renamed": sum(r["observation_id"] in before
                       and before[r["observation_id"]] != r["scientific_name"] for r in records),
    }
    # Records .org gives no place but whose own source puts in North America (placefallback.py).
    from . import placefallback
    placefallback.apply(conn)
    if held_out:
        out["held_out"] = held_out
    if mo_twins:
        out["mo_twins_dropped"] = len(mo_twins)
    if migration:
        out["source_migration"] = migration
    return out


def export_records(conn: sqlite3.Connection) -> dict:
    config.ensure_dirs()
    exported_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    text = fetch_export()
    raw_path = config.RAW_DIR / f"records-{exported_at[:10]}.jsonl"
    Path(raw_path).write_text(text, encoding="utf-8")
    rows = parse_export(text)
    records = build_records(rows, exported_at)
    changes = save_records(conn, records)
    return {
        "exported_at": exported_at,
        **changes,
        "rows": len(rows),
        "records": len(records),
        "north_america": sum(r["north_america"] for r in records),
        "inat": sum(r["source"] == "inat" for r in records),
        "by_source": {s: sum(r["source"] == s for r in records) for s in sources.SOURCES},
        "label_conflicts": sum(r["label_conflict"] for r in records),
        "raw_file": str(raw_path),
    }
