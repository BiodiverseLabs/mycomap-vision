"""Prospective evaluation: identify the newest green records using only older ones.

Test records are those validated in the last `test_days` days before the newest
validation; everything validated earlier is the reference set. No random split:
new weeks are the honest test (see CLAUDE.md).

The phase-0 identifier is the nearest DNA-verified specimen. A species' score for
a query record is the mean, over the query's photos, of each photo's best cosine
similarity to any reference photo of that species. A species with one specimen
competes on equal terms with one that has a thousand. Genus and family scores are
the best species score inside them, so every rank gets its own answer.

A record named with one word ("Russula", "Cortinariaceae") has no species: it is
scored against, and scored on, its genus and family only (taxonomy.labels_for).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import config, guests, holdouts, likely, metrics, name_equiv, names, sources, taxonomy
from .dates import real_date
from .methods import (METHODS, Hybrid, LinearHead, NearestSpecimen,  # noqa: F401
                      Scorer, SpeciesMean, species_scores)
from .permissions import EXCLUDED_FROM_USE_SQL, MO_EXCLUDED_FROM_USE_SQL
from .permissions import ensure_schema as ensure_permissions_schema

BUCKETS = [(0, 0, "novel (0 refs)"), (1, 1, "1 ref"), (2, 2, "2 refs"),
           (3, 5, "3-5 refs"), (6, 30, "6-30 refs"), (31, 10**9, "31+ refs")]
RANKS = ("family", "genus", "species")
# Steve's standard summary (2026-10-09), kept beside the older buckets: top 1/3/5/10, and
# every rank by the TRUE species' reference records in these bands (as the held-out
# report's DEPTH_BUCKETS), so the website can chart every model the same way.
STANDARD_K = (1, 3, 5, 10)
STANDARD_DEPTH = [(0, 0, "0"), (1, 4, "1-4"), (5, 19, "5-19"), (20, 99, "20-99"),
                  (100, 10**9, "100+")]
# The standard table's rows beyond strict (name_equiv, beta): each looser level counts every
# stricter hit too.
EQUIV_LEVELS = {"species": ("strict", "sl", "complex"), "genus": ("strict", "sl")}


@dataclass
class Record:
    observation_id: str
    species: str
    genus: str
    family: str
    validated_on: str | None
    observer: str | None
    photo_rows: list[int] = field(default_factory=list)   # rows into the vector matrix
    latitude: float | None = None       # true coordinates: used for scores, never shown
    longitude: float | None = None
    observed_on: str | None = None
    projects: tuple[str, ...] = ()      # the .org projects that marked it green
    stored_name: str = ""              # the name as .org spells it, when the label differs
    taxon: str = ""                    # a one-word name ("Russula"): species is then ''
    uuid: str = ""                     # its iNat observation's uuid (occurrence priors leave it out)
    source: str = sources.INAT         # records.source: 'inat' or 'mo' (sources.PHOTO_SOURCES)
    source_id: str = ""                # the id at the source ('' = the observation_id)

    @property
    def unit(self) -> str:
        """What the index groups the record under: its species, or its one-word name."""
        return self.species or self.taxon


def context_of(rec: "Record"):
    from .prior import Context
    return Context(rec.latitude, rec.longitude, rec.observed_on, rec.uuid or None)


def clean(s: str | None) -> str:
    return (s or "").strip()


def load_records(conn: sqlite3.Connection, photo_row: dict[int, int],
                 north_america_only: bool = True, release=None) -> list[Record]:
    """Green, unconflicted iNat and Mushroom Observer records with at least one embedded photo.

    Every reference set, comparison and training run is built here, so this is
    where photos a photographer has refused us (all rights reserved, permission
    withdrawn on mycomap.org; see permissions.py) are left out.

    A record's species is its label: the stored name, or the one spelling its
    name shares with the other ways of writing it (names.py). Labels come from
    every name in the manifest, so test and reference records of one taxon agree.

    A one-word name is no species: the record counts at genus (when the word is a
    genus) and family only. Family is iNaturalist's for the genus when the taxonomy
    cache beside the manifest answers it (taxonomy.py), else .org's. A record left
    with no label at any rank ("Unknown", "Agaricales") is left out, and so is a record
    whose DNA name is a guest of the fungus in the photo (a yeast inside a puffball;
    guests.py), or names no fungus at all (a bee, a host plant: taxonomy.nonfungal).

    A record frozen into a benchmark (holdouts.py) is never loaded here, even if the
    records table holds it: no reference set, comparison, fine-tune or served index
    can contain it. The benchmark loads its records itself (heldout.py).

    The source is records.source, never the look of an id (sources.py): an iNat record
    needs its iNat details, an MO record its MO answer (mo.py), and each takes only
    photos of its own source. MyCoPortal, .com Sequences, GenBank and unknown-source
    records are never loaded. An MO photo is used only when MO's use rule allows it
    (permissions.MO_EXCLUDED_FROM_USE_SQL). An MO record's observer is 'mo:<login>', so
    it is never counted as the iNat account with the same name.

    A photo a person left out in Human Feedback (feedback_photo_exclusions) is not loaded;
    a specimen crop of one (feedback_photo_crops, the Recovered labels queue) is, as a photo
    of its own, once `photo_row` has its vector (embed.crop_vector_id). Only the served
    backbone embeds crops, so another backbone's reads are unchanged.

    With `release` (a dataset release, dataset_release.load_release), the records,
    labels and photos are the release's reference records (train + val), not the live
    manifest's; the manifest only maps photos to vectors. A release has no crops."""
    if release is not None:
        release.check_photos_match(conn)
        return release.as_records(("train", "val"), photo_row)
    from .manifest import upgrade
    na = "and r.north_america = 1" if north_america_only else ""
    upgrade(conn)
    ensure_permissions_schema(conn)
    holdouts.ensure_schema(conn)
    from .embed import CROP_VECTOR_SQL
    from .feedback import ensure_crops_schema, ensure_exclusions_schema
    ensure_exclusions_schema(conn)
    ensure_crops_schema(conn)
    excluded = "exists (select 1 from feedback_photo_exclusions fx where fx.photo_id = op.photo_id)"

    def part(photo_id: str, crops: str, keep: str) -> str:
        return f"""
      select r.observation_id, r.scientific_name, r.genus, r.family, r.validated_on,
             coalesce(o.user_login, 'mo:' || m.owner_login), {photo_id}, op.position,
             r.latitude, r.longitude, r.observed_on, o.observed_on, r.green_projects, o.uuid,
             r.source, r.source_id
      from records r
      left join inat_observations o on r.source = '{sources.INAT}'
        and o.observation_id = r.observation_id and o.status = 'ok'
      left join mo_observations m on r.source = '{sources.MO}'
        and m.observation_id = r.observation_id and m.status = 'ok'
      join observation_photos op on op.observation_id = r.observation_id
      join photos p on p.photo_id = op.photo_id and p.source = r.source {crops}
      where r.source in {sources.PHOTO_SOURCES_SQL}
        and (o.observation_id is not null or m.observation_id is not null)
        and r.label_conflict = 0 {na} and {EXCLUDED_FROM_USE_SQL}
        and {MO_EXCLUDED_FROM_USE_SQL}
        and {holdouts.not_held_out('r.observation_id')}
        and {keep}"""
    # Each photo Human Feedback leaves in, then each kept crop of one it leaves out, after its
    # record's photos (same position: the crop's number orders them).
    rows = conn.execute(
        part("op.photo_id", "", f"not {excluded}") + " union all "
        + part(CROP_VECTOR_SQL, "join feedback_photo_crops c on c.photo_id = op.photo_id",
               excluded)
        + " order by 1, 8, 7 desc").fetchall()
    labels = names.manifest_labels(conn)
    tax = taxonomy.for_manifest(conn)
    recs: dict[str, Record] = {}
    unlabelled: set[str] = set()
    for (oid, name, genus, family, vdate, login, pid, _pos, lat, lon, org_observed,
         inat_observed, projects, uuid, source, source_id) in rows:
        if pid not in photo_row or not clean(name) or oid in unlabelled:
            continue
        rec = recs.get(oid)
        if rec is None:
            label = clean(labels.get(name, name))
            respelled = label != clean(name)
            # A merged label names its own genus: the genus column may be as old as the spelling.
            lab = taxonomy.labels_for(label, genus, family, respelled, tax)
            if not (lab.species or lab.genus or lab.family) or guests.excluded(lab.genus) \
                    or taxonomy.nonfungal(tax, lab.genus):
                unlabelled.add(oid)
                continue
            rec = recs[oid] = Record(oid, lab.species, lab.genus, lab.family,
                                     real_date(vdate), login,
                                     latitude=lat, longitude=lon,
                                     # .org's date, else iNat's; 1970-01-01 is neither
                                     # (a manifest exported before dates.py may hold it).
                                     observed_on=real_date(org_observed)
                                     or real_date(inat_observed),
                                     projects=tuple(json.loads(projects or "[]")),
                                     stored_name=clean(name) if respelled else "",
                                     taxon="" if lab.species else lab.unit,
                                     uuid=uuid or "", source=source,
                                     source_id=source_id or "")
        rec.photo_rows.append(photo_row[pid])
    return list(recs.values())


def split_by_time(records: list[Record], test_days: int) -> tuple[list[Record], list[Record], str]:
    dated = [r.validated_on for r in records if r.validated_on]
    newest = date.fromisoformat(max(dated))
    cutoff = (newest - timedelta(days=test_days)).isoformat()
    test = [r for r in records if r.validated_on and r.validated_on > cutoff]
    ref = [r for r in records if not (r.validated_on and r.validated_on > cutoff)]
    return ref, test, cutoff


@dataclass
class Index:
    """Reference photos grouped by species, for per-species max-similarity.

    The groups ("species" here, for the methods) are the records' units: a species,
    or for records named with one word, that name. A one-word group has no species
    label (label_of["species"] is -1): it scores at genus and family only, so it is
    never a species candidate."""
    species: list[str]                 # group (unit) order
    cols: np.ndarray                   # reference photo rows (into vectors), sorted by species
    starts: np.ndarray                 # start offset of each species in cols
    ref_count: Counter                 # reference records per species
    # For each rank: the label names and, per species, the index of its label (-1 = blank).
    labels: dict[str, list[str]] = field(default_factory=dict)
    label_of: dict[str, np.ndarray] = field(default_factory=dict)
    # Start offset in cols of each reference record (a record's photos are contiguous, its
    # records inside its species' run): what the record-grouped methods group by.
    rec_starts: np.ndarray | None = None


def build_index(ref: list[Record], specimen_of: dict[str, str] | None = None) -> Index:
    """The reference index. `specimen_of` ({observation_id: specimen key}) puts records of
    one specimen filed twice (an MO and iNat cross-post of the same find) together as ONE
    run of columns, so the record-grouped methods (methods.NearestAndMeanRecords) score it
    as one specimen; reference record counts (ref_count) still count records. Without it,
    every record is its own run, in the order given."""
    by_species: dict[str, dict] = defaultdict(dict)
    taxa: dict[str, Record] = {}
    count = Counter()
    for i, r in enumerate(ref):
        runs = by_species[r.unit]
        if r.photo_rows:
            key = specimen_of.get(r.observation_id, ("record", i)) if specimen_of else i
            runs.setdefault(key, []).extend(r.photo_rows)
        taxa.setdefault(r.unit, r)
        count[r.unit] += 1
    species = sorted(by_species)
    cols, starts, rec_starts = [], [], []
    for s in species:
        starts.append(len(cols))
        for rows in by_species[s].values():
            rec_starts.append(len(cols))
            cols.extend(rows)
    index = Index(species, np.asarray(cols, dtype=np.int64), np.asarray(starts, dtype=np.int64),
                  count, rec_starts=np.asarray(rec_starts, dtype=np.int64))
    for rank in RANKS:
        names = sorted({truth(taxa[s], rank) for s in species} - {""})
        pos = {n: i for i, n in enumerate(names)}
        index.labels[rank] = names
        index.label_of[rank] = np.asarray([pos.get(truth(taxa[s], rank), -1) for s in species],
                                          dtype=np.int64)
    return index


# Methods live in methods.py; re-exported here for callers and tests.



def rank_scores(scores: np.ndarray, index: Index, rank: str) -> np.ndarray:
    """Best group score inside each label of `rank`, in index.labels[rank] order.
    Species: the scores of the groups that are species (one each, in the same order),
    without the one-word groups."""
    lab = index.label_of[rank]
    keep = lab >= 0
    if rank == "species":
        return scores[keep]
    out = np.full(len(index.labels[rank]), -np.inf, dtype=np.float32)
    np.maximum.at(out, lab[keep], scores[keep])
    return out


def top_labels(scores: np.ndarray, names: list[str], k: int) -> list[str]:
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    return [names[i] for i in idx[np.argsort(-scores[idx])]]


# Candidate temperatures for turning scores into confidence (softmax(score / T)).
# Wide enough for cosine scores (~0.01) and log-probability scores (~1-10) alike.
T_GRID = np.geomspace(0.001, 10.0, 90)


def nll_by_temperature(scores: np.ndarray, true_idx: int,
                       lse: np.ndarray | None = None) -> np.ndarray:
    """Negative log-likelihood of the true label under softmax(scores / T), for each T.
    `lse`: the normalisers likely.logsumexp_by_temperature gives, when already made."""
    if lse is None:
        lse = likely.logsumexp_by_temperature(scores, T_GRID)
    return lse - float(scores[true_idx]) / T_GRID


def nll_of_credited(scores: np.ndarray, credited: list[int],
                     lse: np.ndarray | None = None) -> np.ndarray:
    """nll_by_temperature when several labels count as the truth (the answer key): the
    negative log of their summed probability under softmax(scores / T), for each T."""
    if len(credited) == 1:
        return nll_by_temperature(scores, credited[0], lse)
    if lse is None:
        lse = likely.logsumexp_by_temperature(scores, T_GRID)
    return lse - likely.logsumexp_by_temperature(np.asarray(scores)[credited], T_GRID)


def credit_rule(rank: str, answer_key: str, answer_taxonomy=None) -> str:
    """How a rank's truth is credited in the calibration (recorded with it)."""
    if answer_key == "exact" or rank == "family" or (rank == "genus" and answer_taxonomy is None):
        return "exact"
    return answer_key + (" + taxonomy" if answer_taxonomy is not None else "")


def credited_labels(labels: list[str], answer_key: str, rank: str = "species",
                    answer_taxonomy=None):
    """(truth, truth_species) -> the indices of `labels` credited for the truth, as a
    function; the same credit as scoring answers: species by name_equiv.species_credit (the
    same canonical key, or a hybrid's parent; with `answer_taxonomy` (name_equiv.Taxonomy), the canonical iNat species),
    genus with `answer_taxonomy` (name_equiv.Taxonomy) by name_equiv.genus_match(...)["strict"] (the truth accepts its
    label genus, its current name and its resolved species' genus). Otherwise, and for the
    "exact" key, the truth's own label only."""
    position = {n: i for i, n in enumerate(labels)}
    rule = credit_rule(rank, answer_key, answer_taxonomy)
    if rule == "exact":
        return lambda t, truth_species=None: [position[t]] if t in position else []
    by_key: dict[str, list[int]] = defaultdict(list)
    cache: dict = {}
    if rank == "species":
        for i, n in enumerate(labels):
            k = name_equiv.canonical(n, answer_taxonomy, answer_key)
            if k:
                by_key[k].append(i)

        def credited(t: str, truth_species=None) -> list[int]:
            if t not in cache:
                keys = {name_equiv.canonical(t, answer_taxonomy, answer_key)}
                keys |= {name_equiv.canonical(p, answer_taxonomy, answer_key)
                         for p in name_equiv.hybrid_parents(t)}
                cache[t] = sorted({i for k in keys if k for i in by_key.get(k, ())})
            return cache[t]
        return credited
    # genus with a answer_taxonomy: genus_match is "the answer's genus names meet the truth's"
    for i, n in enumerate(labels):
        for g in answer_taxonomy.genus_names(n):
            by_key[g].append(i)

    def credited(t: str, truth_species=None) -> list[int]:
        key = (t, truth_species or None)
        if key not in cache:
            want = set(answer_taxonomy.genus_names(t))
            if truth_species:
                want.add(truth_species.strip().split()[0].lower())
                sid = answer_taxonomy.species_id(truth_species, one_to_one=False)
                if sid is not None:
                    want |= answer_taxonomy.genus_names(sid, base_only=True)
            cache[key] = sorted({i for g in want for i in by_key.get(g, ())})
        return cache[key]
    return credited


def bucket_of(n: int) -> str:
    for lo, hi, label in BUCKETS:
        if lo <= n <= hi:
            return label
    return BUCKETS[-1][2]


def standard_band(n: int) -> str:
    for lo, hi, label in STANDARD_DEPTH:
        if lo <= n <= hi:
            return label
    return STANDARD_DEPTH[-1][2]


def reference_species(ref, answer_key: str | None = None) -> dict:
    """How many species the reference holds in each depth band (Steve, 2026-10-22: the Results
    heatmap's companion). A species is a strict species label as the bands key it
    (name_equiv.ReferenceDepth with the comparison's answer key), counted over the reference
    records that carry one; its band is standard_band of its record count, as for a find's
    true species. Never 0: a reference species has a record."""
    depth = name_equiv.ReferenceDepth((r.species for r in ref if r.species),
                                      answer_key or name_equiv.ANSWER_KEY)
    bands = Counter(standard_band(n) for n in depth.counts.values())
    return {"answer_key": depth.rule, "records": len(ref), "species": len(depth.counts),
            "bands": {b: bands.get(b, 0) for _, _, b in STANDARD_DEPTH[1:]}}


REFERENCE_SPECIES_FILE = Path(__file__).with_name("reference_species.json")


@lru_cache(maxsize=1)
def _reference_species_shipped() -> dict:
    try:
        return json.loads(REFERENCE_SPECIES_FILE.read_text(encoding="utf-8"))["by_record_set"]
    except (OSError, ValueError, KeyError):
        return {}


def reference_species_of(report: dict, record_set: str | None) -> dict | None:
    """A run's reference species per band: saved with the run (compare, since 2026-10-22), or
    for the v1 comparisons scored before, as computed from the release and shipped in
    reference_species.json (by record set and the run's answer key); None otherwise."""
    if report.get("reference_species"):
        return report["reference_species"]
    key = (report.get("all_photos") or {}).get("answer_key") or "exact"
    return _reference_species_shipped().get(str(record_set or "")[:12], {}).get(key)


def truth(rec: Record, rank: str) -> str:
    return {"species": rec.species, "genus": rec.genus, "family": rec.family}[rank]


def summarise_groups(groups: dict, largest: int = 12) -> list[dict]:
    """The largest groups first, each with its test count and genus/species top-1."""
    rows = []
    for key, c in groups.items():
        n = c["species_n"] or c["genus_n"]
        rows.append({"name": key, "n": n,
                     "species_top1": round(c["species_top1"] / c["species_n"], 4)
                     if c["species_n"] else None,
                     "genus_top1": round(c["genus_top1"] / c["genus_n"], 4)
                     if c["genus_n"] else None})
    rows.sort(key=lambda r: (-r["n"], r["name"]))
    return rows[:largest]


def make_method(method: str, backbone: str | None = None):
    """A new instance of `method`. A method tied to its model (picek.Classifier: the
    trained classifier's own head) is given the backbone's name to load it from."""
    model = METHODS[method]()
    bind = getattr(model, "for_backbone", None)
    if bind is not None:
        if backbone is None:
            raise ValueError(f"method {method!r} needs the model it belongs to")
        bind(backbone)
    return model


def method_applies(method: str, backbone: str) -> bool:
    """False for a method tied to its own model on a backbone that is not such a model
    (picek.Classifier: a Picek classifier; ft-head: a fine-tune that kept its heads, which
    says so through applies_to); every other pair applies."""
    cls = METHODS[method]
    applies = getattr(getattr(cls, "func", cls), "applies_to", None)
    if applies is not None:
        return bool(applies(backbone))
    if not hasattr(cls, "for_backbone"):
        return True
    from .replications.fungitastic.retrain import is_classifier
    return is_classifier(backbone)


def fit_method(vectors: np.ndarray, ref: list[Record], method: str, backbone: str | None = None,
               specimen_of: dict[str, str] | None = None):
    """(index, fitted model) for the reference records; reusable across evaluations.
    `specimen_of`: records filed twice for one specimen, grouped (build_index)."""
    index = build_index(ref, specimen_of)
    model = make_method(method, backbone)
    if getattr(model, "needs_context", False):
        model.fit(vectors, index, records=ref)
    else:
        model.fit(vectors, index)
    return index, model


def occurrence_leak_check(model, test: list[Record]) -> dict | None:
    """For a method with an occurrence prior (+occ): refuse when a test record's own iNat
    observation would count towards its score (the store counts it and has no
    leave-one-out index), and warn loudly, and mark the result, for records with no
    uuid to check. None for other methods."""
    check = getattr(model, "leak_check", None)
    if check is None:
        return None
    result = check([r.uuid or None for r in test], allow_missing=True)
    if result.get("missing_uuid"):
        import sys
        print(f"WARNING: {result['missing_uuid']} of {len(test)} test records have no iNat "
              "uuid: the occurrence prior can't take their own find out of its counts, so "
              "their scores may be inflated (marked in occurrence_leak_check)",
              file=sys.stderr)
    return result


def evaluate(vectors: np.ndarray, ref: list[Record], test: list[Record],
             first_photo_only: bool = False, top_k: int = 5, method: str = "nearest",
             fitted=None, sets: bool = True, name_scores: bool = False,
             per_image: bool = False, per_record: bool = False,
             answer_key: str | None = None, answer_taxonomy=None, synonymy=None) -> dict:
    """Score the test records. `fitted` (from fit_method) skips refitting, which matters
    for the trained methods. With `sets`, each rank's calibration also fits its likely
    set (likely.py): the probability floor for the highest useful coverage up to 90%,
    with that coverage cross-checked on held-back halves. With `name_scores`, the report
    adds `name_equivalence` (name_equiv.py, beta): top-1 species strict / s.l. / complex
    and genus strict / s.l., next to the strict top-1 it never replaces. With `synonymy`
    (name_equiv.Synonymy, mycomap.org's synonym list) as well, species also gets a "mycomap"
    column (strict, or one taxon by the list) in both tables, counted on its own so no other
    column moves, and the report cites the snapshot (`synonymy`). Without it the report is
    exactly as before.

    Species macro-F1 (`macro_f1`) is always reported beside top-1: the Picek group's papers
    headline it (metrics.macro_f1). With `per_image`, `per_image` adds top-1 per rank and
    species macro-F1 with every photo answered on its own, as their papers report it.

    With `per_record`, `per_record` lists every test record's answer for paired analyses
    outside (scripts/record_scoring): its observation_id, its top names per rank (up to
    the deepest k reported; species collapsed by the answer key) and, per calibrated rank,
    the top name's probability (`conf`) and the true name's (`p_true`; None when the
    reference lacks it) at the fitted temperature."""
    # The species answer key (name_equiv: species rank, one writing, hybrid parents; "exact"
    # reproduces v1's published numbers). Genus and family are compared as written.
    answer_key = answer_key or name_equiv.ANSWER_KEY
    index, model = fitted or fit_method(vectors, ref, method)
    names = {rank: index.labels[rank] for rank in RANKS}
    # A find's reference depth for its bands (PLAN rule 7): the reference records whose label
    # shares the truth's answer key, so a species pools its varieties and subspecies ("exact"
    # counts the label as written, as v1's published bands did).
    depth = name_equiv.ReferenceDepth((r.unit for r in ref), answer_key)
    uses_context = getattr(model, "needs_context", False)
    leak = occurrence_leak_check(model, test)
    tally = {rank: defaultdict(Counter) for rank in RANKS}
    standard = {rank: defaultdict(Counter) for rank in RANKS}
    deepest = max(top_k, *STANDARD_K)
    # Calibration: summed NLL per candidate temperature, over test records whose
    # true label is in the reference set (a novel species has no probability to give).
    # Species credit follows the answer key (paper PLAN P18): every label the key credits
    # for the truth counts as it (the NLL of their summed probability; a likely set is right
    # when it lists any of them, so its score is the best credited label's). Genus and
    # family, and the "exact" key, credit the truth's own label only, as before. With the
    # paper's frozen `answer_taxonomy` (name_equiv.Taxonomy), species resolve through it and genus
    # is credited as genus_match credits it, so the floors are fitted for the coverage
    # paper-score reports.
    position = {rank: {n: i for i, n in enumerate(names[rank])} for rank in RANKS}
    credited = {rank: credited_labels(names[rank], answer_key, rank, answer_taxonomy)
                for rank in RANKS}
    nll = {rank: np.zeros(len(T_GRID)) for rank in RANKS}
    n_cal = Counter()
    # Likely sets (likely.py) are fitted after the temperature, from each scored record's
    # compact row (its top scores, normalisers and true position; not its full row).
    kept = {rank: [] for rank in RANKS}
    # The reference-band factors (thinref.py), fitted after the species temperature from each
    # scored record's top species: its reference records, top score, normalisers, right first.
    depth_rows: list[tuple] = []
    photo_counts: list[int] = []             # photos answered per depth row, for fit_photos
    equiv = {"species": Counter(), "genus": Counter()}
    # The standard table's s.l. and complex rows at top 1/3/5/10: a level is hit at k when
    # any of the top k answers matches the truth at that level (or more strictly).
    equiv_k = {"species": Counter(), "genus": Counter()}
    # Weekly batches are lumpy (one big project, one prolific observer), so results
    # are also kept per project and per observer at genus and species.
    groups = {"project": defaultdict(Counter), "observer": defaultdict(Counter)}
    predicted: list[tuple[str, str]] = []        # species (truth, top-1), for macro-F1
    answers: list[dict] = []                     # per_record: each record's answer
    for rec in test:
        rows = rec.photo_rows[:1] if first_photo_only else rec.photo_rows
        if uses_context:
            scores = model.species_scores(vectors[rows], context_of(rec))
        else:
            scores = model.species_scores(vectors[rows])
        b = bucket_of(depth(rec.unit))
        band = standard_band(depth(rec.unit))
        if per_record:
            mine = {"observation_id": rec.observation_id, "top": {}, "_cal": {}}
            answers.append(mine)
        for rank in RANKS:
            t = truth(rec, rank)
            if not t:          # e.g. species of a one-word name: not scored at that rank
                continue
            rs = rank_scores(scores, index, rank)
            lse = likely.logsumexp_by_temperature(rs, T_GRID)
            cred = credited[rank](t, rec.species or None)
            best_cred = cred[int(np.argmax(rs[cred]))] if cred else None
            if cred:
                nll[rank] += nll_of_credited(rs, cred, lse)
                n_cal[rank] += 1
            if sets:
                kept[rank].append(likely.compact(rs, best_cred, T_GRID, lse=lse))
            if rank == "species":
                # answers sharing a key are one answer: rank deep enough to fill the table
                top = name_equiv.collapse(top_labels(rs, names[rank], 4 * deepest),
                                          answer_key)[:deepest]
                pos = name_equiv.first_credited(top, t, answer_key)
                if cred and top:
                    depth_rows.append((index.ref_count.get(top[0], 0), float(np.max(rs)), lse,
                                       pos == 0))
                    photo_counts.append(len(rows))
            else:
                top = top_labels(rs, names[rank], deepest)
                pos = top.index(t) if t in top else None
            right = (lambda k, pos=pos: pos is not None and pos < k)
            if per_record:
                mine["top"][rank] = top
                mine["_cal"][rank] = (float(np.max(rs)), float(rs[best_cred])
                                        if best_cred is not None else None, lse)
            if name_scores and rank in ("species", "genus") and top:
                match = (name_equiv.species_match if rank == "species"
                         else name_equiv.genus_match)
                eq = (name_equiv.species_match(top[0], t, synonymy=synonymy)
                      if rank == "species" and synonymy is not None else match(top[0], t))
                equiv[rank]["n"] += 1
                for k, v in eq.items():
                    equiv[rank][k] += v
                levels = EQUIV_LEVELS[rank]
                first = {lv: None for lv in levels}       # best position hit at each level
                # mycomap.org synonymy: its own column, outside the chain of levels, so the
                # s.l. and complex counts never see it
                own = rank == "species" and synonymy is not None
                first_mycomap = None
                for i, answer in enumerate(top[:max(STANDARD_K)]):
                    m = match(answer, t)
                    m["strict"] = (name_equiv.species_credit(answer, t, answer_key)
                                   if rank == "species" else answer == t)   # the answer key
                    for j, lv in enumerate(levels):
                        if first[lv] is None and any(m[x] for x in levels[:j + 1]):
                            first[lv] = i
                    if own and first_mycomap is None and (m["strict"]
                                                          or synonymy.same(answer, t)):
                        first_mycomap = i
                if own:
                    first = {**first, "mycomap": first_mycomap}
                equiv_k[rank]["n"] += 1
                for lv, pos in first.items():
                    for k in STANDARD_K:
                        equiv_k[rank][f"{lv}_top{k}"] += pos is not None and pos < k
            for key in ("all", b):
                c = tally[rank][key]
                c["n"] += 1
                c["top1"] += right(1)
                c[f"top{top_k}"] += right(top_k)
            for key in ("all", band):
                c = standard[rank][key]
                c["n"] += 1
                for k in STANDARD_K:
                    c[f"top{k}"] += right(k)
            if rank in ("genus", "species"):
                keys = [("project", p) for p in (rec.projects or ("(none)",))]
                keys.append(("observer", rec.observer or "(unknown)"))
                for kind, key in keys:
                    g = groups[kind][key]
                    g[f"{rank}_n"] += 1
                    g[f"{rank}_top1"] += right(1)
            if rank == "species":
                # macro-F1 by answer key: a credited answer is the truth's class
                key_t = name_equiv.answer_key(t, answer_key)
                predicted.append((key_t, key_t if right(1) else
                                  (name_equiv.answer_key(top[0], answer_key) if top else "")))
    out = {}
    for rank in RANKS:
        out[rank] = {k: {"n": c["n"], "top1": round(c["top1"] / c["n"], 4),
                         f"top{top_k}": round(c[f"top{top_k}"] / c["n"], 4)}
                     for k, c in tally[rank].items() if c["n"]}
    out["standard"] = {
        "k": list(STANDARD_K), "bands": [label for _, _, label in STANDARD_DEPTH],
        **{rank: {key: {"n": c["n"], **{f"top{k}": round(c[f"top{k}"] / c["n"], 4)
                                       for k in STANDARD_K}}
                  for key, c in standard[rank].items() if c["n"]}
           for rank in RANKS}}
    out["groups"] = {kind: summarise_groups(g) for kind, g in groups.items()}
    out["answer_key"] = answer_key
    if leak is not None:
        out["occurrence_leak_check"] = leak
    if name_scores:
        out["name_equivalence"] = {
            "beta": True,
            **{rank: {"n": c["n"], **{k: round(c[k] / c["n"], 4) if c["n"] else None
                                      for k in (("strict", "sl", "complex")
                                                + (("mycomap",) if synonymy is not None else ())
                                                if rank == "species" else ("strict", "sl"))}}
               for rank, c in equiv.items()}}
        out["standard_equivalence"] = {
            "beta": True, "k": list(STANDARD_K),
            **{rank: {"n": c["n"], **{lv: {f"top{k}": round(c[f"{lv}_top{k}"] / c["n"], 4)
                                           if c["n"] else None for k in STANDARD_K}
                                      for lv in EQUIV_LEVELS[rank]
                                      + (("mycomap",) if rank == "species"
                                         and synonymy is not None else ())}}
               for rank, c in equiv_k.items()}}
        if synonymy is not None:
            out["synonymy"] = synonymy.cite
    out["macro_f1"] = {"species": _round(metrics.macro_f1(*zip(*predicted)) if predicted
                                         else None), "n": len(predicted)}
    if per_image:
        out["per_image"] = per_image_scores(vectors, test, index, model)
    out["calibration"] = {
        rank: {"temperature": float(T_GRID[int(np.argmin(nll[rank]))]), "n": n_cal[rank],
               "nll": round(float(nll[rank].min() / n_cal[rank]), 4),
               "credit": credit_rule(rank, answer_key, answer_taxonomy)}
        for rank in RANKS if n_cal[rank]}
    if depth_rows and "species" in out["calibration"]:
        from . import thinref
        ti = int(np.argmin(nll["species"]))
        t_ = float(T_GRID[ti])
        out["calibration"]["species"]["depth"] = thinref.fit_depth(
            (refs, float(np.exp(best / t_ - lse_[ti])), right)
            for refs, best, lse_, right in depth_rows)
        out["calibration"]["species"]["photos"] = thinref.fit_photos(
            (n, float(np.exp(best / t_ - lse_[ti])), right)
            for n, (_, best, lse_, right) in zip(photo_counts, depth_rows))
        depth_rows = []
    for rank, cal in out["calibration"].items():
        if kept[rank]:
            ti = int(np.argmin(nll[rank]))
            rows = [likely.expand(row, ti, cal["temperature"]) for row in kept[rank]]
            kept[rank] = []                  # freed before the next rank's rows are made
            fit = likely.fit_and_check(rows)
            if fit:
                cal["sets"] = fit
    if per_record:
        for answer in answers:
            stated = {}
            for rank, (best, true_score, lse) in answer.pop("_cal").items():
                if rank not in out["calibration"]:
                    continue
                ti = int(np.argmin(nll[rank]))
                t_ = float(T_GRID[ti])
                stated[rank] = {"conf": float(np.exp(best / t_ - lse[ti])),
                                "p_true": None if true_score is None
                                else float(np.exp(true_score / t_ - lse[ti]))}
            answer["cal"] = stated
        out["per_record"] = answers
    return out


def _round(v):
    return None if v is None else round(float(v), 4)


def per_image_scores(vectors, test: list[Record], index: Index, model) -> dict:
    """Each test photo answered on its own (the per-image numbers the Picek group reports
    next to per-observation ones): top-1 per rank over photos, and species macro-F1."""
    uses_context = getattr(model, "needs_context", False)
    names = {rank: index.labels[rank] for rank in RANKS}
    tally = Counter()
    pairs: list[tuple[str, str]] = []
    for rec in test:
        for row in rec.photo_rows:
            q = vectors[[row]]
            scores = (model.species_scores(q, context_of(rec)) if uses_context
                      else model.species_scores(q))
            for rank in RANKS:
                t = truth(rec, rank)
                if not t:
                    continue
                top = top_labels(rank_scores(scores, index, rank), names[rank], 1)
                tally[f"{rank}_n"] += 1
                tally[f"{rank}_top1"] += top[:1] == [t]
                if rank == "species":
                    pairs.append((t, top[0] if top else ""))
    return {**{rank: {"n": tally[f"{rank}_n"],
                      "top1": _round(tally[f"{rank}_top1"] / tally[f"{rank}_n"])}
               for rank in RANKS if tally[f"{rank}_n"]},
            "species_macro_f1": _round(metrics.macro_f1(*zip(*pairs)) if pairs else None)}


def calibration_method(method: str) -> str:
    """Whose calibration a method uses: its own, or the one it names (`calibration_from`:
    nearest+mean+place answers exactly as nearest+mean without a place or date)."""
    return getattr(METHODS.get(method), "calibration_from", None) or method


def own_calibration_row(conn: sqlite3.Connection, backbone: str, method: str):
    """For a method that shares another's calibration (calibration_from), the newest row of
    its OWN, when MV_PLACE_CALIBRATION=own asks for it and that row was scored under the
    place setting in force (placeprior.place_setting); else None."""
    from . import placeprior
    if calibration_method(method) == method or placeprior.calibration_choice() != "own":
        return None
    setting, _ = placeprior.place_setting()
    for row in conn.execute("select id, comparison_id, report_json from eval_runs where "
                            "backbone = ? and method = ? order by id desc", (backbone, method)):
        if json.loads(row[2]).get("place_setting") == setting:
            return row
    return None


def latest_calibration(conn: sqlite3.Connection, backbone: str, method: str) -> dict | None:
    """The newest comparison's fitted temperatures for this model (or for the method whose
    calibration it shares; with MV_PLACE_CALIBRATION=own, the place method's own row of the
    place setting in force when there is one: own_calibration_row), with where they came
    from."""
    conn.executescript(SCOREBOARD_SCHEMA)
    row = own_calibration_row(conn, backbone, method)
    if row is None:
        method = calibration_method(method)
        row = conn.execute("select id, comparison_id, report_json from eval_runs "
                           "where backbone = ? and method = ? order by id desc limit 1",
                           (backbone, method)).fetchone()
    if not row:
        return None
    report = json.loads(row[2])
    cal = report.get("all_photos", {}).get("calibration")
    if not cal:
        return None
    out = {"run_id": row[0], "comparison_id": row[1],
           "temperatures": {rank: c["temperature"] for rank, c in cal.items()},
           "n": {rank: c["n"] for rank, c in cal.items()},
           "sets": {rank: c["sets"] for rank, c in cal.items() if c.get("sets")},
           # The reference-band factors (thinref.py), where the comparison fitted them.
           "depth": {rank: c["depth"] for rank, c in cal.items() if c.get("depth")},
           # The photo-count factors (thinref.py), where the comparison fitted them.
           "photos": {rank: c["photos"] for rank, c in cal.items() if c.get("photos")}}
    copied = report.get("calibration_copy")        # calcopy.py: another model's, copied
    if isinstance(copied, dict):
        out["copied"] = {k: copied.get(k) for k in ("from_backbone", "copied_at", "note")}
    return out


SCOREBOARD_SCHEMA = """
create table if not exists eval_runs (
  id              integer primary key autoincrement,
  comparison_id   text not null,       -- runs in one comparison share test and reference photos
  backbone        text not null,
  method          text not null,
  cutoff          text not null,
  test_days       integer not null,
  n_reference     integer not null,
  n_test          integer not null,
  record_set      text not null,       -- hash of the test and reference records and photos
  species_top1    real, genus_top1 real, family_top1 real,
  species_top1_first_photo real,
  report_json     text not null,
  code_version    text,
  created_at      text not null
);
"""


# Fine-tuned backbones (finetune.py) and the newest validation date they trained on.
FINETUNE_SCHEMA = """
create table if not exists finetunes (
  name            text primary key,
  base            text not null,
  trained_through text not null,
  test_days       integer not null,
  meta_json       text not null,
  created_at      text not null
);
"""


def check_not_trained_on_test(conn: sqlite3.Connection, backbones: list[str],
                              cutoff: str) -> None:
    """Refuse to score a fine-tuned model on records it may have trained on: test records
    are those validated after `cutoff`, so it must have trained on nothing later."""
    conn.executescript(FINETUNE_SCHEMA)
    for b in backbones:
        row = conn.execute("select trained_through from finetunes where name = ?",
                           (b,)).fetchone()
        if row and row[0] > cutoff:
            raise ValueError(
                f"{b} was trained on records validated up to {row[0]}, but this comparison "
                f"tests records validated after {cutoff}; its score would be inflated. "
                "Use a shorter --test-days or a model trained on less.")


def with_rows(records: list[Record], row_of: dict[int, int]) -> list[Record]:
    """Records whose photo_rows hold photo ids -> the same records with one backbone's rows."""
    return [replace(r, photo_rows=[row_of[p] for p in r.photo_rows]) for r in records]


def record_set_hash(ref: list[Record], test: list[Record]) -> str:
    h = hashlib.sha1()
    for tag, group in (("ref", ref), ("test", test)):
        for r in sorted(group, key=lambda r: r.observation_id):
            h.update(f"{tag}:{r.observation_id}:{r.unit}:{sorted(r.photo_rows)}".encode())
    return h.hexdigest()[:12]


@dataclass
class SharedSet:
    """Test and reference records every compared backbone can see, with their photos."""
    loaded: dict                 # backbone -> (photo ids, vectors)
    ref: list[Record]            # photo_rows hold photo ids
    test: list[Record]
    cutoff: str
    record_set: str
    shared_photos: int


def shared_records(conn: sqlite3.Connection, backbones: list[str], test_days: int = 28,
                   max_test: int | None = None, seed: int = 0,
                   embeddings_root=None, release=None,
                   public_reference: bool = False) -> SharedSet:
    """The records a comparison of these backbones uses: only photos all of them embedded.
    With a dataset `release`, reference = its train split and test = its val split
    (test_days is not used). `public_reference`: the reference keeps only the photos the
    public model may learn from (CC including NC, or ARR with the owner's permission;
    a record left with none drops out); the scored records are unchanged."""
    if public_reference and release is None:
        raise ValueError("a public-trainable reference needs a dataset release (--release)")
    from .embed import load_embeddings
    loaded = {}
    for b in backbones:
        root = embeddings_root / b if embeddings_root else None
        ids, vecs = load_embeddings(conn, b, root)
        if not len(ids):
            raise ValueError(f"no embeddings for {b!r}; run mv embed --backbone {b}")
        loaded[b] = (ids, vecs)
    common = set.intersection(*(set(ids.tolist()) for ids, _ in loaded.values()))
    if release is not None:
        release.check_photos_match(conn)
        ref = release.as_records("train", {p: p for p in common},
                                 public_trainable_only=public_reference)
        test = release.as_records("val", {p: p for p in common})
        cutoff = release.val_cutoff or ""
    else:
        records = load_records(conn, {p: p for p in common})      # photo_rows hold photo ids
        ref, test, cutoff = split_by_time(records, test_days)
    if max_test and len(test) > max_test:
        rng = np.random.default_rng(seed)
        test = [test[i] for i in sorted(rng.choice(len(test), max_test, replace=False))]
    return SharedSet(loaded, ref, test, cutoff, record_set_hash(ref, test), len(common))


def top1(res: dict, rank: str):
    return res.get(rank, {}).get("all", {}).get("top1")


def save_run(conn: sqlite3.Connection, comparison_id: str, backbone: str, method: str,
             shared: SharedSet, test_days: int, all_photos: dict, first_photo: dict,
             extra: dict | None = None) -> dict:
    """One scoreboard row. `first_photo` may be {} for models that have no such variant."""
    conn.executescript(SCOREBOARD_SCHEMA)
    report = {"backbone": backbone, "method": method, "all_photos": all_photos,
              "first_photo_only": first_photo, **(extra or {})}
    with conn:
        conn.execute(
            "insert into eval_runs (comparison_id, backbone, method, cutoff, test_days, "
            "n_reference, n_test, record_set, species_top1, genus_top1, family_top1, "
            "species_top1_first_photo, report_json, code_version, created_at) "
            "values (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (comparison_id, backbone, method, shared.cutoff, test_days, len(shared.ref),
             len(shared.test), shared.record_set, top1(all_photos, "species"),
             top1(all_photos, "genus"), top1(all_photos, "family"),
             top1(first_photo, "species"), json.dumps(report), config.code_version(),
             datetime.now(timezone.utc).isoformat(timespec="seconds")))
    return report


def compare(conn: sqlite3.Connection, backbones: list[str], methods: list[str] | None = None,
            test_days: int = 28, max_test: int | None = None, seed: int = 0,
            embeddings_root=None, name_scores: bool = False, sets: bool = True,
            per_image: bool = False, into: str | None = None, release=None,
            shared: "SharedSet | None" = None, extra: dict | None = None,
            public_reference: bool = False, answer_key: str | None = None,
            answer_taxonomy=None, twin_groups: dict | None = None, twins_cite: dict | None = None,
            no_twins: bool = False, synonymy=None, log=print) -> dict:
    """Evaluate every backbone x method on the same records and photos; save to the scoreboard.

    `synonymy` (name_equiv.Synonymy, with `name_scores`): every row's name scores add the
    species "mycomap" column and cite the snapshot (evaluate); refused without name_scores.

    `twin_groups` (twins.read: {observation_id: specimen}) groups MO/iNat cross-posts as one
    specimen for the record-grouped methods (twins.is_grouped), which are refused without it
    unless `no_twins` says so; every such run's report names the file (`twins_cite`).

    Only photos embedded by every backbone count, so no model is judged on photos
    another could not see. `sets` (likely.py) are fitted on the all-photos pass only:
    nothing reads a first-photo fit.

    `into`: add the runs to that saved comparison instead of starting a new one (a method
    built after it ran, or a rerun for the standard summary), replacing any run of the same
    backbone and method there. Refused unless today's manifest rebuilds exactly its records
    (record set, cutoff, number of test records), so every row of a comparison stays
    measured on the same records.

    `shared`: the records and photos to use, built elsewhere (a dataset release's splits:
    replications/fungitastic/release_eval.py) instead of the newest-weeks split; `extra`
    is added to every row's report (e.g. the release cited).

    `public_reference` (with a release): the reference keeps only public-trainable photos
    (shared_records); every row's report says "reference": "public_trainable".
    """
    methods = methods or ["nearest"]
    if synonymy is not None and not name_scores:
        raise ValueError("the mycomap.org synonymy column is a name score: add --name-scores")
    from . import twins as twins_mod
    grouped = [m for m in methods if twins_mod.is_grouped(m)]
    if grouped and twin_groups is None and not no_twins:
        raise ValueError(f"{', '.join(grouped)} score by specimen: give the cross-post twin "
                         "groups (--twins FILE, mv twin-groups), or --no-twins to score them "
                         "with every record its own specimen")
    for m in methods:
        if m not in METHODS:
            raise ValueError(f"unknown method {m!r}: {', '.join(METHODS)}")
    if into:
        conn.executescript(SCOREBOARD_SCHEMA)
        saved = conn.execute("select record_set, cutoff, n_test, test_days from eval_runs "
                             "where comparison_id = ? limit 1", (into,)).fetchone()
        if saved is None:
            raise ValueError(f"no comparison {into} on the scoreboard")
        if max_test:
            raise ValueError("--into rebuilds a saved comparison's records: no sampling")
        test_days = saved[3]
    if shared is not None and (into or release is not None):
        raise ValueError("a prebuilt record set takes no --into or --release")
    if release is not None:
        extra = {**(extra or {}), "dataset_release": release.cite()}
    if public_reference:
        if shared is not None:
            raise ValueError("a prebuilt record set takes no public_reference")
        extra = {**(extra or {}), "reference": "public_trainable"}
    shared = shared or shared_records(conn, backbones, test_days, max_test, seed,
                                      embeddings_root, release=release,
                                      public_reference=public_reference)
    check_not_trained_on_test(conn, list(shared.loaded), shared.cutoff)
    ref, test = shared.ref, shared.test
    if into:
        now = (shared.record_set, shared.cutoff, len(test))
        if now != tuple(saved[:3]):
            raise ValueError(f"comparison {into} was measured on other records (record set "
                             f"{saved[0][:12]}, cutoff {saved[1]}, {saved[2]} test records; "
                             f"today {now[0][:12]}, {now[1]}, {now[2]}): run a new comparison")
        comparison_id = into
    else:
        comparison_id = (datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-"
                         + shared.record_set[:6])
    runs = []
    # Species per depth band in this reference (the Results heatmap's companion), saved with
    # every row: the same reference for all of them.
    ref_species = reference_species(ref, answer_key)
    for b, (ids, vecs) in shared.loaded.items():
        row_of = {int(p): i for i, p in enumerate(ids.tolist())}
        ref_b, test_b = with_rows(ref, row_of), with_rows(test, row_of)
        for m in methods:
            if not method_applies(m, b):
                log(f"  {b} / {m}: skipped ({m} works only with a classifier of its own)")
                continue
            log(f"  {b} / {m}: {len(test):,} test records against {len(ref):,}")
            spec = (twins_mod.specimen_of(twin_groups, ref_b)
                    if twin_groups is not None and twins_mod.is_grouped(m) else None)
            fitted = fit_method(vecs, ref_b, m, backbone=b, specimen_of=spec)
            row_extra = {**(extra or {}), "reference_species": ref_species,
                         **(getattr(fitted[1], "scoreboard_extra", lambda: None)() or {})}
            if twins_mod.is_grouped(m):
                row_extra["twins"] = ({**(twins_cite or {}), "records_grouped": len(spec)}
                                      if spec is not None else None)
            all_photos = evaluate(vecs, ref_b, test_b, method=m, fitted=fitted,
                                  name_scores=name_scores, sets=sets, per_image=per_image,
                                  answer_key=answer_key, answer_taxonomy=answer_taxonomy,
                                  synonymy=synonymy)
            first = evaluate(vecs, ref_b, test_b, method=m, first_photo_only=True, fitted=fitted,
                             sets=False, answer_key=answer_key)
            if into:           # replaced only once its successor is ready to be saved
                with conn:
                    conn.execute("delete from eval_runs where comparison_id = ? and "
                                 "backbone = ? and method = ?", (into, b, m))
            runs.append(save_run(conn, comparison_id, b, m, shared, test_days, all_photos, first,
                                 row_extra or None))
    return {"comparison_id": comparison_id, "cutoff": shared.cutoff, "test_days": test_days,
            **({"dataset_release": release.cite()} if release is not None else {}),
            **({"synonymy": synonymy.cite} if synonymy is not None else {}),
            "reference": "public_trainable" if public_reference else "every included photo",
            "reference_records": len(ref), "test_records": len(test),
            "test_multi_photo_share": round(sum(len(r.photo_rows) > 1 for r in test)
                                            / max(1, len(test)), 3),
            "shared_photos": shared.shared_photos, "record_set": shared.record_set,
            "backbones": list(shared.loaded), "runs": runs}


def calibrate_sets(conn: sqlite3.Connection, comparison_id: str, backbone: str | None = None,
                   method: str | None = None, embeddings_root=None, log=print) -> list[dict]:
    """Add likely-set fits (likely.py) to a comparison saved before they existed, in its
    own rows: same comparison, same records, nothing else changed. Refuses when the
    records have changed since, or when re-scoring them does not give the published
    accuracy and temperature (then something else changed, and mv compare should run)."""
    conn.executescript(SCOREBOARD_SCHEMA)
    rows = conn.execute("select id, backbone, method, test_days, record_set, species_top1, "
                        "report_json from eval_runs where comparison_id = ? and backbone not "
                        "like 'external:%' order by id", (comparison_id,)).fetchall()
    rows = [r for r in rows if (backbone is None or r[1] == backbone)
            and (method is None or r[2] == method)]
    if not rows:
        raise ValueError(f"no rows to calibrate in comparison {comparison_id}")
    shared = shared_records(conn, comparison_backbones(conn, comparison_id), rows[0][3],
                            embeddings_root=embeddings_root)
    if shared.record_set != rows[0][4]:
        raise RuntimeError(f"the records of comparison {comparison_id} have changed since it "
                           "ran; run mv compare again instead")
    done = []
    for run_id, b, m, _days, _set, species_top1, report_json in rows:
        ids, vecs = shared.loaded[b]
        row_of = {int(p): i for i, p in enumerate(ids.tolist())}
        ref_b, test_b = with_rows(shared.ref, row_of), with_rows(shared.test, row_of)
        log(f"  {b} / {m}: {len(test_b):,} test records")
        # re-scored by the rule the comparison was published with (before the answer key
        # existed: exact names)
        rule = json.loads(report_json)["all_photos"].get("answer_key", "exact")
        res = evaluate(vecs, ref_b, test_b, method=m, fitted=fit_method(vecs, ref_b, m, b),
                       answer_key=rule)
        if species_top1 is not None and abs(top1(res, "species") - species_top1) > 1e-4:
            raise RuntimeError(f"{b} / {m} scores {top1(res, 'species')} at species now, "
                               f"{species_top1} when published; run mv compare again")
        report = json.loads(report_json)
        cal = report["all_photos"].setdefault("calibration", {})
        for rank, new in res["calibration"].items():
            old = cal.get(rank)
            if old and abs(old["temperature"] - new["temperature"]) > 1e-9:
                raise RuntimeError(f"{b} / {m}: the {rank} temperature differs from the "
                                   "published one; run mv compare again")
            if old is not None and new.get("sets"):
                old["sets"] = new["sets"]
        with conn:
            conn.execute("update eval_runs set report_json = ? where id = ?",
                         (json.dumps(report), run_id))
        done.append({"backbone": b, "method": m,
                     "sets": {rank: c.get("sets") for rank, c in cal.items()}})
    return done


def comparison_backbones(conn: sqlite3.Connection, comparison_id: str) -> list[str]:
    """The local backbones a saved comparison used (external baselines excluded)."""
    conn.executescript(SCOREBOARD_SCHEMA)
    rows = conn.execute("select distinct backbone from eval_runs where comparison_id = ? "
                        "and backbone not like 'external:%'", (comparison_id,)).fetchall()
    return [r[0] for r in rows]


SCOREBOARD_COLUMNS = ["id", "comparison_id", "backbone", "method", "cutoff", "test_days",
                      "n_reference", "n_test", "record_set", "species_top1", "genus_top1",
                      "family_top1", "species_top1_first_photo", "code_version", "created_at"]


def scoreboard(conn: sqlite3.Connection, comparison_id: str | None = None) -> list[dict]:
    """Saved runs, newest comparison first, best species top-1 first within it."""
    conn.executescript(SCOREBOARD_SCHEMA)
    # A calibration copied from another model (calcopy.py) is not a run: never listed.
    where, params = "where json_extract(report_json, '$.calibration_copy') is null", ()
    if comparison_id:
        where, params = where + " and comparison_id = ?", (comparison_id,)
    rows = conn.execute(
        f"select {', '.join(SCOREBOARD_COLUMNS)}, "
        "json_extract(report_json, '$.dataset_release.dataset_release'), "
        "json_extract(report_json, '$.dataset_release.draft') from eval_runs "
        f"{where} order by comparison_id desc, species_top1 desc", params).fetchall()
    # dataset_release: the frozen release a run was measured on (None: the live manifest, or a
    # draft), so the Results page can put pre-release comparisons under development history.
    return [{**dict(zip(SCOREBOARD_COLUMNS, r)),
             "dataset_release": None if r[-1] else r[-2]} for r in rows]


def run_row(conn: sqlite3.Connection, run_id: int) -> dict | None:
    """One run's scoreboard row (as scoreboard() lists it), or None."""
    conn.executescript(SCOREBOARD_SCHEMA)
    row = conn.execute("select comparison_id from eval_runs where id = ?", (run_id,)).fetchone()
    if not row:
        return None
    return next((r for r in scoreboard(conn, row[0]) if r["id"] == run_id), None)


def run_report(conn: sqlite3.Connection, run_id: int) -> dict | None:
    conn.executescript(SCOREBOARD_SCHEMA)
    row = conn.execute("select report_json from eval_runs where id = ?", (run_id,)).fetchone()
    return json.loads(row[0]) if row else None


def format_report(report: dict) -> str:
    return json.dumps(report, indent=2)
