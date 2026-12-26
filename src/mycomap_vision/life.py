"""What living thing is this? Names for anything a photo can show, not only fungi
(POST /api/v1/identify/life, docs/life.md).

No model of ours does this. BioCLIP 2.5 learned pictures of life together with their names, so
a photo's FROZEN BioCLIP 2.5 vector can be compared with the text vector of every name. The
fine-tuned fungus model computes that vector from its own pass
(models.FinetunedBackbone.encode_base), so nothing more is loaded beside it and no fungus
answer can change.

From the photos to an answer:

1. Names of one species count once, at their best score; several photos of one thing are
   averaged.
2. Place, when the caller gives a state or province: a species loses chance by the log of its
   iNaturalist records there beside the most recorded one, down to a floor. None is ruled out.
3. The chances are summed up the tree of names. The answer is the finest rank whose chance
   reaches the bar for its kind of life, and never finer than that kind has been shown to bear
   (`finest`): a slime mold is named to family.
4. The likeliest genus is always given, marked sure or not, and five species, likeliest first
   (Steve, 2026-12-16: "it should report likely genus X and then show species as well").
5. A name iNaturalist is confident of and the answer doesn't give is set beside it
   (`second_opinion`), as for fungi. It never changes the answer.

The chances are given only to a caller that asks for them (`chances`; Steve, 2026-12-26, for the
app's Ecology form). Measured on 2026-12-16, they were too high once the place was used (75%
stated, 69% right). A fungus never has one here (Steve, 2026-12-26: "hide the percentages for
mushrooms"): the fungus answers state their own, calibrated.

The list is made from the measurement's own files by `build` and is not in this repo or in a
release: it is a folder of its own (MV_LIFE_DIR). It holds names and counts of records by state,
never a photo, a person or a location.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .trees import BASE, unit

MAX_PHOTOS = 5                    # of one thing
TOP = 5                           # species listed
MIN_RECORDS = 10                  # fewer: "rarely or never recorded there", as trees.py says it
CARD_FILE, TABLE_FILE, VECTOR_FILE, TAXA_FILE = "life.json", "life.npz", "vectors.npy", "taxa.tsv"
FORMAT = 1

RANKS = ("species", "genus", "family", "order", "class", "phylum", "kingdom")
# The kinds of life told apart, each with bars of its own.
PLANT, MOSS, LICHEN, FUNGUS, SLIME, INSECT, SPIDER, ANIMAL, OTHER = KINDS = (
    "plant", "moss_or_liverwort", "lichen", "fungus", "slime_mold", "insect", "spider",
    "animal", "other")
OFF = 2.0                         # a bar no chance reaches
SPECIES, GENUS = 0, 1             # into RANKS

UNSURE = "Not sure from these photos. The closest names are below."
USE_FUNGUS = ("This looks like a fungus. POST /identify compares it with DNA-verified fungi and "
              "says how sure it is.")


@dataclass
class Rule:
    """How scores become an answer, with a place or without one (tune.py of the measurement)."""
    temperature: float
    at: dict[str, list[float]]    # kind -> the least chance at each of RANKS
    weight: float = 0.0           # place: what ten-fold fewer records costs
    floor: float = 0.0            # and the most it costs

    def bars(self) -> np.ndarray:
        """(kinds, ranks)"""
        return np.array([self.at[k] for k in KINDS], dtype=np.float32)


@dataclass
class LifeIdentifier:
    vectors: np.ndarray           # (names, dim) unit length, float16; may be memory-mapped
    name_of: np.ndarray           # (names,) the species each name belongs to
    lines: np.ndarray             # (species, 7) taxon ids at RANKS, 0 where there is none. A
                                  # species 0 can't be answered; its chance counts above it
    kind: np.ndarray              # (species,) index into KINDS
    finest: np.ndarray            # (species,) the finest rank, into RANKS, it may be named to
    taxa: dict[int, tuple[str, str | None]]     # id -> (name, common name)
    regions: dict[str, str]       # code -> name
    counts: tuple[np.ndarray, np.ndarray, np.ndarray]   # region number, species, records
    scale: float
    plain: Rule
    placed: Rule
    card: dict                    # what the list is, for the answer's `model` and the docs

    def __post_init__(self):
        if len(self.vectors) != len(self.name_of):
            raise ValueError("the name list and its vectors don't match; build them again")
        n = len(self.lines)
        if not len(self.kind) == len(self.finest) == n or self.name_of.max(initial=-1) >= n:
            raise ValueError("the name list is incomplete; build it again")
        # Every taxon of a rank: its id, which species are in it, its kind and how finely its
        # species may be named. One of mixed kinds takes the bars of most of its species.
        self._ids, self._in, self._kind, self._finest = [], [], [], []
        for r in range(len(RANKS)):
            ids, at = ((self.lines[:, 0], np.arange(n)) if r == 0
                       else np.unique(self.lines[:, r], return_inverse=True))
            votes = np.zeros((len(ids), len(KINDS)), np.int64)
            np.add.at(votes, (at, self.kind), 1)
            least = np.full(len(ids), len(RANKS))
            np.minimum.at(least, at, self.finest)
            self._ids.append(ids)
            self._in.append(at)
            self._kind.append(votes.argmax(axis=1))
            self._finest.append(least)
        self._codes = {c: i for i, c in enumerate(self.regions)}

    @classmethod
    def load(cls, root: Path) -> "LifeIdentifier":
        """The list `build` wrote. ValueError when it is of another format, model or build."""
        card = json.loads((root / CARD_FILE).read_text(encoding="utf-8"))
        if card.get("format") != FORMAT or card.get("base") != BASE:
            raise ValueError(f"{root} holds a name list this version can't read")
        vectors = np.load(root / VECTOR_FILE, mmap_mode="r", allow_pickle=False)
        taxa = {}
        with (root / TAXA_FILE).open(encoding="utf-8") as f:
            for line in f:
                i, name, common = line.rstrip("\n").split("\t")
                taxa[int(i)] = (name, common or None)
        with np.load(root / TABLE_FILE, allow_pickle=False) as f:
            return cls(vectors, f["name_of"], f["lines"], f["kind"], f["finest"], taxa,
                       card["regions"], (f["region"], f["seen_species"], f["seen"]),
                       float(card["scale"]), Rule(**card["plain"]), Rule(**card["placed"]),
                       card["about"])

    # --- scores ---------------------------------------------------------------------------

    def scores(self, base_vectors: np.ndarray, chunk: int = 32768) -> np.ndarray:
        """(species,): how well each species' best name matches the photos, averaged. The
        half-precision vectors are widened a chunk at a time."""
        import torch
        q = torch.from_numpy(unit(np.atleast_2d(base_vectors)))
        out = torch.empty(len(q), len(self.vectors))
        for a in range(0, len(self.vectors), chunk):
            part = torch.from_numpy(np.array(self.vectors[a:a + chunk])).float()
            out[:, a:a + chunk] = q @ part.T
        best = torch.full((len(q), len(self.lines)), -1.0)
        at = torch.from_numpy(self.name_of.astype(np.int64)).expand(len(q), -1)
        best.scatter_reduce_(1, at, out, "amax")
        return self.scale * best.mean(dim=0).numpy()

    def records(self, region: str) -> np.ndarray:
        """(species,): iNaturalist records there."""
        where, species, seen = self.counts
        mine = where == self._codes[region]
        return np.bincount(species[mine], weights=seen[mine], minlength=len(self.lines))

    def chances(self, scores: np.ndarray, records: np.ndarray | None, rule: Rule) -> list[np.ndarray]:
        """Each rank's taxa with their chances: the sum of the species inside."""
        z = scores / rule.temperature
        if records is not None:
            known = np.log1p(records)
            z = z + np.maximum(rule.weight * (known - known.max(initial=0.0)), -rule.floor)
        p = np.exp(z - z.max())
        p = p / p.sum()
        return [p] + [np.bincount(self._in[r], weights=p, minlength=len(self._ids[r]))
                      for r in range(1, len(RANKS))]

    # --- the answer -----------------------------------------------------------------------

    def chance_of(self, chances: list[np.ndarray], rank: int, tid: int) -> dict:
        """{"chance"} of one taxon, as stated: 0 to 1, to three places. Empty for a fungus (the
        module's note); lichens are a kind of their own and have one."""
        at = np.flatnonzero(self._ids[rank] == tid)
        if KINDS[self._kind[rank][at[0]]] == FUNGUS:
            return {}
        return {"chance": round(min(1.0, float(chances[rank][at].sum())), 3)}

    def decide(self, chances: list[np.ndarray], rule: Rule) -> dict | None:
        """The finest rank the photos support, or None."""
        bars = rule.bars()
        for r, rank in enumerate(RANKS):
            p = np.where(self._ids[r] > 0, chances[r], -1.0)
            i = int(p.argmax())
            if p[i] >= bars[self._kind[r][i], r] and r >= self._finest[r][i]:
                return {"rank": rank, **self.taxon(int(self._ids[r][i])),
                        "kind": KINDS[self._kind[r][i]]}
        return None

    def given(self, chances: list[np.ndarray], *named: dict | None) -> list[str]:
        """The names the answer gives, as the fungus answers count them: those it states and
        every species and genus at inat_suggest.GIVEN_AT or more."""
        from .inat_suggest import GIVEN_AT
        ids = {t["inat_taxon_id"] for t in named if t}
        for r in (SPECIES, GENUS):
            ids |= set(self._ids[r][chances[r] >= GIVEN_AT].tolist())
        return sorted(self.taxa[i][0] for i in ids if i > 0)

    def likely_genus(self, chances: list[np.ndarray], rule: Rule,
                     answer: dict | None) -> dict | None:
        """The genus of the species answered, else the likeliest one. `sure` when it reaches
        the bar for its kind and that kind may be named so finely."""
        if answer and answer["rank"] == "species":
            row = int(np.flatnonzero(self.lines[:, SPECIES] == answer["inat_taxon_id"])[0])
            tid = int(self.lines[row, GENUS])
            return {**self.taxon(tid), "sure": True} if tid else None
        p = np.where(self._ids[GENUS] > 0, chances[GENUS], -1.0)
        i = int(p.argmax())
        if p[i] <= 0:
            return None
        return {**self.taxon(int(self._ids[GENUS][i])),
                "sure": bool(p[i] >= rule.bars()[self._kind[GENUS][i], GENUS]
                             and self._finest[GENUS][i] <= GENUS)}

    def taxon(self, tid: int) -> dict:
        name, common = self.taxa[tid]
        return {"name": name, "common_name": common, "inat_taxon_id": tid}

    def identify(self, base_vectors: np.ndarray, region: str | None = None,
                 with_chances: bool = False) -> dict:
        """The answer for the photos of one thing: {"summary", "answer", "likely_genus",
        "suggestions", "message", "hint", "region"}, and for the caller to take out, "given"
        (what second_opinion leaves out) and "names_compared". `with_chances` adds a `chance` to
        every name but a fungus's; without it none is stated (the module's note)."""
        if region is not None and region not in self.regions:
            raise ValueError(f"unknown state or province {region!r}")
        rule = self.plain if region is None else self.placed
        records = None if region is None else self.records(region)
        chances = self.chances(self.scores(base_vectors), records, rule)
        answer = self.decide(chances, rule)
        genus = self.likely_genus(chances, rule, answer)
        p = np.where(self._ids[0] > 0, chances[0], -1.0)
        listed = [int(i) for i in np.argsort(-p, kind="stable")[:TOP] if p[i] > 0]
        suggestions = [{**self.taxon(int(self._ids[0][i])), "kind": KINDS[self.kind[i]],
                        "recorded_there": (None if records is None
                                           else bool(records[i] >= MIN_RECORDS))}
                       for i in listed]
        if with_chances:
            if answer:
                answer |= self.chance_of(chances, RANKS.index(answer["rank"]),
                                         answer["inat_taxon_id"])
            if genus:
                genus |= self.chance_of(chances, GENUS, genus["inat_taxon_id"])
            for s in suggestions:
                s |= self.chance_of(chances, SPECIES, s["inat_taxon_id"])
        # What it looks like decides the hint, also when no rank is sure.
        kind = answer["kind"] if answer else (suggestions[0]["kind"] if suggestions else None)
        message = UNSURE if answer is None else None
        return {"summary": summary(answer, genus), "answer": answer, "likely_genus": genus,
                "suggestions": suggestions, "message": message,
                "given": self.given(chances, answer, genus),
                "hint": USE_FUNGUS if kind == FUNGUS else None,
                "region": region, "names_compared": int((self._ids[0] > 0).sum())}


def called(taxon: dict) -> str:
    """"Asclepias (milkweeds)" """
    return taxon["name"] + (f" ({taxon['common_name']})" if taxon["common_name"] else "")


def summary(answer: dict | None, genus: dict | None) -> str:
    """The answer in a sentence: the genus first."""
    said = []
    if genus:
        said.append(f"Likely genus {called(genus)}{'' if genus['sure'] else ', not certain'}.")
    if answer and answer["rank"] == "species":
        said.append(f"Likely species {called(answer)}.")
    elif answer and answer["rank"] != "genus":
        said.append(f"Sure only of the {answer['rank']}: {called(answer)}.")
    return " ".join(said) or UNSURE


# --- iNaturalist beside it --------------------------------------------------------------------

def second_opinion(bodies: list[dict | None], given: list[str], answer: dict | None = None,
                   genus: dict | None = None) -> dict:
    """What iNaturalist suggests for the same photos that the answer doesn't `given`: confident
    disagreements only, by the fungus answers' own rules (inat_suggest.py: 70 or more, the best
    over the photos, no genus of a species already given, three at most; Steve, 2026-12-16:
    "as with fungi ... only be highlighted if it disagrees"). `score` is iNaturalist's own,
    0 to 100. No names when it agrees or isn't sure.

    `agrees_on` tells those two apart: "species" or "genus" when iNaturalist is as confident of
    the species answered, or of the likely genus; None otherwise.

    `bodies` are mycomap.org's answers for each photo, asked for in full: its own `candidates`
    hold fungi only."""
    from . import inat_suggest as inat
    asked = [b if not isinstance(b, dict) else
             {**b, "candidates": [c for c in (b.get("full_response") or {}).get("results") or []
                                  if c.get("rank") in ("species", "genus")]}
             for b in bodies]
    merged = inat.merge(asked)
    if merged is None:
        status = "not_connected" if inat.connect_needed(bodies) else "unavailable"
        return {"source": "iNaturalist", "status": status, "agrees_on": None, "names": []}
    show_at, _ = inat.thresholds(merged)
    sure = {c["taxon_id"] for b in asked if isinstance(b, dict) and b.get("status") == "ok"
            for c in b["candidates"] if c["score"] >= show_at}
    agrees = ("species" if answer and answer["rank"] == "species"
              and answer["inat_taxon_id"] in sure
              else "genus" if genus and genus["inat_taxon_id"] in sure else None)
    return {"source": "iNaturalist", "status": "ok", "agrees_on": agrees, "names": [
        {"rank": c["rank"], "name": c["name"], "inat_taxon_id": c["taxon_id"],
         "score": c["score"], "label": c["label"]}
        for c in inat.lines(merged, {inat.name_key(n) for n in given})]}


# --- making the list ------------------------------------------------------------------------

# iNaturalist taxa that tell the kinds apart, the narrower first.
_KIND_OF = ((311249, MOSS), (64615, MOSS), (56327, MOSS), (47126, PLANT), (54743, LICHEN),
            (47170, FUNGUS), (47686, SLIME), (47158, INSECT), (47118, SPIDER), (1, ANIMAL))
# The measurement's names for them.
_MEASURED = {PLANT: "plants", MOSS: "mosses and liverworts", LICHEN: "lichens", FUNGUS: "fungi",
             SLIME: "slime molds", INSECT: "insects", SPIDER: "spiders",
             ANIMAL: "other animals", OTHER: "other life"}
# How finely each kind may be named: the finest rank that met the measurement's target (species
# right 9 times in 10, higher ranks 95 in 100) and that a fifth of its photos reached.
_FINEST = {PLANT: 1, MOSS: 0, LICHEN: 1, FUNGUS: 1, SLIME: 2, INSECT: 0, SPIDER: 0, ANIMAL: 0,
           OTHER: 3}
BEES_AND_WASPS, ANTS = 47201, 47336      # an order named to family, its ants to genus


def kind_of(ancestors: set[int]) -> str:
    return next((k for t, k in _KIND_OF if t in ancestors), OTHER)


def finest_of(tid: int, ancestors: set[int], kind: str, trees: set[int]) -> int:
    if tid in trees:                     # treebarkid.com's list, measured by itself
        return 0
    if BEES_AND_WASPS in ancestors:
        return 1 if ANTS in ancestors else 2
    return _FINEST[kind]


def build(measured: Path, out: Path, which: str = "here") -> dict:
    """The folder the server reads, from the measurement's own (tools/ecology_names, its
    data/ecology-names): `which` is "here" (species recorded in the US or Canada) or "full"
    (every name). Reads names, taxa and counts only."""
    import csv
    import gzip
    import io
    import zipfile

    from .trees import DATA, LIST_FILE
    work = measured / "work"
    listed = json.loads((DATA / LIST_FILE).read_text(encoding="utf-8"))
    trees = {t["id"] for t in listed["trees"]}
    with np.load(work / "list.npz") as f:
        leaf, us_ca = f["leaf"], f["us_ca"]
    rows = np.flatnonzero(np.isin(leaf[:, 0], us_ca) if which == "here" else leaf[:, 6] > 0)
    leaf = leaf[rows]
    # A name iNaturalist lacks is a species of its own, so its chance still counts above it.
    key = np.where(leaf[:, 0] > 0, leaf[:, 0], -1 - np.arange(len(leaf)))
    _, first, name_of = np.unique(key, return_index=True, return_inverse=True)
    lines = leaf[first]

    taxa, above = {}, {}
    wanted = set(np.unique(lines).tolist()) - {0}
    with gzip.open(next((measured / "inat-taxonomy").glob("taxa-*.csv.gz")), "rt",
                   encoding="utf-8") as f:
        next(f)
        for line in f:
            i, ancestors, _, _, name, _ = line.rstrip("\n").split("\t")
            if int(i) in wanted:
                taxa[int(i)] = name
                above[int(i)] = {int(i), *(int(x) for x in ancestors.split("/") if x)}
    common: dict[int, str] = {}
    with zipfile.ZipFile(measured / "inat-taxonomy/inaturalist-taxonomy.dwca.zip") as z:
        for r in csv.DictReader(io.TextIOWrapper(z.open("VernacularNames-english.csv"), "utf-8")):
            if int(r["id"]) in wanted:
                common.setdefault(int(r["id"]), " ".join(r["vernacularName"].split()))
    lost = wanted - set(taxa)
    if lost:
        raise ValueError(f"{len(lost)} taxa of the list are not in the taxonomy file")

    nearest = [next((int(t) for t in line if t), 0) for line in lines]
    kinds = [kind_of(above.get(t, set())) for t in nearest]
    finest = np.array([finest_of(int(line[0]), above.get(t, set()), k, trees)
                       for line, t, k in zip(lines, nearest, kinds)], np.int8)

    # The tree list has no Hawaii: none of its trees were counted there.
    regions = dict(sorted({**listed["regions"], "HI": "Hawaii"}.items(), key=lambda r: r[1]))
    codes = {c: i for i, c in enumerate(regions)}
    with np.load(work / "place_counts.npz") as f:
        taxon, region, seen = f["taxon"], f["region"], f["seen"]
    at = {int(t): i for i, t in enumerate(lines[:, 0]) if t}
    # A subspecies' records are its species'.
    ids = np.unique(taxon)
    species_of = _species_of(measured, set(ids.tolist()))
    column = np.array([at.get(species_of.get(int(t), 0), -1) for t in ids])[
        np.searchsorted(ids, taxon)]
    where = np.array([codes.get(str(r), -1) for r in np.unique(region)])[
        np.searchsorted(np.unique(region), region)]
    keep = (column >= 0) & (where >= 0) & (seen > 0)
    pair = where[keep].astype(np.int64) * len(lines) + column[keep]
    pairs, back = np.unique(pair, return_inverse=True)
    total = np.bincount(back, weights=seen[keep]).astype(np.int64)

    chosen = json.loads((work / "choices.json").read_text(encoding="utf-8"))

    def rule(label: str) -> dict:
        c = chosen[label]
        _, weight, floor = c["place"] or (None, 0.0, 0.0)
        return {"temperature": c["temp"], "weight": weight, "floor": floor,
                "at": {k: c["at"][_MEASURED[k]] for k in KINDS}}
    out.mkdir(parents=True, exist_ok=True)
    source = np.load(work / "vectors.f16.npy", mmap_mode="r", allow_pickle=False)
    if len(source) != len(np.load(work / "list.npz")["leaf"]):
        raise ValueError("the measurement's list and vectors don't match")
    half = np.lib.format.open_memmap(out / VECTOR_FILE, mode="w+", dtype=np.float16,
                                     shape=(len(rows), source.shape[1]))
    for a in range(0, len(rows), 32768):
        half[a:a + 32768] = unit(source[rows[a:a + 32768]])
    half.flush()
    del half
    np.savez(out / TABLE_FILE, name_of=name_of.astype(np.int32), lines=lines.astype(np.int64),
             kind=np.array([KINDS.index(k) for k in kinds], np.int8), finest=finest,
             region=(pairs // len(lines)).astype(np.int16),
             seen_species=(pairs % len(lines)).astype(np.int32), seen=total)
    with (out / TAXA_FILE).open("w", encoding="utf-8", newline="\n") as f:
        for t in sorted(taxa):
            f.write(f"{t}\t{taxa[t]}\t{common.get(t, '')}\n")
    about = {"names": int(len(rows)), "species": int((lines[:, 0] > 0).sum()),
             "covers": ("species recorded in the United States or Canada" if which == "here"
                        else "species worldwide"), "taxonomy": "iNaturalist"}
    card = {"format": FORMAT, "base": BASE, "scale": 98.8644790649414, "regions": regions,
            "plain": rule(which), "placed": rule(f"{which}+place"), "about": about}
    (out / CARD_FILE).write_text(json.dumps(card, indent=1), encoding="utf-8")
    return about


def _species_of(measured: Path, wanted: set[int]) -> dict[int, int]:
    """The species each taxon is, or is part of; nothing for a genus or above."""
    import gzip
    ranks, ancestors = {}, {}
    with gzip.open(next((measured / "inat-taxonomy").glob("taxa-*.csv.gz")), "rt",
                   encoding="utf-8") as f:
        next(f)
        for line in f:
            i, anc, _, rank, _, _ = line.rstrip("\n").split("\t")
            if rank == "species":
                ranks[int(i)] = True
            if int(i) in wanted:
                ancestors[int(i)] = [int(i), *reversed([int(x) for x in anc.split("/") if x])]
    return {t: s for t, line in ancestors.items()
            if (s := next((x for x in line if x in ranks), 0))}
