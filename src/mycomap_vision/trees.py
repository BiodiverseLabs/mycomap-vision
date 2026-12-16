"""Which tree is this? Tree identification for treebarkid.com (POST /api/trees/identify).

There is no tree model. BioCLIP 2.5 is a CLIP model trained on the tree of life, so its text
tower can name a tree from bark or leaves without any training of ours: each photo's FROZEN
BioCLIP 2.5 vector is compared with text vectors of names. The fine-tuned fungus model
computes that vector from its own pass (models.FinetunedBackbone.encode_base), so a tree
answer needs no second model in memory and cannot change a fungus answer.

Two lists of names are compared at once: the trees of the United States and Canada
(`tree_list/trees.json`), and every other plant, fungus and animal that is at all often
recorded there (`tree_list/others.tsv`), so a photo that is not of a tree comes back as "not
a tree", with the name of what it looks like.

What stands between the vector and an answer, in order:

- What is pictured. A photo of a person or a thing (THINGS) is left out, and so is one that
  shows something else living beside photos that do show a tree: a mushroom at its foot.
- Trees come first (PLANT_DOWN, OTHER_DOWN, RECORDS_WEIGHT, OTHER_PLACE). Whoever asks is looking at a
  tree, and bark carries lichens and moss: other living things are marked down, the rarely
  recorded ones more.
- Place, when the caller gives a state or province. The fewer iNaturalist records a tree has
  there beside the commonest one, the more it is marked down (`place`), never ruled out.
- The rank the photos support (`decide`): the species, else its group (the red oaks), else
  its genus, else no name. The closest names are always listed with their chances.

The text vectors are made once (`mv trees build`) and kept beside the list, so serving needs
only the image tower. They come from names alone: no photo, label or observation of anyone's
is in them. The lists hold counts of records, never a location.

Constants below were chosen on photos uploaded before 2026-04-01 and checked on later ones
(docs/trees.md has the numbers).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BASE = "bioclip-2.5-336"          # whose frozen image vectors the text vectors match
DATA = Path(__file__).with_name("tree_list")
LIST_FILE, OTHERS_FILE, VECTOR_FILE = "trees.json", "others.tsv", "trees.npz"

MAX_PHOTOS = 3                    # of one tree
TOP = 5                           # candidates listed

SPECIES, GROUP, GENUS, FAMILY = "species", "group", "genus", "family"
# Why an answer names no tree.
UNSURE, NOT_A_TREE, NOTHING_LIVING = "unsure", "not_a_tree", "nothing_living"

MESSAGES = {
    UNSURE: "Not sure from these photos. The closest trees are below.",
    NOT_A_TREE: "This doesn't look like a tree.",
    NOTHING_LIVING: "This doesn't look like a tree.",
}

# What a photo can show.
TREE, PLANT, FUNGUS, ANIMAL, OTHER, THING = "tree", "plant", "fungus", "animal", "other", "thing"
KINDS = {"Plantae": PLANT, "Fungi": FUNGUS, "Animalia": ANIMAL}      # any other kingdom: OTHER

# What is not living. No list of names covers it, so a photo shows a thing when its best text
# here comes within THING_MARGIN of its best living name.
THINGS = ("person", "people", "human face", "a hand", "building", "car", "food",
          "household object", "furniture", "electronic device", "a document",
          "a screenshot", "city street", "a beach", "the sky")

# Chosen on photos uploaded before 2026-04-01 (docs/trees.md).
TEMPERATURE = 2.0                 # what makes the chances true: 60% is right about 6 times in 10
PLACE_WEIGHT = 0.45               # ten times the records is worth 2.8 times the chance
PLANTED_WEIGHT = 0.2              # a planted tree's record beside a wild one's
PLACE_FLOOR = 4.0                 # the most place takes off: to 1/55 of the chance
MIN_RECORDS = 10                  # fewer, wild and planted: "rarely or never recorded there"
PLANT_DOWN = 0.5                  # taken off a plant that is no tree
OTHER_DOWN = 3.0                  # and off a fungus, an animal or anything else living
RECORDS_WEIGHT = 0.2              # and off a rarely recorded one: PLACE_WEIGHT's rule, weaker
OTHER_PLACE = 1.0                 # and off them all with a state: place only takes off trees
THING_MARGIN = 12.0
SPECIES_AT = 0.6
HIGHER_AT = 0.8
TREE_AT = 0.5                     # the trees' chance together, for the answer to be a tree
MENTION_AT = 0.05                 # a tree still worth naming when the answer is "not a tree"
TREE_PART = 0.2                   # or their part of a genus that has trees and shrubs

DIMS = 256                        # kept of the other names' vectors (`build`)


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=-1, keepdims=True)


def place(wild: np.ndarray, planted: np.ndarray) -> np.ndarray:
    """What a state or province adds to each tree's score: 0 for the most recorded tree there,
    less for the others by the log of their records, down to -PLACE_FLOOR. With no records
    there at all, place says nothing."""
    known = np.log1p(wild + PLANTED_WEIGHT * planted)
    return np.maximum(PLACE_WEIGHT * (known - known.max()), -PLACE_FLOOR)


def genus_of(name: str) -> str:
    """The genus in a scientific name, a hybrid's "\u00d7" set aside."""
    return next(w for w in name.split() if w != "\u00d7")


def read_others(path: Path) -> list[dict]:
    """others.tsv: one plant, fungus or animal a line."""
    out = []
    with path.open(encoding="utf-8") as f:
        next(f)
        for line in f:
            taxon_id, name, common, records, lineage = line.rstrip("\n").split("\t")
            ranks = lineage.split()
            out.append({"id": int(taxon_id), "name": name, "common": common or None,
                        "records": int(records), "lineage": lineage, "kingdom": ranks[0],
                        "family": (ranks[-1] if ranks[-1].endswith(("aceae", "idae"))
                                   else None)})
    return out


def read_list(root: Path = DATA) -> dict:
    """{"regions", "trees", "others"}"""
    listed = json.loads((root / LIST_FILE).read_text(encoding="utf-8"))
    return {**listed, "others": read_others(root / OTHERS_FILE)}


def prompts(p: dict) -> list[str]:
    """A name in the caption styles BioCLIP was trained on. `known_as` is an older name for
    a tree renamed since, which is the one the model has read."""
    name = p.get("known_as") or p["name"]
    lineage = p.get("lineage") or " ".join(x for x in (
        "Plantae Tracheophyta", p.get("class"), p.get("order"), p.get("family")) if x)
    taxon = f"{lineage} {name}"
    out = [f"a photo of {taxon}.", f"a photo of {name}."]
    if p.get("common"):
        out += [f"a photo of {p['common']}.",
                f"a photo of {taxon} with common name {p['common']}."]
    return out


def thing_prompts() -> list[list[str]]:
    """One text each: a photo is set against the best of them."""
    return [[f"a photo of {x}."] for x in THINGS]


@dataclass
class Others:
    """The other names' vectors in DIMS dimensions and one byte each. Tens of thousands of
    them whole would be 75 MB; these give the same answers (docs/trees.md)."""
    codes: np.ndarray             # (others, DIMS) int8
    step: np.ndarray              # (DIMS,) what one unit of a code is worth
    basis: np.ndarray             # (DIMS, dim)
    mean: np.ndarray              # (dim,)

    @classmethod
    def pack(cls, vectors: np.ndarray, dims: int = DIMS) -> "Others":
        mean = vectors.mean(axis=0)
        left = vectors - mean
        _, axes = np.linalg.eigh(left.T @ left)
        basis = axes[:, ::-1][:, :dims].T
        codes = left @ basis.T
        step = np.maximum(np.abs(codes).max(axis=0), 1e-12) / 127
        return cls(np.round(codes / step).astype(np.int8), step, basis, mean)

    def __post_init__(self):
        self._rows = (self.codes * self.step).astype(np.float32).T

    def __len__(self) -> int:
        return len(self.codes)

    def match(self, v: np.ndarray) -> np.ndarray:
        """(photos, others): each photo's cosine to each name."""
        return (v @ self.basis.T) @ self._rows + (v @ self.mean)[:, None]


@dataclass
class TreeIdentifier:
    trees: list[dict]             # name, common, genus, group, wild and planted records by state
    others: list[dict]            # every other living thing compared beside them
    vectors: np.ndarray           # (trees, dim), unit length
    other_vectors: Others
    things: np.ndarray            # (THINGS, dim), unit length
    scale: float
    regions: dict[str, str]       # code -> name of the states and provinces

    def __post_init__(self):
        sizes = (len(self.vectors), len(self.other_vectors), len(self.things))
        if sizes != (len(self.trees), len(self.others), len(THINGS)):
            raise ValueError(f"tree vectors don't match the lists: {sizes} for "
                             f"{len(self.trees)} trees, {len(self.others)} other names and "
                             f"{len(THINGS)} things; run mv trees build")
        self.vectors, self.things = unit(self.vectors), unit(self.things)
        self._records, self._place = {}, {}
        for code in self.regions:
            wild, planted = (np.array([t[k].get(code, 0) for t in self.trees], dtype=float)
                             for k in ("records", "planted"))
            self._records[code] = wild + planted
            self._place[code] = place(wild, planted)
        # Over both lists, trees first. A genus and a family belong to a kingdom: Morus is
        # mulberries and gannets.
        kingdoms = ["Plantae"] * len(self.trees) + [o["kingdom"] for o in self.others]
        self._kind = np.array([TREE] * len(self.trees)
                              + [KINDS.get(o["kingdom"], OTHER) for o in self.others])
        every = [*self.trees, *self.others]
        self._member = {
            GENUS: _numbered([(k, genus_of(p["name"])) for k, p in zip(kingdoms, every)]),
            FAMILY: _numbered([(k, p.get("family")) for k, p in zip(kingdoms, every)])}
        known = np.log1p(np.array([o["records"] for o in self.others], dtype=float))
        self._down = (np.where(self._kind[len(self.trees):] == PLANT, PLANT_DOWN, OTHER_DOWN)
                      + RECORDS_WEIGHT * (known.max(initial=0) - known))

    @classmethod
    def load(cls, root: Path = DATA) -> "TreeIdentifier":
        """The served lists and their vectors. ValueError when they are not of one build."""
        listed = read_list(root)
        with np.load(root / VECTOR_FILE) as f:
            if str(f["names"]) != names_print(listed):
                raise ValueError("the tree lists changed after their vectors were made; run "
                                 "mv trees build")
            return cls(listed["trees"], listed["others"], f["trees"].astype(np.float32),
                       Others(*(f[k] if k == "codes" else f[k].astype(np.float32)
                                for k in ("codes", "step", "basis", "mean"))),
                       f["things"], float(f["scale"]), listed["regions"])

    # --- one photo ------------------------------------------------------------------------

    def scores(self, base_vectors: np.ndarray) -> np.ndarray:
        """(photos, trees then others): how well each name matches each photo."""
        v = unit(base_vectors)
        return self.scale * np.hstack([v @ self.vectors.T, self.other_vectors.match(v)])

    def look(self, base_vectors: np.ndarray, region: str | None = None) -> list[str]:
        """What each photo shows by itself: TREE, another kind of living thing, or THING."""
        z = self.scores(base_vectors)
        thing = self.scale * (unit(base_vectors) @ self.things.T).max(axis=1)
        return [THING if thing[i] > z[i].max() - THING_MARGIN
                else kind_of(self.decide(self.chances(z[[i]], region)))
                for i in range(len(z))]

    # --- one tree -------------------------------------------------------------------------

    def chances(self, scores: np.ndarray, region: str | None = None) -> np.ndarray:
        """The chance of every name, trees then others, from the scores of photos of one
        thing: the photos are averaged, then what else is known is taken into account."""
        z = scores.mean(axis=0) / TEMPERATURE
        n = len(self.trees)
        if region is not None:
            z[:n] += self._place[region]
            z[n:] -= OTHER_PLACE
        z[n:] -= self._down
        return softmax(z)

    def decide(self, p: np.ndarray) -> dict:
        """What the photos support: {"rank", "name", "common", "chance"} for a tree, or
        {"rank": None, "why", "message"}, with "looks_like" when it is no tree."""
        n = len(self.trees)
        genus, genera = self._member[GENUS]
        totals = np.bincount(genus, weights=p, minlength=len(genera))
        g = int(totals.argmax())
        mixed = (p.max() < SPECIES_AT and totals[g] >= HIGHER_AT
                 and p[:n][genus[:n] == g].sum() >= TREE_PART * totals[g])
        if p[:n].sum() < TREE_AT and not mixed:
            return {"rank": None, "why": NOT_A_TREE, "message": MESSAGES[NOT_A_TREE],
                    "looks_like": self.looks_like(p)}
        best = int(p[:n].argmax())
        tree = self.trees[best]
        if p[best] >= SPECIES_AT:
            return {"rank": SPECIES, "name": tree["name"], "common": tree["common"],
                    "chance": round(float(p[best]), 3)}
        if tree.get("group"):
            inside = np.array([t.get("group") == tree["group"] for t in self.trees])
            if p[:n][inside].sum() >= HIGHER_AT:
                return {"rank": GROUP, "name": tree["group"], "common": tree["group"],
                        "chance": round(float(p[:n][inside].sum()), 3)}
        # A genus with one member on the lists says no more than the species does.
        if totals[g] >= HIGHER_AT and (genus == g).sum() > 1:
            return {"rank": GENUS, "name": genera[g][1], "common": None,
                    "chance": round(float(totals[g]), 3)}
        return {"rank": None, "why": UNSURE, "message": MESSAGES[UNSURE]}

    def looks_like(self, p: np.ndarray) -> dict:
        """What is pictured when it is no tree, as far as the photos support: a species, a
        genus, a family, or only its kind."""
        n = len(self.trees)
        best = n + int(p[n:].argmax())
        one = self.others[best - n]
        kind = str(self._kind[best])
        if p[best] >= SPECIES_AT:
            return {"kind": kind, "rank": SPECIES, "name": one["name"],
                    "common": one["common"], "taxon_id": one["id"],
                    "chance": round(float(p[best]), 3)}
        for rank in (GENUS, FAMILY):
            member, names = self._member[rank]
            totals = np.bincount(member, weights=p, minlength=len(names))
            top = int(totals.argmax())
            if totals[top] >= HIGHER_AT and names[top][1]:
                return {"kind": KINDS.get(names[top][0], OTHER), "rank": rank,
                        "name": names[top][1], "common": None, "taxon_id": None,
                        "chance": round(float(totals[top]), 3)}
        return {"kind": kind, "rank": None, "name": None, "common": None, "taxon_id": None,
                "chance": None}

    def identify(self, base_vectors: np.ndarray, region: str | None = None) -> dict:
        """The answer for up to MAX_PHOTOS photos of one tree, and in `photos` what each
        photo says by itself."""
        if region is not None and region not in self.regions:
            raise ValueError(f"unknown state or province {region!r}")
        base_vectors = np.atleast_2d(np.asarray(base_vectors, dtype=np.float32))
        shown = self.look(base_vectors, region)
        used = together(shown)
        photos = [{"shows": s, "used": i in used} for i, s in enumerate(shown)]
        out = {"photos": photos, "region": region, "trees_compared": len(self.trees),
               "names_compared": len(self.trees) + len(self.others)}
        z = self.scores(base_vectors)
        for i, s in enumerate(shown):
            if s != THING:
                photos[i]["best"] = self.closest(self.chances(z[[i]], region), region, s)[0]
        if not used:
            return {**out, "answer": {"rank": None, "why": NOTHING_LIVING,
                                      "message": MESSAGES[NOTHING_LIVING]}, "candidates": []}
        p = self.chances(z[used], region)
        answer = self.decide(p)
        kind = kind_of(answer)
        if kind != TREE:
            tree = self.closest(p, region, TREE)[0]
            # Bark under a lichen is answered with the lichen.
            out["closest_tree"] = tree if tree["chance"] >= MENTION_AT else None
        return {**out, "answer": answer, "candidates": self.closest(p, region, kind)}

    def closest(self, p: np.ndarray, region: str | None, kind: str) -> list[dict]:
        """The TOP likeliest trees, or the likeliest other things when it is no tree."""
        n = len(self.trees)
        if kind == TREE:
            return [self.candidate(int(i), float(p[i]), region) for i in np.argsort(-p[:n])[:TOP]]
        return [self.candidate(n + int(i), float(p[n + i]), region)
                for i in np.argsort(-p[n:])[:TOP]]

    def candidate(self, i: int, chance: float, region: str | None) -> dict:
        n = len(self.trees)
        one = self.trees[i] if i < n else self.others[i - n]
        return {"kind": str(self._kind[i]), "name": one["name"], "common": one["common"],
                "taxon_id": one["id"], "chance": round(chance, 3),
                "recorded_there": (None if region is None or i >= n
                                   else bool(self._records[region][i] >= MIN_RECORDS))}


def _numbered(keys: list[tuple]) -> tuple[np.ndarray, list[tuple]]:
    """(the number of each key, the keys in number order)"""
    at: dict[tuple, int] = {}
    return np.array([at.setdefault(k, len(at)) for k in keys]), list(at)


def kind_of(answer: dict) -> str:
    """TREE for an answer of `decide` that names a tree or lists the closest ones."""
    return answer["looks_like"]["kind"] if "looks_like" in answer else TREE


def together(shown: list[str]) -> list[int]:
    """Which photos answer together: those of trees and other plants (a shrub's bark may pass
    for a tree's); with none, those of the kind most of them show."""
    living = [s for s in shown if s != THING]
    plants = (TREE, PLANT)
    if not living:
        return []
    kinds = plants if any(s in plants for s in living) else (max(living, key=living.count),)
    return [i for i, s in enumerate(shown) if s in kinds]


def names_print(listed: dict) -> str:
    """A hash of every text the vectors are made from: a list edited without rebuilding its
    vectors is refused, not served with the wrong names."""
    import hashlib
    texts = [prompts(p) for p in (*listed["trees"], *listed["others"])] + thing_prompts()
    return hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()[:16]


def build(root: Path = DATA, spec: str = "hf-hub:imageomics/bioclip-2.5-vith14",
          batch: int = 256) -> Path:
    """trees.npz from the two lists: one vector per name (its prompts' mean) and per text of
    THINGS, the other names' packed (Others). Needs open_clip, the base model's weights, text
    tower included, and a GPU: about seven minutes there, hours on a CPU."""
    import open_clip
    import torch
    listed = read_list(root)
    model, _, _ = open_clip.create_model_and_transforms(spec)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.eval().to(device)
    tokenizer = open_clip.get_tokenizer(spec)

    def encode(groups: list[list[str]]) -> np.ndarray:
        texts = [(i, t) for i, group in enumerate(groups) for t in group]
        out = None
        with torch.inference_mode(), torch.autocast(device, dtype=torch.float16,
                                                    enabled=device == "cuda"):
            for start in range(0, len(texts), batch):
                at, some = zip(*texts[start:start + batch])
                v = unit(model.encode_text(tokenizer(list(some)).to(device)).float().cpu().numpy())
                if out is None:
                    out = np.zeros((len(groups), v.shape[1]), np.float32)
                np.add.at(out, list(at), v)
        return unit(out)

    others = Others.pack(encode([prompts(p) for p in listed["others"]]))
    path = root / VECTOR_FILE
    half = np.float16
    np.savez_compressed(
        path, trees=encode([prompts(p) for p in listed["trees"]]).astype(half),
        codes=others.codes, step=others.step.astype(np.float32),
        basis=others.basis.astype(half), mean=others.mean.astype(np.float32),
        things=encode(thing_prompts()).astype(half),
        scale=float(model.logit_scale.exp().detach()), names=names_print(listed))
    return path
