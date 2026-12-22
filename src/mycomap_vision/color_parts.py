"""Color the parts (Human Feedback's third tab; docs/color-the-parts.md): people color the parts
of mushroom photos to train Vision's part detector.

This module holds what does not need a web request or SAM itself:

- the parts and their codes (the research repo's part_taxonomy: codes never change), and the
  part buttons the tab shows;
- the click format of Steve's gold marks (data/sae-parts*/gold/marks.json): [x, y] from the
  first round, [x, y, label, size] after it, and here [x, y, label, size, grow] (grow: Fill
  - / + steps of GROW_PX pixels; a reader that knows only the first four still reads it);
- the click-to-mask logic of mark_parts.py's part_mask, over any `sam` callable;
- the mask ladder behind Fill - / +: SAM's three masks for a click, each grown and shrunk in
  GROW_PX steps, kept where the area changes by LADDER_GAP or more (the mockup's rule);
- grading against an expert's masks (Matched, Partly, Missed) and the check score;
- the pool (a set's photos and Vision's guess, built by `mv color-parts build`) and the store
  (people's colorings, masks and check results).
"""

from __future__ import annotations

import io
import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

# --- parts -----------------------------------------------------------------------------------

# The part taxonomy's codes (research repo experiments/sae/part_taxonomy.py; parts_segment.NAMES).
# Codes never change; a new part takes the next free code. 13-16 are the four new parts of
# Steve's "Mushroom parts by group" draft (2026-12-18), with the parents its part tree gives.
CODES = {"background": 0, "cap": 1, "gills": 2, "stem": 3, "ring": 4, "base": 5, "section": 6,
         "fungus": 7, "pores": 8, "hymenium": 9, "other_hymenium": 10, "peridium": 11, "gleba": 12,
         "ostiole": 13, "subgleba": 14, "endoperidium": 15, "peridioles": 16}
NAME = {v: k for k, v in CODES.items()}
PARENT = {"background": None, "fungus": None,
          "cap": "fungus", "hymenium": "fungus", "stem": "fungus", "section": "fungus",
          "gills": "hymenium", "pores": "hymenium", "other_hymenium": "hymenium",
          "gleba": "hymenium", "peridium": "fungus", "ring": "stem", "base": "stem",
          "ostiole": "peridium", "endoperidium": "peridium", "subgleba": "stem",
          "peridioles": "gleba"}

# Every part's plain name and colour: (code, label, colour), in the order parts are listed.
# A group's button may call a part by its own word (a cup's "Outer surface" is stored as cap);
# this is the name used where no group is in view. "fungus" is "Not sure": fungus whose part
# can't be told (the how-to: "It still tells Vision 'this is fungus'").
PARTS: tuple[tuple[str, str, str], ...] = (
    ("cap", "Cap", "#f08a24"),
    ("gills", "Gills", "#2f6fdb"),
    ("pores", "Pores", "#1e9e8f"),
    ("other_hymenium", "Other spore surface", "#64748b"),
    ("stem", "Stem", "#f5d33b"),
    ("ring", "Ring", "#e0457b"),
    ("base", "Base / volva", "#7c4ddb"),
    ("peridium", "Outer skin", "#16a34a"),      # green: its old pale tan vanished on tan cups
    ("ostiole", "Pore at the top", "#0e7490"),
    ("endoperidium", "Spore sac", "#d946ef"),
    ("gleba", "Spore mass", "#6e5032"),
    ("peridioles", "Eggs", "#be123c"),
    ("subgleba", "Sterile base", "#a16207"),
    ("fungus", "Not sure", "#a8a29e"),
    ("hymenium", "Spore surface (which kind unsure)", "#8da0c8"),
    ("section", "Cut open", "#38bdf8"),        # sky blue: beside a bolete's orange Cap
)
LABELS = {code: label for code, label, _ in PARTS}
COLOURS = {code: colour for code, _, colour in PARTS}
KNOWN_PARTS = frozenset(LABELS)

# Tips for a part not matched on a check photo (the how-to's "Common mistake" column).
TIPS = {
    "cap": "Only the top surface: stop where the gills begin. Shift-click the gills out, or "
           "press −.",
    "gills": "The blade-like plates under the cap, not the whole cap from one click near its edge.",
    "pores": "The sponge-like underside of boletes and polypores, not a cracked or warty cap.",
    "other_hymenium": "Teeth, ridges, a cup's lining, a coral's branches, a crust's face.",
    "stem": "From under the cap to where the bulb starts. A thin or see-through stem: drag "
            "along it from the cap down, rather than one click.",
    "ring": "The thin skirt at the top of the stem. Don't skip it because it is small: Vision has "
            "almost no rings to learn from.",
    "base": "The swollen bulb, cup or sac at the bottom, not the soil around it.",
    "fungus": "Anything clearly fungus you can't name; never the background.",
    "hymenium": "The spore-bearing surface: gills, pores, teeth or ridges.",
}


FUNGUS_UNSURE = "Fungus (part unsure)"     # Vision's guess of "fungus": not a button's "Not sure"


def ancestors(name: str) -> list[str]:
    """[name, its parent, ..., root]."""
    out = [name]
    while PARENT.get(out[-1]) is not None:
        out.append(PARENT[out[-1]])
    return out


# --- part buttons by group ---------------------------------------------------------------------
#
# Steve's draft "Mushroom parts by group: draft for Vision's part detector" (2026-12-18; Claude
# Docs 999f4449): each group has its own buttons, a button being the group's word for a part
# (stored as that part, so a chanterelle's Ridges and a cup's Inner surface are both
# other_hymenium), plus Not sure. A photo's group comes from its record's genus; a genus not
# listed gets General. The person can switch group when the photo shows something else.

@dataclass(frozen=True)
class GroupButton:
    part: str               # the part it stores
    label: str              # the group's word for it
    what: str               # "What to color"


@dataclass(frozen=True)
class PartGroup:
    code: str
    label: str
    buttons: tuple[GroupButton, ...]
    genera: tuple[str, ...] = ()
    # Two buttons whose parts run into each other here, so a check photo takes either.
    either: tuple[str, ...] = ()

    @property
    def parts(self) -> tuple[str, ...]:
        return tuple(b.part for b in self.buttons)

    def label_of(self, part: str) -> str:
        for b in self.buttons:
            if b.part == part:
                return b.label
        return LABELS.get(part, part)


NOT_SURE = GroupButton("fungus", "Not sure", "Clearly fungus, but you can't tell which part")


def _group(code: str, label: str, rows: tuple, genera: str = "",
           either: tuple[str, ...] = ()) -> PartGroup:
    return PartGroup(code, label, tuple(GroupButton(*r) for r in rows) + (NOT_SURE,),
                     tuple(g.strip() for g in genera.split(",") if g.strip()), either)


GENERAL = "general"
GROUPS: tuple[PartGroup, ...] = (
    _group("gilled", "Gilled mushrooms", (
        ("cap", "Cap", "Top surface, out to the edge"),
        ("gills", "Gills", "Blade-like plates under the cap"),
        ("stem", "Stem", "From under the cap to where the bulb starts"),
        ("ring", "Ring", "Skirt or ring zone on the stem, including cobwebby veil remnants"),
        ("base", "Base / volva", "Bulb, cup or sac at the bottom")),
        # The draft's list, then genera of the photo sets it did not name (Collybia,
        # Laccaria, Lentinellus) and Phylloporus, a bolete with gills (its "Watch for").
        "Amanita, Agaricus, Russula, Lactarius, Cortinarius, Mycena, Pleurotus, Armillaria, "
        "Gymnopus, Inocybe, Pluteus, Entoloma, Tricholoma, Lepiota, Leucoagaricus, Hygrocybe, "
        "Coprinellus, Psathyrella, Pholiota, Hypholoma, Hygrophoropsis, Collybia, Laccaria, "
        "Lentinellus, Phylloporus"),
    _group("boletes", "Boletes", (
        ("cap", "Cap", "Top surface"),
        ("pores", "Pores", "Sponge-like underside: the tube mouths"),
        ("stem", "Stem", "Whole stem, including any net pattern"),
        ("ring", "Ring", "Ring or veil, as on many Suillus"),
        # Added after the draft (Steve, 2026-12-21), with the polypores' and corals' below:
        # parts his own marks on photo sets 2 and 3 use.
        ("section", "Cut open", "The whole cut face of a sliced mushroom, cap and stem")),
        "Boletus, Suillus, Leccinum, Tylopilus, Xerocomellus, Retiboletus, Strobilomyces, "
        "Gyroporus, Butyriboletus, Imleria, Aureoboletus, Baorangia"),
    _group("polypores", "Polypores and brackets", (
        ("cap", "Upper surface", "Top of the shelf or cap"),
        ("pores", "Pore surface", "Underside with round pores"),
        ("other_hymenium", "Maze or teeth", "Underside with a maze, slots, gill-like plates or "
                                            "teeth instead of round pores"),
        ("stem", "Stalk", "Stalk, when there is one"),
        ("base", "Attachment", "Where it joins the wood")),
        "Trametes, Ganoderma, Fomitopsis, Fomes, Laetiporus, Grifola, Cerioporus, Polyporus, "
        "Trichaptum, Daedaleopsis, Phellinus, Inonotus, Bjerkandera, Pycnoporus, Lenzites, "
        "Gloeophyllum, Trametopsis",
        # Trichaptum's pores split into teeth and Daedaleopsis's into a maze: Steve's marks
        # name such undersides both ways, some photos with both.
        either=("pores", "other_hymenium")),
    _group("chanterelles", "Chanterelles", (
        ("cap", "Cap", "Top surface"),
        ("other_hymenium", "Ridges", "Blunt, forked false gills running down the stem"),
        ("stem", "Stem", "Below where the ridges end")),
        "Cantharellus, Craterellus, Gomphus, Turbinellus"),
    _group("teeth", "Tooth fungi", (
        ("cap", "Cap", "Top surface, when there is a cap"),
        ("other_hymenium", "Teeth", "Spines under the cap, or hanging from branches as on Hericium"),
        ("stem", "Stem", "Stem or attachment")),
        "Hydnum, Hericium, Sarcodon, Hydnellum, Phellodon, Climacodon, Auriscalpium"),
    _group("puffballs", "Puffballs", (
        ("peridium", "Outer skin", "The coat, with its spines, warts or granules"),
        ("ostiole", "Pore at the top", "The opening spores puff out of"),
        ("gleba", "Spore mass", "Inside: white when young, olive-brown powder when ripe; only on "
                                "cut or broken ones"),
        ("subgleba", "Sterile base", "Spongy, chambered base under the spore mass, as on "
                                     "Lycoperdon and Calvatia")),
        "Lycoperdon, Apioperdon, Calvatia, Bovista, Vascellum"),
    _group("earthballs", "Earthballs", (
        ("peridium", "Thick skin", "Warty or cracked, usually yellowish skin"),
        ("gleba", "Spore mass", "Purple-black, marbled inside"),
        ("base", "Rooting base", "Root-like cords or pinched base at the bottom")),
        "Scleroderma, Pisolithus"),
    _group("earthstars", "Earthstars", (
        ("peridium", "Rays", "The star-shaped outer layer"),
        ("endoperidium", "Spore sac", "The round, papery inner ball"),
        ("ostiole", "Pore at the top", "The opening on top of the spore sac")),
        "Geastrum, Astraeus, Myriostoma"),
    _group("birds_nests", "Bird's nest fungi", (
        ("peridium", "Cup", "The nest, inside and out"),
        ("peridioles", "Eggs", "The spore packets in the cup")),
        "Crucibulum, Cyathus, Nidula"),
    _group("stinkhorns", "Stinkhorns", (
        ("base", "Egg / volva", "The jelly-filled egg, or the cup it leaves"),
        ("stem", "Stalk or arms", "Hollow spongy stalk; the lattice or arms on Clathrus"),
        ("cap", "Head", "The cap-like top under the slime on Phallus"),
        ("gleba", "Slime", "The olive-brown, foul-smelling spore slime")),
        "Phallus, Mutinus, Clathrus, Lysurus, Pseudocolus"),
    _group("cups", "Cup fungi", (
        ("other_hymenium", "Inner surface", "The lining of the cup, where spores form"),
        ("cap", "Outer surface", "The outside of the cup"),
        ("stem", "Stem", "Stem, when there is one")),
        "Peziza, Paragalactinia, Aleuria, Sarcoscypha, Scutellinia, Urnula, Galiella, "
        "Chlorociboria, Otidea, Tarzetta"),
    _group("morels", "Morels, false morels and Helvella", (
        ("other_hymenium", "Head", "Pitted (morels), brain-like (Gyromitra) or saddle-shaped "
                                   "(Helvella)"),
        ("cap", "Underside of the saddle", "The sterile underside of a Helvella saddle"),
        ("stem", "Stem", "Whole stem, ribbed or smooth")),
        "Morchella, Gyromitra, Helvella, Verpa"),
    _group("jelly", "Jelly fungi", (
        ("other_hymenium", "Spore-bearing face", "The smooth or veined face, as under wood ear"),
        ("cap", "Sterile face", "The hairy or dull face, as on top of wood ear"),
        ("base", "Attachment", "Where it joins the wood")),
        "Auricularia, Exidia, Tremella, Dacrymyces, Pseudohydnum, Dacryopinax"),
    _group("corals", "Coral fungi", (
        ("other_hymenium", "Branches", "Branches and tips"),
        ("stem", "Trunk", "The thick shared stalk the branches rise from"),
        ("base", "Rooting base", "The very bottom, where it sits in the ground or wood")),
        "Ramaria, Clavulina, Clavaria, Clavulinopsis, Artomyces, Calocera",
        either=("stem", "base")),           # one runs into the other
    _group("crusts", "Crusts and parchments", (
        ("other_hymenium", "Spore-bearing surface", "The smooth, wrinkled or warty face"),
        ("cap", "Upper surface", "Top of the shelf, when it curls out as on Stereum")),
        "Stereum, Phlebia, Peniophora, Xylobolus, Chondrostereum, Hymenochaete, Merulius"),
    # The parts in use before groups, for a genus not listed or a record named above genus.
    _group(GENERAL, "General (group unknown)", (
        ("cap", "Cap", "Top surface"),
        ("gills", "Gills", "Blade-like plates under the cap"),
        ("pores", "Pores", "Sponge-like underside"),
        ("other_hymenium", "Other spore surface", "Teeth, ridges, a cup's lining, a coral's "
                                                  "branches, a crust's face"),
        ("stem", "Stem", "Stem or stalk"),
        ("ring", "Ring", "Skirt or ring zone on the stem"),
        ("base", "Base / volva", "Bulb, cup or sac at the bottom"),
        ("peridium", "Outer skin", "The coat of a puffball, earthball or earthstar"),
        ("gleba", "Spore mass", "The spore-filled inside, or a stinkhorn's slime"))),
)
GROUP_BY_CODE = {g.code: g for g in GROUPS}
GENUS_GROUP = {genus.lower(): g.code for g in GROUPS for genus in g.genera}


def group_for_name(name: str | None) -> str:
    """The group for a record's name: its genus's group, else General (a genus not listed, or
    a name above genus such as "Agaricales")."""
    genus = (name or "").strip().split(" ")[0].lower()
    return GENUS_GROUP.get(genus, GENERAL)


def group_or_general(code: str | None) -> PartGroup:
    return GROUP_BY_CODE.get(code or "", GROUP_BY_CODE[GENERAL])


def fit_to_group(part: str, group: PartGroup) -> str:
    """A part read within a group: itself when the group has it or a part under it, else its
    nearest parent that does, else "fungus". The draft: the detector "only chooses among the
    photo's group's parts", so Vision's gills on a morel read as spore surface and its cap on a
    puffball as fungus."""
    if part == "background":
        return part
    allowed = {a for p in group.parts for a in ancestors(p)}
    for a in ancestors(part):
        if a in allowed:
            return a
    return "fungus"


def check_group_parts(group: PartGroup, clicks: dict) -> None:
    """Refuse colors on a part the group has no button for."""
    for part in clicks:
        if part not in group.parts:
            raise BadClicks(f"{group.label} have no {LABELS.get(part, part)} button")


def tip_for(group: PartGroup, part: str) -> str | None:
    """The tip for a part not matched on a check photo: the how-to's tip when the group's
    button means the part in its plain sense, else the group's "What to color"."""
    for b in group.buttons:
        if b.part == part:
            if b.label == LABELS.get(part) and part in TIPS:
                return TIPS[part]
            return b.what + "."
    return TIPS.get(part)


# --- sets ------------------------------------------------------------------------------------

@dataclass(frozen=True)
class PhotoSet:
    code: str
    label: str
    folder: str             # its folder under the Vision data folder (the research sets)


SETS: tuple[PhotoSet, ...] = (
    PhotoSet("gilled", "Gilled mushrooms", "sae-parts"),
    PhotoSet("boletes", "Boletes and polypores", "sae-parts2"),
    PhotoSet("crusts", "Crusts, teeth, corals", "sae-parts3"),
    # Steve's set 4 (60 photos picked, none marked yet): the groups with new parts.
    PhotoSet("cups", "Cups, morels, puffballs, jelly and more", "sae-parts4"),
)
SET_BY_CODE = {s.code: s for s in SETS}
FIRST_SET = "gilled"

CHECK_EVERY = 10            # about 1 photo in 10 is a check photo
FULL_WEIGHT_AT = 0.9        # a check score from which a person's colors count fully
ROUND_TARGET = 1000         # photos colored toward a round (the mockup's bar)

# --- clicks ----------------------------------------------------------------------------------

GROW_PX = 6                 # one Fill step, in pixels of a WORK_SIDE photo
GROW_STEPS = 8              # steps each way from each of SAM's masks
LADDER_GAP = 0.06           # a rung is kept when its area differs from the last by this much
WORK_SIDE = 1024            # photos are colored at most this many pixels on the long side
MAX_CLICKS = 60             # per part
MAX_STROKE_POINTS = 16      # a drag along a part is kept as at most this many points


@dataclass(frozen=True)
class Click:
    x: float                # 0-1 of the photo's width
    y: float
    label: int              # 1 include, 0 exclude
    size: int | None        # which of SAM's three masks, 0 smallest; None: SAM's top score
    grow: int = 0           # Fill steps: + grown, - shrunk
    # A drag along the part (Steve, 2026-12-20: a see-through stem caught in pieces): the
    # points along it, 0-1, x and y the first. Its mask is SAM's small mask at every point,
    # joined. Over Steve's 60 gold stems that matched his stem far better than one click
    # (mean IoU 0.82 against 0.56; at least 0.5 on 90% against 57%).
    path: tuple = ()

    def saved(self) -> list:
        out = [round(self.x, 4), round(self.y, 4), self.label, self.size, self.grow]
        if self.path:
            out.append([[round(x, 4), round(y, 4)] for x, y in self.path])
        return out


class BadClicks(ValueError):
    pass


def parse_click(c) -> Click:
    """A saved click (any of its shapes) -> Click. Raises BadClicks on anything else. The
    first four fields are mark_parts.py's; grow is fifth, and a drag's points sixth."""
    if not isinstance(c, (list, tuple)) or len(c) not in (2, 4, 5, 6):
        raise BadClicks("a click is [x, y], [x, y, label, size], [x, y, label, size, grow] or "
                        "[x, y, label, size, grow, points along a drag]")
    try:
        x, y = float(c[0]), float(c[1])
    except (TypeError, ValueError):
        raise BadClicks("a click's x and y are numbers") from None
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0) or x != x or y != y:
        raise BadClicks("a click's x and y are between 0 and 1")
    if len(c) == 2:
        return Click(x, y, 1, None, 0)
    label = c[2]
    if label not in (0, 1) or isinstance(label, bool):
        raise BadClicks("a click's label is 1 (include) or 0 (exclude)")
    size = c[3]
    if size is not None and (isinstance(size, bool) or size not in (0, 1, 2)):
        raise BadClicks("a click's size is 0, 1, 2 or null")
    grow = c[4] if len(c) >= 5 else 0
    if isinstance(grow, bool) or not isinstance(grow, int) or abs(grow) > GROW_STEPS:
        raise BadClicks(f"a click's grow is a whole number from -{GROW_STEPS} to {GROW_STEPS}")
    path: tuple = ()
    if len(c) == 6:
        path = parse_path(c[5])
        if label != 1:
            raise BadClicks("only an include click can be a drag")
    return Click(x, y, int(label), size, int(grow), path)


def parse_path(pts) -> tuple:
    if not isinstance(pts, (list, tuple)) or not 2 <= len(pts) <= MAX_STROKE_POINTS:
        raise BadClicks(f"a drag has 2 to {MAX_STROKE_POINTS} points")
    out = []
    for p in pts:
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise BadClicks("a drag's point is [x, y]")
        try:
            x, y = float(p[0]), float(p[1])
        except (TypeError, ValueError):
            raise BadClicks("a drag's x and y are numbers") from None
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise BadClicks("a drag's x and y are between 0 and 1")
        out.append((x, y))
    return tuple(out)


def parse_part_clicks(clicks) -> dict[str, list[Click]]:
    """A marks.json `clicks` object -> {part: [Click]}, refusing unknown parts, too many clicks,
    and an exclude click with no include click in its part."""
    if not isinstance(clicks, dict):
        raise BadClicks("clicks is an object of part -> clicks")
    out: dict[str, list[Click]] = {}
    for part, pts in clicks.items():
        if part not in KNOWN_PARTS:
            raise BadClicks(f"no such part: {part}")
        if not isinstance(pts, list) or len(pts) > MAX_CLICKS:
            raise BadClicks(f"a part has a list of at most {MAX_CLICKS} clicks")
        got = [parse_click(c) for c in pts]
        if got and not any(c.label == 1 for c in got):
            raise BadClicks(f"{part}: an exclude click needs an include click of the same part")
        if got:
            out[part] = got
    return out


# --- masks -----------------------------------------------------------------------------------

# sam(points [(x, y) pixels], labels [1|0], multimask) -> (masks [bool h x w], scores)
Sam = Callable[[list, list, bool], tuple[list, list]]


def _near2(m: np.ndarray, r: int) -> np.ndarray:
    """Squared Euclidean distance from each pixel to the nearest True pixel of `m`, exact up to
    r; farther pixels read (r + 1)^2 or more. Separable (the squared distance is the column
    distance squared plus the row offset squared, minimised), each pass a min over 2r + 1
    shifts, worked only in the mask's box widened by r, so a small mask on a big photo is cheap.
    No scipy on the box: numpy only."""
    m = np.asarray(m, bool)
    h, w = m.shape
    big = (r + 1) ** 2
    out = np.full((h, w), big, np.int64)
    ys, xs = np.nonzero(m)
    if not len(ys):
        return out
    y0, y1 = max(0, ys.min() - r), min(h, ys.max() + r + 1)
    x0, x1 = max(0, xs.min() - r), min(w, xs.max() + r + 1)
    a = m[y0:y1, x0:x1]
    bh, bw = a.shape
    col = np.full((bh, bw), big, np.int64)          # pass 1: along each column
    col[a] = 0
    for k in range(1, r + 1):
        np.minimum(col[:-k], np.where(a[k:], k * k, big), out=col[:-k])
        np.minimum(col[k:], np.where(a[:-k], k * k, big), out=col[k:])
    d = col.copy()                                    # pass 2: along each row
    for k in range(1, r + 1):
        np.minimum(d[:, :-k], col[:, k:] + k * k, out=d[:, :-k])
        np.minimum(d[:, k:], col[:, :-k] + k * k, out=d[:, k:])
    out[y0:y1, x0:x1] = d
    return out


def dilate(m: np.ndarray, r: int) -> np.ndarray:
    """`m` grown by a disc of radius r: every pixel within r of the mask (Steve, 2026-12-20:
    round, not the square block a square window made of a thin stem)."""
    m = np.asarray(m, bool)
    if r <= 0:
        return m
    return _near2(m, r) <= r * r


def _inside2(m: np.ndarray, r: int) -> np.ndarray:
    """For each mask pixel, the squared distance to the nearest pixel outside the mask (beyond
    the photo's edge counts as outside), exact up to r; 0 off the mask. Worked in the mask's
    box widened by one pixel, which holds that nearest outside pixel."""
    m = np.asarray(m, bool)
    out = np.zeros(m.shape, np.int64)
    ys, xs = np.nonzero(m)
    if not len(ys):
        return out
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    box = np.pad(m[y0:y1, x0:x1], 1)
    out[y0:y1, x0:x1] = _near2(~box, r)[1:-1, 1:-1]
    out[~m] = 0
    return out


def erode(m: np.ndarray, r: int) -> np.ndarray:
    """`m` shrunk by a disc of radius r; outside the photo counts as outside the mask."""
    m = np.asarray(m, bool)
    if r <= 0:
        return m
    return _inside2(m, r) > r * r


class Fill:
    """One mask's distance maps, made once, so every Fill step of it is a threshold."""

    def __init__(self, m: np.ndarray, r: int):
        self.m = np.asarray(m, bool)
        self.r = r
        self._out = self._in = None

    def at(self, steps: int, px: int) -> np.ndarray:
        d = abs(steps) * px
        if steps == 0 or d > self.r:
            return grown(self.m, steps, px)
        if steps > 0:
            if self._out is None:
                self._out = _near2(self.m, self.r)
            return self._out <= d * d
        if self._in is None:
            self._in = _inside2(self.m, self.r)
        return self._in > d * d


def step_px(w: int, h: int) -> int:
    return max(1, round(GROW_PX * max(w, h) / WORK_SIDE))


def grown(m: np.ndarray, steps: int, px: int) -> np.ndarray:
    """`m` grown (steps > 0) or shrunk (steps < 0) by |steps| x px pixels."""
    if steps > 0:
        return dilate(m, steps * px)
    if steps < 0:
        return erode(m, -steps * px)
    return m


def by_size(masks: list, scores: list) -> tuple[list, list]:
    """SAM's masks ordered from the smallest area to the largest (a stable sort, as pick_mask)."""
    order = np.argsort([int(np.asarray(m).sum()) for m in masks], kind="stable")
    return [np.asarray(masks[i], bool) for i in order], [float(scores[i]) for i in order]


def click_bases(sam: Sam, w: int, h: int, click: Click, negs: list[tuple[float, float]]) -> list:
    """The masks a click's rungs are made from: with exclude points, SAM's one mask for the
    click and every exclude point (mark_parts.part_mask: the single mask kept the stem alone where
    the three single-point masks took the cap); without, SAM's three masks, smallest first."""
    pt = [click.x * w, click.y * h]
    if click.path:
        return [stroke_mask(sam, w, h, click.path, negs)]
    if negs:
        masks, _ = sam([pt] + [[x * w, y * h] for x, y in negs], [1] + [0] * len(negs), False)
        return [np.asarray(masks[0], bool)]
    masks, scores = sam([pt], [1], True)
    ms, sc = by_size(masks, scores)
    return ms if click.size is not None else [ms[int(np.argmax(sc))]]


def stroke_mask(sam: Sam, w: int, h: int, path: tuple, negs: list) -> np.ndarray:
    """A drag's mask: SAM's small mask at every point along it, joined (with exclude points,
    SAM's one mask for each point and every exclude point)."""
    out = np.zeros((h, w), bool)
    neg_px = [[x * w, y * h] for x, y in negs]
    for x, y in path:
        pt = [x * w, y * h]
        if negs:
            masks, _ = sam([pt] + neg_px, [1] + [0] * len(negs), False)
            out |= np.asarray(masks[0], bool)
        else:
            masks, scores = sam([pt], [1], True)
            out |= by_size(masks, scores)[0][0]
    return out


def click_mask(sam: Sam, w: int, h: int, click: Click, negs: list) -> np.ndarray:
    bases = click_bases(sam, w, h, click, negs)
    base = bases[0] if len(bases) == 1 else bases[min(max(click.size or 0, 0), len(bases) - 1)]
    return grown(base, click.grow, step_px(w, h))


def part_mask(sam: Sam, w: int, h: int, clicks: list[Click]) -> np.ndarray:
    """One part's mask: the union over its include clicks (mark_parts.part_mask)."""
    negs = [(c.x, c.y) for c in clicks if c.label == 0]
    m = np.zeros((h, w), bool)
    for c in clicks:
        if c.label == 1:
            m |= click_mask(sam, w, h, c, negs)
    return m


@dataclass(frozen=True)
class Rung:
    size: int | None
    grow: int
    area: int


def ladder(sam: Sam, w: int, h: int, clicks: list[Click], index: int) -> tuple[list[Rung], int]:
    """The Fill - / + ladder of the include click at `index`: every (mask, grow) it can take,
    smallest area first, a rung kept when its area differs from the last kept by LADDER_GAP or
    more; and where the click is on it now (its own rung is always kept).

    Only SAM's smallest mask is shrunk; its larger masks are only grown. Shrinking the
    whole-mushroom mask wipes out the thin stem and leaves a blob of cap, so a click on a stem
    stepped up to a bar across the cap (local run, 2026-12-20)."""
    click = clicks[index]
    if click.label != 1:
        raise BadClicks("only an include click has a ladder")
    negs = [(c.x, c.y) for c in clicks if c.label == 0]
    bases = click_bases(sam, w, h, click, negs)
    # One base (exclude points, or an old click's top-scored mask): its rungs keep the click's
    # size, so stepping never changes which mask an old click names.
    sizes = [click.size] if len(bases) == 1 else list(range(len(bases)))
    px = step_px(w, h)
    rungs: list[Rung] = []
    for i, (size, base) in enumerate(zip(sizes, bases)):
        fill = Fill(base, GROW_STEPS * px)
        for g in range(-GROW_STEPS, GROW_STEPS + 1):
            if g < 0 and i > 0 and not (size == click.size and g == click.grow):
                continue                    # a larger mask is never shrunk (but an old click's
            area = int(fill.at(g, px).sum())       # own rung stays reachable)
            if area > 0:
                rungs.append(Rung(size, g, area))
    rungs.sort(key=lambda r: (r.area, -1 if r.size is None else r.size, r.grow))
    here = next((r for r in rungs if r.size == click.size and r.grow == click.grow), None)
    kept: list[Rung] = []
    for r in rungs:
        if not kept or r.area >= kept[-1].area * (1 + LADDER_GAP):
            kept.append(r)
        elif r is here:
            kept[-1] = r                    # the click's own rung replaces its close neighbour
    at = kept.index(here) if here is not None else 0
    return kept, at


def start_click(x: float, y: float) -> Click:
    """A new include click: SAM's small mask, not grown (the mockup's starting step)."""
    return Click(x, y, 1, 0, 0)


# --- PNG -------------------------------------------------------------------------------------

def mask_png(m: np.ndarray) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.asarray(m, bool)).save(buf, "PNG", optimize=True)
    return buf.getvalue()


def png_mask(data: bytes) -> np.ndarray:
    from PIL import Image
    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(im.convert("L")) > 127


# --- grading ---------------------------------------------------------------------------------

MATCHED_IOU = 0.5
PARTLY_IOU = 0.2
PARTLY_COVER = 0.3


def _sort_key(part: str) -> tuple[int, str]:
    order = [c for c, _, _ in PARTS]
    return (order.index(part) if part in order else len(order), part)


def _asked(expert: dict[str, np.ndarray], own: "PartGroup | None"
           ) -> list[tuple[str, np.ndarray, set[str]]]:
    """What a check photo asks for: (part, expert mask, the parts that meet it) per row."""
    marks = {p: expert[p] for p in sorted(expert, key=_sort_key) if expert[p].any()}
    if own is None:
        return [(p, e, {p}) for p, e in marks.items()]
    marks = {p: e for p, e in marks.items() if any(p in ancestors(b) for b in own.parts)}
    both = [p for p in marks if p in own.either]
    out = []
    for p, e in marks.items():
        if p not in both:
            out.append((p, e, {p}))
        elif p == both[0]:
            largest = max(both, key=lambda q: int(marks[q].sum()))
            out.append((largest, np.logical_or.reduce([marks[q] for q in both]),
                        set(own.either)))
    return out


def grade(user: dict[str, np.ndarray], expert: dict[str, np.ndarray],
          group: "PartGroup | None" = None, own: "PartGroup | None" = None) -> dict:
    """Each part the expert colored, Matched / Partly / Missed against the person's colors.
    A part is met by the same part or one under it (gills meet an expert's "spore surface,
    unsure which"). Matched: overlap over union 0.5 or more. Partly: 0.2 or more, or 30% of
    the expert's part covered. `instead`: the other part the person colored over most of it.
    With a group, parts are named by its buttons (a cup's cap is "Outer surface").
    `own` is the group of the photo's genus (default: group), which sets what is asked: parts
    it takes as either (a bracket's pores and maze) are graded as one, named for the larger
    expert mark, and an expert part it has no button for is left out."""
    name = group.label_of if group else (lambda p: LABELS.get(p, p))
    rows, points = [], 0.0
    for part, e, meets in _asked(expert, own or group):
        u = np.zeros_like(e)
        for p, m in user.items():
            if meets & set(ancestors(p)):
                u |= m
        inter, union = int((u & e).sum()), int((u | e).sum())
        iou = inter / union if union else 0.0
        cover = inter / int(e.sum())
        result = ("matched" if iou >= MATCHED_IOU
                  else "partly" if iou >= PARTLY_IOU or cover >= PARTLY_COVER else "missed")
        instead = None
        if result != "matched":
            best = 0
            for p, m in user.items():
                if meets & set(ancestors(p)):
                    continue
                o = int((m & e).sum())
                if o > best and o >= PARTLY_COVER * e.sum():
                    best, instead = o, p
        points += 1.0 if result == "matched" else 0.5 if result == "partly" else 0.0
        rows.append({"part": part, "label": name(part), "result": result,
                     "iou": round(iou, 3), "instead": instead,
                     "instead_label": name(instead) if instead else None,
                     "tip": None if result == "matched"
                     else (tip_for(group, part) if group else TIPS.get(part))})
    return {"rows": rows, "matched": points, "total": len(rows)}


def check_score(results: Iterable[tuple[float, int]]) -> dict:
    """The check score from each check photo's (matched, total): matched parts over all parts,
    Partly counting half. weight: 1 from FULL_WEIGHT_AT up, else the score; None before any."""
    results = list(results)
    matched = sum(m for m, _ in results)
    total = sum(t for _, t in results)
    score = matched / total if total else None
    weight = None if score is None else (1.0 if score >= FULL_WEIGHT_AT else round(score, 3))
    return {"checks": len(results), "matched": matched, "total": total,
            "score": None if score is None else round(score, 3), "weight": weight,
            "full": weight == 1.0}


def fitted_labels(labels: np.ndarray, group: "PartGroup | None") -> np.ndarray:
    """Patch labels with each part read within the group (fit_to_group); unchanged without one."""
    labels = np.asarray(labels)
    if group is None:
        return labels
    lut = np.arange(max(CODES.values()) + 1)
    for name, code in CODES.items():
        lut[code] = CODES[fit_to_group(name, group)]
    out = labels.astype(np.int64).copy()
    known = (out >= 0) & (out < len(lut))
    out[known] = lut[out[known]]
    return out.astype(labels.dtype)


def guess_parts(labels: np.ndarray, grid: tuple[int, int], w: int, h: int,
                group: "PartGroup | None" = None) -> dict[str, np.ndarray]:
    """Vision's guess as part masks at w x h (each patch's label, nearest-neighbour), for
    "Vision's guess is right" and for counting the parts Vision missed; with a group, each
    part read within it (fitted_labels)."""
    rows, cols = grid
    lab = fitted_labels(np.asarray(labels[:rows * cols]), group).reshape(rows, cols)
    yi = np.minimum((np.arange(h) * rows) // h, rows - 1)
    xi = np.minimum((np.arange(w) * cols) // w, cols - 1)
    full = lab[yi][:, xi]
    return {NAME[int(c)]: full == c for c in np.unique(lab) if int(c) in NAME and int(c) != 0}


def missed_by_vision(user: dict[str, np.ndarray], guess: dict[str, np.ndarray]) -> list[str]:
    """The parts the person colored that Vision's guess put under less than half of: what the
    tab counts as "parts Vision missed"."""
    out = []
    for part, m in user.items():
        n = int(m.sum())
        if not n or part == "fungus":
            continue
        g = np.zeros_like(m)
        for p, gm in guess.items():
            if part in ancestors(p):
                g |= gm
        if int((g & m).sum()) < 0.5 * n:
            out.append(part)
    return sorted(out, key=_sort_key)


# --- the pool --------------------------------------------------------------------------------

POOL_FILE = "pool-{set}.npz"
ANSWERS_FILE = "answers.json"


def default_dir(manifest_path: Path | None = None) -> Path:
    """MV_COLOR_PARTS_DIR, else <manifest folder>/color-parts/."""
    from . import config
    d = config.setting("MV_COLOR_PARTS_DIR")
    if d:
        return Path(d)
    return Path(manifest_path or config.MANIFEST_PATH).parent / "color-parts"


def store_path(manifest_path: Path | None = None) -> Path:
    """Beside human-feedback.sqlite: <release root>/state/ on the box, else beside the manifest."""
    from . import feedback
    return feedback.default_path(manifest_path).parent / "color-parts.sqlite"


@dataclass
class PoolPhoto:
    photo_key: str
    record_key: str
    label: str
    photo_id: int
    grid: tuple[int, int]
    labels: np.ndarray
    conf: np.ndarray
    unsure: float
    gold: bool


class Pool:
    """A set's photos and Vision's guess on each (pool-<set>.npz), plus the set's check
    photos' known answers (answers.json)."""

    def __init__(self, set_code: str, photos: list[PoolPhoto], answers: dict[str, dict],
                 model: str = "", model_sha256: str = ""):
        self.set_code = set_code
        self.photos = photos
        self.by_key = {p.photo_key: p for p in photos}
        self.answers = answers
        self.model, self.model_sha256 = model, model_sha256
        # Least sure first: the queue order for "Photos Vision is least sure about".
        self.order = [p.photo_key for p in sorted(photos, key=lambda p: (p.unsure, p.photo_key))]

    @classmethod
    def load(cls, folder: Path, set_code: str) -> "Pool | None":
        f = Path(folder) / POOL_FILE.format(set=set_code)
        if not f.exists():
            return None
        z = np.load(f, allow_pickle=False)
        answers = read_answers(folder).get(set_code, {})
        photos = [PoolPhoto(str(k), str(r), str(lab), int(pid), (int(g[0]), int(g[1])),
                            z["labels"][i], z["conf"][i], float(z["unsure"][i]),
                            bool(z["gold"][i]))
                  for i, (k, r, lab, pid, g) in enumerate(zip(
                      z["photo_key"], z["record_key"], z["label"], z["photo_id"], z["grid"]))]
        return cls(set_code, photos, answers, str(z["model"]), str(z["model_sha256"]))

    def guess(self, key: str, group: "PartGroup | None" = None) -> dict:
        """Vision's guess for the page: the grid, one part code per patch, the head's
        confidence per patch (0-100), and a line per part found; each part read within the
        photo's group (fitted_labels) and named by its buttons."""
        group = group or group_or_general(group_for_name(self.by_key[key].label))
        p = self.by_key[key]
        rows, cols = p.grid
        n = rows * cols
        labels = fitted_labels(np.asarray(p.labels[:n], int), group)
        conf = np.asarray(p.conf[:n], float)
        found = []
        for c in sorted({int(v) for v in labels if v}, key=lambda c: _sort_key(NAME.get(c, ""))):
            on = labels == c
            part = NAME.get(c, str(c))
            found.append({"part": part,
                          "label": FUNGUS_UNSURE if part == "fungus" else group.label_of(part),
                          "patches": int(on.sum()), "sure": round(float(conf[on].mean()) * 100)})
        # A part is "not found" only when Vision found neither it nor a part above it (short of
        # "fungus"): with spore surface found, a jelly's spore-bearing face isn't missing, nor
        # a bracket's maze with pores found. "Cut open" is about the photo, so never missing.
        seen = {f["part"] for f in found} - {"fungus"}
        if seen & set(group.either):
            seen |= set(group.either)
        missing = [c for c in group.parts if c not in ("fungus", "section")
                   and not seen & set(ancestors(c))]
        return {"grid": [rows, cols], "labels": labels.tolist(),
                "conf": np.round(conf * 100).astype(int).tolist(), "found": found,
                "not_found": missing, "group": group.code,
                "model": Path(self.model).parent.name or self.model}


def read_answers(folder: Path) -> dict[str, dict]:
    """Each set's known answers. A photo Steve finished with nothing marked ("need more
    context to annotate") has none, so it is never a check photo."""
    f = Path(folder) / ANSWERS_FILE
    if not f.exists():
        return {}
    sets = json.loads(f.read_text(encoding="utf-8")).get("sets", {})
    return {code: {k: v for k, v in marks.items() if v.get("clicks")}
            for code, marks in sets.items()}


# --- building the pool (mv color-parts build) ------------------------------------------------

HIDDEN = 256                # the part head's hidden width (research part_head.HIDDEN)
CC_CLASSES = ("open", "nc")


def head_predict(model_file: Path, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The part head (research part_head.py: Linear-GELU-Dropout-Linear on normalised patch
    features) on one photo's patches: (label, confidence) per patch. CPU."""
    import torch
    ck = _head(model_file)
    with torch.no_grad():
        x = (torch.from_numpy(np.asarray(X, np.float32)) - ck["mu"]) / ck["sd"]
        p = torch.softmax(ck["net"](x), -1)
        c, lab = p.max(-1)
    return lab.numpy().astype(np.int8), c.numpy().astype(np.float16)


_HEADS: dict = {}


def _head(model_file: Path) -> dict:
    import torch
    key = str(model_file)
    if key not in _HEADS:
        ck = torch.load(model_file, map_location="cpu", weights_only=False)
        net = torch.nn.Sequential(torch.nn.Linear(ck["in_dim"], HIDDEN), torch.nn.GELU(),
                                  torch.nn.Dropout(0.2), torch.nn.Linear(HIDDEN, ck["K"]))
        net.load_state_dict(ck["state"])
        net.eval()
        _HEADS[key] = {"net": net, "mu": ck["mu"].float(), "sd": ck["sd"].float()}
    return _HEADS[key]


def cleared(release: sqlite3.Connection, manifest: sqlite3.Connection,
            v1_test_records: frozenset, photo_keys: list[str]) -> dict[str, dict]:
    """The photos of `photo_keys` cleared for coloring, with their record and manifest id:
    the v1 release's public_trainable on a train record (never val), not a v1-test record, and
    in the manifest a Creative Commons licence (iNat) or ok_for_export (MO)."""
    out: dict[str, dict] = {}
    for i in range(0, len(photo_keys), 500):
        chunk = photo_keys[i:i + 500]
        marks = ",".join("?" * len(chunk))
        for key, rk, pid, pt, split in release.execute(
                "select p.photo_key, p.record_key, p.manifest_photo_id, p.public_trainable, "
                f"r.split from photos p join records r on r.record_key = p.record_key "
                f"where p.photo_key in ({marks})", tuple(chunk)):
            if pt == 1 and split == "train" and rk not in v1_test_records and pid is not None:
                out[key] = {"record_key": rk, "photo_id": int(pid)}
    ids = [v["photo_id"] for v in out.values()]
    ok_ids: set[int] = set()
    for i in range(0, len(ids), 500):
        chunk = ids[i:i + 500]
        for pid, src, lclass, export in manifest.execute(
                "select photo_id, source, license_class, ok_for_export from photos where "
                f"photo_id in ({','.join('?' * len(chunk))})", tuple(chunk)):
            if (src == "mo" and export == 1) or (src != "mo" and lclass in CC_CLASSES):
                ok_ids.add(int(pid))
    return {k: v for k, v in out.items() if v["photo_id"] in ok_ids}


def build_pool(parts_dir: Path, set_code: str, model_file: Path, release: Path, v1_test: Path,
               manifest: Path, out_dir: Path, note=print) -> Path:
    """Write pool-<set>.npz: the set's photos that have patch features and are cleared
    (cleared()), with the part head's guess on each. Steve's gold photos of the set are its
    check photos."""
    import csv
    import hashlib
    kept = list(csv.DictReader(open(parts_dir / "kept.tsv", encoding="utf-8"), delimiter="\t"))
    z = np.load(parts_dir / "feats32.npz", mmap_mode="r")
    index = [int(r) for r in z["index"]]
    keys = [kept[r]["photo_key"] for r in index]
    rel = sqlite3.connect(f"file:{Path(release).as_posix()}?mode=ro", uri=True)
    man = sqlite3.connect(f"file:{Path(manifest).as_posix()}?mode=ro", uri=True)
    tst = sqlite3.connect(f"file:{Path(v1_test).as_posix()}?mode=ro", uri=True)
    try:
        v1_test_records = frozenset(r for (r,) in tst.execute("select record_key from records"))
        ok = cleared(rel, man, v1_test_records, keys)
    finally:
        rel.close(), man.close(), tst.close()
    gold_f = parts_dir / "gold" / "marks.json"
    gold = json.loads(gold_f.read_text(encoding="utf-8")) if gold_f.exists() else {}
    cols: dict[str, list] = {k: [] for k in ("photo_key", "record_key", "label", "photo_id", "grid",
                                             "labels", "conf", "unsure", "gold")}
    X = z["X"]
    for pos, (r, key) in enumerate(zip(index, keys)):
        if key not in ok:
            continue
        lab, conf = head_predict(model_file, X[pos])
        fungus = lab != 0
        cols["photo_key"].append(key)
        cols["record_key"].append(ok[key]["record_key"])
        cols["label"].append(kept[r]["label"])
        cols["photo_id"].append(ok[key]["photo_id"])
        cols["grid"].append([int(v) for v in z["grid"][pos]])
        cols["labels"].append(lab)
        cols["conf"].append(conf)
        cols["unsure"].append(float(conf[fungus].astype(np.float32).mean()) if fungus.any() else 0.0)
        cols["gold"].append(bool(gold.get(key, {}).get("done")))
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / POOL_FILE.format(set=set_code)
    sha = hashlib.sha256(Path(model_file).read_bytes()).hexdigest()
    np.savez(out, photo_key=np.array(cols["photo_key"]), record_key=np.array(cols["record_key"]),
             label=np.array(cols["label"]), photo_id=np.array(cols["photo_id"], np.int64),
             grid=np.array(cols["grid"], np.int16).reshape(-1, 2),
             labels=np.array(cols["labels"], np.int8).reshape(len(cols["photo_key"]), -1),
             conf=np.array(cols["conf"], np.float16).reshape(len(cols["photo_key"]), -1),
             unsure=np.array(cols["unsure"], np.float32), gold=np.array(cols["gold"], bool),
             model=np.array(str(model_file)), model_sha256=np.array(sha), set=np.array(set_code))
    note(f"{set_code}: {len(cols['photo_key'])} of {len(keys)} photos with features cleared "
         f"({sum(cols['gold'])} check photos) -> {out}")
    return out


def build_answers(sets: dict[str, Path], out_dir: Path, note=print) -> Path:
    """answers.json: each set's gold marks (done ones), as Steve saved them."""
    out = {"sets": {}, "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    for code, folder in sets.items():
        f = folder / "gold" / "marks.json"
        marks = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        out["sets"][code] = {k: {kk: v[kk] for kk in ("clicks", "views", "note", "accepted")
                                 if kk in v}
                             for k, v in marks.items() if v.get("done")}
        note(f"{code}: {len(out['sets'][code])} known answers")
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / ANSWERS_FILE
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return p


# --- the store -------------------------------------------------------------------------------

SCHEMA = """
create table if not exists colorings (
  user_id text not null, photo_key text not null, set_code text not null,
  status text not null check (status in ('done', 'accepted', 'skipped')),
  entry text not null, check_photo integer not null default 0, weight real,
  missed_parts text not null default '[]', guess_model text,
  created_at text not null, updated_at text not null,
  primary key (user_id, photo_key));
create table if not exists coloring_masks (
  user_id text not null, photo_key text not null, part text not null,
  width integer not null, height integer not null, png blob not null,
  primary key (user_id, photo_key, part));
create table if not exists check_results (
  user_id text not null, photo_key text not null, matched real not null, total integer not null,
  rows text not null, created_at text not null, primary key (user_id, photo_key));
create table if not exists answer_masks (
  photo_key text not null, part text not null, width integer not null, height integer not null,
  png blob not null, primary key (photo_key, part));
"""


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Store:
    """People's colorings (color-parts.sqlite). One row per person and photo: a later save of
    the same photo replaces the earlier one, with its masks."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        self.conn.execute("pragma journal_mode=wal")
        self.conn.executescript(SCHEMA)
        self.lock = threading.Lock()

    def save(self, user_id: str, photo_key: str, set_code: str, status: str, entry: dict,
             masks: dict[str, np.ndarray] | None = None, check_photo: bool = False,
             weight: float | None = None, missed: list[str] = (), guess_model: str | None = None,
             check: dict | None = None) -> None:
        now = _now()
        with self.lock, self.conn:
            self.conn.execute(
                "insert into colorings (user_id, photo_key, set_code, status, entry, check_photo, "
                "weight, missed_parts, guess_model, created_at, updated_at) values "
                "(?,?,?,?,?,?,?,?,?,?,?) on conflict (user_id, photo_key) do update set "
                "set_code = excluded.set_code, status = excluded.status, entry = excluded.entry, "
                "check_photo = excluded.check_photo, weight = excluded.weight, "
                "missed_parts = excluded.missed_parts, guess_model = excluded.guess_model, "
                "updated_at = excluded.updated_at",
                (user_id, photo_key, set_code, status, json.dumps(entry), int(check_photo),
                 weight, json.dumps(list(missed)), guess_model, now, now))
            self.conn.execute("delete from coloring_masks where user_id = ? and photo_key = ?",
                              (user_id, photo_key))
            for part, m in (masks or {}).items():
                h, w = m.shape
                self.conn.execute("insert into coloring_masks values (?,?,?,?,?,?)",
                                  (user_id, photo_key, part, w, h, mask_png(m)))
            if check is not None:
                self.conn.execute(
                    "insert or replace into check_results values (?,?,?,?,?,?)",
                    (user_id, photo_key, float(check["matched"]), int(check["total"]),
                     json.dumps(check["rows"]), now))

    def seen(self, user_id: str) -> set[str]:
        """Every photo this person saved or skipped."""
        with self.lock:
            return {r[0] for r in self.conn.execute(
                "select photo_key from colorings where user_id = ?", (user_id,))}

    def entry(self, user_id: str, photo_key: str) -> dict | None:
        with self.lock:
            r = self.conn.execute("select status, entry, check_photo from colorings where "
                                  "user_id = ? and photo_key = ?", (user_id, photo_key)).fetchone()
        return None if r is None else {"status": r[0], "entry": json.loads(r[1]),
                                       "check_photo": bool(r[2])}

    def masks(self, user_id: str, photo_key: str) -> dict[str, np.ndarray]:
        with self.lock:
            rows = self.conn.execute("select part, png from coloring_masks where user_id = ? "
                                     "and photo_key = ?", (user_id, photo_key)).fetchall()
        return {p: png_mask(b) for p, b in rows}

    def colored_count(self, user_id: str) -> int:
        """Photos this person saved (not skipped): the check cadence counts these."""
        with self.lock:
            return self.conn.execute("select count(*) from colorings where user_id = ? and "
                                     "status != 'skipped'", (user_id,)).fetchone()[0]

    def checks(self, user_id: str) -> list[tuple[float, int]]:
        with self.lock:
            return [(float(m), int(t)) for m, t in self.conn.execute(
                "select matched, total from check_results where user_id = ?", (user_id,))]

    def set_stats(self, set_code: str, since: str | None = None) -> dict:
        """The round so far: photos colored and by how many, first saved after `since` (when the
        last finished round ended)."""
        with self.lock:
            photos, people = self.conn.execute(
                "select count(distinct photo_key), count(distinct user_id) from colorings "
                "where set_code = ? and status != 'skipped' and created_at > ?",
                (set_code, since or "")).fetchone()
        return {"colored": photos, "people": people}

    def user_stats(self, user_id: str, set_code: str) -> dict:
        with self.lock:
            rows = self.conn.execute(
                "select missed_parts from colorings where user_id = ? and set_code = ? and "
                "status != 'skipped'", (user_id, set_code)).fetchall()
        return {"photos": len(rows), "missed_parts": sum(len(json.loads(r[0])) for r in rows)}

    def answer_masks(self, photo_key: str) -> dict[str, np.ndarray] | None:
        with self.lock:
            rows = self.conn.execute("select part, png from answer_masks where photo_key = ?",
                                     (photo_key,)).fetchall()
        return {p: png_mask(b) for p, b in rows} if rows else None

    def put_answer_masks(self, photo_key: str, masks: dict[str, np.ndarray]) -> None:
        with self.lock, self.conn:
            for part, m in masks.items():
                h, w = m.shape
                self.conn.execute("insert or replace into answer_masks values (?,?,?,?,?)",
                                  (photo_key, part, w, h, mask_png(m)))

    def export(self) -> dict[str, dict[str, dict]]:
        """{user: {photo_key: marks.json entry}} for every saved (not skipped) coloring, with
        each person's weight at the time of saving."""
        out: dict[str, dict[str, dict]] = {}
        with self.lock:
            rows = self.conn.execute(
                "select user_id, photo_key, set_code, status, entry, check_photo, weight "
                "from colorings where status != 'skipped' order by user_id, photo_key").fetchall()
        for user, key, set_code, status, entry, check, weight in rows:
            e = json.loads(entry)
            e.update(photo_key=key, done=True, set=set_code, check_photo=bool(check),
                     weight=weight)
            out.setdefault(user, {})[key] = e
        return out


def default_model(data: Path) -> Path:
    """The part detector in use: the 12/18 retrain, stem and hymenium strict."""
    return data / "sae-parts" / "head_nogrid_strict-hymenium-stem" / "model.pt"


def add_commands(sub) -> None:
    from . import color_parts_round
    p = sub.add_parser("color-parts", help="Color the parts: build a set's pool and known "
                                           "answers, export colorings (color_parts.py)")
    csub = p.add_subparsers(dest="action", required=True)
    q = csub.add_parser("build", help="write pool-<set>.npz (Vision's guess on the set's "
                                      "cleared photos) and answers.json (Steve's gold marks)")
    q.add_argument("--data", required=True, help="the Vision data folder (sae-parts*, "
                                                 "research-releases, manifest.sqlite)")
    q.add_argument("--set", default=FIRST_SET, choices=[s.code for s in SETS])
    q.add_argument("--model", help="the part head (default <data>/sae-parts/"
                                   "head_nogrid_strict-hymenium-stem/model.pt)")
    q.add_argument("--out", help="default MV_COLOR_PARTS_DIR or <data>/color-parts")
    q = csub.add_parser("export", help="every person's colorings as marks.json files")
    q.add_argument("out", help="the folder to write <user>.marks.json files to")
    q.add_argument("--store", help="default color-parts.sqlite beside human-feedback.sqlite")
    color_parts_round.add_commands(csub)


def run_cli(args, out=print) -> int:
    if args.action in ("retrain", "copy-store"):
        from . import color_parts_round
        return color_parts_round.run_cli(args, out)
    if args.action == "build":
        data = Path(args.data)
        dest = Path(args.out) if args.out else (default_dir(data / "manifest.sqlite"))
        model = Path(args.model) if args.model else default_model(data)
        build_pool(data / SET_BY_CODE[args.set].folder, args.set, model,
                   data / "research-releases" / "v1" / "release.sqlite",
                   data / "research-releases" / "v1-test" / "release.sqlite",
                   data / "manifest.sqlite", dest, note=out)
        build_answers({s.code: data / s.folder for s in SETS}, dest, note=out)
        return 0
    if args.action == "export":
        store = Store(Path(args.store) if args.store else store_path())
        dest = Path(args.out)
        dest.mkdir(parents=True, exist_ok=True)
        for user, marks in store.export().items():
            safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in user)
            (dest / f"{safe}.marks.json").write_text(json.dumps(marks, indent=1),
                                                     encoding="utf-8")
            out(f"{user}: {len(marks)} photos")
        return 0
    return 2


def marks_entry(photo_key: str, clicks: dict[str, list[Click]], accepted: bool, note: str = "",
                views: list[str] = (), group: str | None = None) -> dict:
    """A saved coloring in marks.json's shape, with the group whose buttons it was colored
    with (which word each part had: a cup's "Outer surface" is stored as cap)."""
    out = {"clicks": {p: [c.saved() for c in cs] for p, cs in clicks.items()},
           "views": list(views), "done": True, "note": note, "accepted": bool(accepted),
           "photo_key": photo_key}
    if group:
        out["group"] = group
    return out
