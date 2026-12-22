"""Color the parts: retrain the part detector on a round's colorings, and the round report
(docs/color-the-parts.md, "Retrain and round report"; Steve, 2026-12-21).

`mv color-parts retrain` runs on a work PC, never on the server: CPU only, no SAM (the masks
people saved are used). It reads a copy of the live colorings (`mv color-parts copy-store`), the
gold marks and the patch features, trains a new detector into its own folder (it never writes
over one), scores the old and new detectors on the same photos, and writes one report file the
Color the parts tab shows. The new detector is used only when the pools are built again with it.

What is trained on, what is scored and how a person's marks count are the constants and small
functions below, each with its rule.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import color_parts as cp

ROUNDS_DIR = "rounds"

# --- the training recipe (research part_head.py, the 12/18 detector's) ------------------------
W_CLICK = 3.0               # a clicked square counts this much more than a colored one
EPOCHS = 12
BATCH = 4096
COVER = 0.4                 # a square is a part's when its mask covers this much of it
GOLD_TRAIN = 20             # each set's first 20 gold photos train; the rest are only scored

# Children before the part they sit on, so gills colored inside a spore surface stay gills.
PRIORITY = ("ring", "base", "ostiole", "peridioles", "gills", "pores", "other_hymenium",
            "endoperidium", "gleba", "section", "hymenium", "subgleba", "stem", "peridium", "cap")

# A part that is a button of its own and has finer parts under it is met only by itself in
# training. Otherwise "stem" is met by "base", and the detector learns to call stems bases.
STRICT = tuple(sorted(p for p in cp.KNOWN_PARTS if p != "fungus"
                      and any(parent == p for parent in cp.PARENT.values())))

# --- whose marks count, and how much -----------------------------------------------------------
MIN_CHECKED_PARTS = 3       # fewer checked parts than this: not enough to know
UNCHECKED_TRUST = 0.5
MIN_TRUST = 0.5             # a check score under this: the colors are not used
W_ACCEPTED = 0.5            # "Vision's guess is right" with nothing colored

# --- what is held back and when a figure means anything ----------------------------------------
FOLDS = 5                   # 1 observation in 5 of a round is held back for scoring
MIN_PHOTOS = 8
MIN_SQUARES = 15
DRAWS = 2000                # bootstrap draws over photos
PICTURES = 4                # before / after photos in a report

LEFT_OUT = -1               # a square no one can say about: neither trained on nor scored


def trust(matched: float, total: int) -> float:
    """How much a person's colors count, from their check photos: full from 90%, the score
    itself down to 50%, nothing below; half before 3 parts have been checked."""
    if total < MIN_CHECKED_PARTS:
        return UNCHECKED_TRUST
    score = matched / total
    if score >= cp.FULL_WEIGHT_AT:
        return 1.0
    return round(score, 3) if score >= MIN_TRUST else 0.0


def fold_of(record_key: str) -> int:
    """The fifth an observation falls in, fixed for good: all its photos go together, and an
    observation held back in one round is held back in every later one."""
    return int(hashlib.sha256(f"color-parts:{record_key}".encode()).hexdigest(), 16) % FOLDS


HELD_FOLD = 0               # the fifth the new detector never trains on


# --- squares ----------------------------------------------------------------------------------

def patch_fraction(mask: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    """Share of each square covered by a mask (H x W bool), row by row."""
    rows, cols = grid
    h, w = mask.shape
    ys = np.linspace(0, h, rows + 1).round().astype(int)
    xs = np.linspace(0, w, cols + 1).round().astype(int)
    c = np.zeros((h + 1, w + 1), np.float64)
    c[1:, 1:] = mask.astype(np.float64).cumsum(0).cumsum(1)
    s = c[ys[1:]][:, xs[1:]] - c[ys[:-1]][:, xs[1:]] - c[ys[1:]][:, xs[:-1]] + c[ys[:-1]][:, xs[:-1]]
    area = np.maximum(np.diff(ys)[:, None] * np.diff(xs)[None, :], 1)
    return (s / area).astype(np.float32).reshape(-1)


def square_labels(masks: dict[str, np.ndarray], grid: tuple[int, int]) -> np.ndarray:
    """One part code per square from part masks: the finest part covering 40% of it; "fungus"
    where parts only partly reach; 0 where none does (the gold marks' own rule)."""
    n = grid[0] * grid[1]
    lab = np.zeros(n, np.int8)
    done = np.zeros(n, bool)
    some = np.zeros(n, bool)
    fr = {p: patch_fraction(m, grid) for p, m in masks.items()}
    for part in PRIORITY:
        if part in fr:
            hit = (fr[part] >= COVER) & ~done
            lab[hit] = cp.CODES[part]
            done |= hit
    for part, f in fr.items():
        some |= f >= (COVER if part == "fungus" else COVER / 2)
    lab[some & ~done] = cp.CODES["fungus"]
    return lab


def square_of(x: float, y: float, grid: tuple[int, int]) -> int:
    rows, cols = grid
    return min(int(y * rows), rows - 1) * cols + min(int(x * cols), cols - 1)


def marked_points(clicks: dict, grid: tuple[int, int]) -> list[tuple[int, int]]:
    """(square, part code) for every spot marked: include clicks and each point of a drag, a
    square once per part. "Not sure" names no part, so it is left out."""
    out = []
    for part, cs in cp.parse_part_clicks(clicks).items():
        if part == "fungus":
            continue
        for c in cs:
            if c.label != 1:
                continue
            for x, y in (c.path or ((c.x, c.y),)):
                pt = (square_of(x, y, grid), cp.CODES[part])
                if pt not in out:
                    out.append(pt)
    return out


def names_it(answer: int, part: int) -> bool:
    """The answer names the part, or a finer part of it (gills for a spore surface)."""
    return cp.NAME[int(part)] in cp.ancestors(cp.NAME[int(answer)])


# --- several people on one photo -----------------------------------------------------------------

@dataclass
class Coloring:
    """One person's coloring of one photo, on its squares."""
    trust: float
    labels: np.ndarray                          # 0 where the person colored nothing
    points: list[tuple[int, int]] = field(default_factory=list)


def _backs(vote: int, answer: int) -> bool:
    """A vote backs the same part or a finer one of it; "not sure" backs any part."""
    return vote == cp.CODES["fungus"] or names_it(answer, vote)


def merge(colorings: list[Coloring], guess: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(label, weight) per square from everyone who colored the photo.

    Colored squares: a coarser name backs a finer one; of the rest the heavier side wins and
    counts by how much it wins by, so an even split counts for nothing and is left out. Not
    coloring a square is never a vote. A square no one colored is background only where Vision
    said background too: otherwise the person may just not have colored that part."""
    n = len(guess)
    lab = np.full(n, LEFT_OUT, np.int8)
    wt = np.zeros(n, np.float32)
    used = [c for c in colorings if c.trust > 0]
    if not used:
        return lab, wt
    L = np.stack([c.labels for c in used]).astype(int)
    t = np.array([c.trust for c in used])
    colored = (L > 0).any(0)
    bg = ~colored & (np.asarray(guess) == 0)
    lab[bg], wt[bg] = 0, t.max()
    for q in np.flatnonzero(colored):
        votes = [(int(v), w) for v, w in zip(L[:, q], t) if v > 0]
        total = sum(w for _, w in votes)
        # The answer most weight backs; of equals, the finer name, then the lower code.
        best = max({v for v, _ in votes},
                   key=lambda a: (sum(w for v, w in votes if _backs(v, a)),
                                  a != cp.CODES["fungus"], len(cp.ancestors(cp.NAME[a])), -a))
        win = sum(w for v, w in votes if _backs(v, best))
        margin = (2 * win - total) / total
        if margin > 1e-9:
            lab[q] = best
            wt[q] = max(w for v, w in votes if _backs(v, best)) * margin
    return lab, wt


@dataclass
class Photo:
    """One photo to train on or score: its squares' features, labels and marked spots."""
    key: str
    record_key: str
    name: str
    set_code: str
    grid: tuple[int, int]
    X: np.ndarray                               # [squares, features]
    labels: np.ndarray                          # LEFT_OUT where no one can say
    weight: np.ndarray
    points: list[tuple[int, int, float]]        # (square, part, weight)
    gold: bool = False


def from_colorings(key: str, record_key: str, name: str, set_code: str, grid, X, guess,
                   colorings: list[Coloring]) -> Photo:
    lab, wt = merge(colorings, guess)
    points: dict[tuple[int, int], float] = {}
    for c in colorings:
        for q, part in c.points:
            # A thin stem covers too little of its square to color it, so a marked spot stands
            # on its own, unless people disagreed about that square.
            others = [o for o in colorings if o is not c and o.trust > 0 and o.labels[q] > 0
                      and not _backs(int(o.labels[q]), part) and not names_it(int(o.labels[q]), part)]
            if c.trust > 0 and not others:
                points[(q, part)] = max(points.get((q, part), 0.0), c.trust)
    return Photo(key, record_key, name, set_code, grid, X, lab, wt,
                 [(q, p, w) for (q, p), w in points.items()])


# --- reading what there is ------------------------------------------------------------------------

def read_store(path: Path, set_code: str, since: str | None = None) -> dict:
    """The set's colorings from a copy of color-parts.sqlite, opened read-only: rows by photo,
    each person's trust, and what the round (colorings first saved after `since`) holds."""
    con = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True)
    try:
        checks: dict[str, list] = defaultdict(list)
        for u, m, t in con.execute("select user_id, matched, total from check_results"):
            checks[u].append((float(m), int(t)))
        rows = con.execute(
            "select user_id, photo_key, status, entry, check_photo, missed_parts, guess_model, "
            "created_at from colorings where set_code = ? and status != 'skipped' "
            "order by photo_key, user_id", (set_code,)).fetchall()
        masks: dict[tuple, dict] = defaultdict(dict)
        for u, k, part, png in con.execute(
                "select m.user_id, m.photo_key, m.part, m.png from coloring_masks m join colorings "
                "c on c.user_id = m.user_id and c.photo_key = m.photo_key where c.set_code = ?",
                (set_code,)):
            masks[(u, k)][part] = cp.png_mask(png)
    finally:
        con.close()
    people = {r[0] for r in rows}
    return {"rows": [{"user": u, "key": k, "status": s, "entry": json.loads(e), "check": bool(c),
                      "missed": json.loads(m), "guess_model": g, "created_at": at,
                      "masks": masks.get((u, k), {}), "in_round": since is None or at > since}
                     for u, k, s, e, c, m, g, at in rows],
            "trust": {u: trust(sum(m for m, _ in checks[u]), sum(t for _, t in checks[u]))
                      for u in people}}


def read_gold(folder: Path, set_code: str) -> tuple[list[Photo], list[Photo]]:
    """(train, scored) photos of a set's gold marks: the first 20 in the gold order are the ones
    the current detector learned from. Squares come from the research cache of SAM's masks."""
    import csv
    marks_f, cache = folder / "gold" / "marks.json", folder / "gold" / "labels32.npz"
    if not marks_f.exists():
        return [], []
    if not cache.exists() or cache.stat().st_mtime <= marks_f.stat().st_mtime:
        raise ValueError(f"{cache} is missing or older than marks.json: run the research "
                         "part_head.py once to write it")
    kept = list(csv.DictReader(open(folder / "kept.tsv", encoding="utf-8"), delimiter="\t"))
    marks = json.loads(marks_f.read_text(encoding="utf-8"))
    labels = np.load(cache, allow_pickle=True)["labels"].item()     # our own file; gold order
    z = np.load(folder / "feats32.npz")
    pos = {int(r): i for i, r in enumerate(z["index"])}
    X = z["X"]
    out: tuple[list[Photo], list[Photo]] = ([], [])
    for i, (row, lab) in enumerate(labels.items()):
        k = kept[row]
        grid = tuple(int(v) for v in z["grid"][pos[row]])
        pts = [(q, p, 1.0) for q, p in marked_points(marks[k["photo_key"]].get("clicks") or {}, grid)]
        out[0 if i < GOLD_TRAIN else 1].append(
            Photo(k["photo_key"], k["record_key"], k["label"], set_code, grid,
                  np.array(X[pos[row]]), lab, np.ones(len(lab), np.float32), pts, gold=True))
    return out


def read_features(folder: Path, keys: set[str]) -> dict[str, dict]:
    import csv
    kept = list(csv.DictReader(open(folder / "kept.tsv", encoding="utf-8"), delimiter="\t"))
    z = np.load(folder / "feats32.npz")
    X = z["X"]
    return {kept[r]["photo_key"]: {"X": np.array(X[i]), "name": kept[r]["label"],
                                   "grid": tuple(int(v) for v in z["grid"][i])}
            for i, r in enumerate(int(v) for v in z["index"]) if kept[r]["photo_key"] in keys}


def round_photos(store: dict, feats: dict, ok: dict, model: Path, model_sha: str, set_code: str,
                 gold_records: set[str]) -> tuple[list[Photo], list[Photo], Counter]:
    """(photos to train on, photos fit to score against, why others were left out). Scoring
    takes only colors a person made themselves (a photo that only agreed with Vision's guess
    would favour the detector that guessed) and only people whose colors count fully."""
    left: Counter = Counter()
    by_photo: dict[str, list] = defaultdict(list)
    for r in store["rows"]:
        if r["check"]:
            left["check photos, kept for scoring"] += 1
        elif r["key"] not in ok:
            left["not cleared for training now"] += 1
        elif ok[r["key"]]["record_key"] in gold_records:
            left["another photo of a check observation"] += 1
        elif r["key"] not in feats:
            left["no patch features on this PC"] += 1
        elif store["trust"][r["user"]] <= 0:
            left["check score under 50%"] += 1
        else:
            by_photo[r["key"]].append(r)
    train, scorable = [], []
    for key, rows in sorted(by_photo.items()):
        f = feats[key]
        guess, _ = cp.head_predict(model, f["X"])
        n = f["grid"][0] * f["grid"][1]
        guess = guess[:n]
        full, marked = [], []
        for r in rows:
            t = store["trust"][r["user"]]
            lab = square_labels(r["masks"], f["grid"])
            pts = marked_points(r["entry"].get("clicks") or {}, f["grid"])
            if (pts or r["masks"]) and t == 1.0:
                marked.append(Coloring(t, lab, pts))
            if r["entry"].get("accepted"):
                if r["guess_model"] != model_sha:      # it agreed with some other guess
                    if not (pts or r["masks"]):
                        left["agreed with an earlier detector's guess"] += 1
                        continue
                else:
                    group = cp.group_or_general(r["entry"].get("group")
                                                or cp.group_for_name(f["name"]))
                    own = cp.fitted_labels(guess, group)
                    lab = np.where(lab > 0, lab, own)
                    if not (pts or r["masks"]):
                        t *= W_ACCEPTED
            full.append(Coloring(t, lab, pts))
        args = (key, ok[key]["record_key"], f["name"], set_code, f["grid"], f["X"][:n], guess)
        if full:
            train.append(from_colorings(*args, full))
        if marked:
            scorable.append(from_colorings(*args, marked))
    return train, scorable, left


# --- training ---------------------------------------------------------------------------------------

def allowed() -> np.ndarray:
    """[codes, codes] bool: which answers meet each label. A part is met by itself or a finer
    part of it; a STRICT one by itself only. "Fungus" (an edge square) is met by any part."""
    n = max(cp.CODES.values()) + 1
    A = np.zeros((n, n), bool)
    for name, c in cp.CODES.items():
        for other, k in cp.CODES.items():
            A[c, k] = name in cp.ancestors(other) and name not in STRICT
        A[c, c] = True
    return A


def train_head(photos: list[Photo], seed: int = 0, epochs: int = EPOCHS) -> dict:
    """The part head on these photos' squares: the current detector's recipe (one hidden layer
    on the two DINOv3 blocks, rarer parts weighted up by the square root of their rarity)."""
    import torch
    X, y, w = [], [], []
    for p in photos:
        on = (p.labels != LEFT_OUT) & (p.weight > 0)
        X.append(p.X[on]), y.append(p.labels[on]), w.append(p.weight[on])
        if p.points:
            X.append(p.X[[q for q, _, _ in p.points]])
            y.append(np.array([c for _, c, _ in p.points], np.int8))
            w.append(np.array([W_CLICK * t for _, _, t in p.points], np.float32))
    if not X or not sum(len(v) for v in y):
        raise ValueError("nothing to train on")
    torch.manual_seed(seed)
    A = torch.from_numpy(allowed())
    K = A.shape[0]
    Xt = torch.from_numpy(np.concatenate(X))
    yt = torch.from_numpy(np.concatenate(y).astype(np.int64))
    wt = torch.from_numpy(np.concatenate(w).astype(np.float32))
    sample = Xt[torch.randperm(len(Xt))[:50000]].float()
    mu, sd = sample.mean(0), sample.std(0) + 1e-6
    freq = torch.bincount(yt, minlength=K).float()
    cw = torch.where(freq > 0, (freq.sum() / freq.clamp(min=1)).sqrt(), torch.zeros_like(freq))
    wt = wt * cw[yt] / cw[yt].mean()
    net = torch.nn.Sequential(torch.nn.Linear(Xt.shape[1], cp.HIDDEN), torch.nn.GELU(),
                              torch.nn.Dropout(0.2), torch.nn.Linear(cp.HIDDEN, K))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    net.train()
    for _ in range(epochs):
        perm = torch.randperm(len(yt))
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            logp = torch.log_softmax(net((Xt[b].float() - mu) / sd), -1)
            lp = torch.logsumexp(logp.masked_fill(~A[yt[b]], -1e9), -1)
            loss = -(lp * wt[b]).sum() / wt[b].sum()
            opt.zero_grad(), loss.backward(), opt.step()
    net.eval()
    return {"state": net.state_dict(), "mu": mu, "sd": sd, "K": K, "in_dim": Xt.shape[1],
            "squares": {cp.NAME[c]: int(v) for c, v in enumerate(freq.tolist()) if v}}


def head_answers(ck: dict, photos: list[Photo]) -> dict[str, np.ndarray]:
    """A trained head's part code per square, by photo."""
    import torch
    net = torch.nn.Sequential(torch.nn.Linear(ck["in_dim"], cp.HIDDEN), torch.nn.GELU(),
                              torch.nn.Dropout(0.2), torch.nn.Linear(cp.HIDDEN, ck["K"]))
    net.load_state_dict(ck["state"])
    net.eval()
    out = {}
    with torch.no_grad():
        for p in photos:
            x = (torch.from_numpy(p.X.astype(np.float32)) - ck["mu"].float()) / ck["sd"].float()
            out[p.key] = net(x).argmax(-1).numpy().astype(np.int8)
    return out


# --- scoring -----------------------------------------------------------------------------------------

def per_photo(photos: list[Photo], answers: dict[str, np.ndarray], part: int | None) -> np.ndarray:
    """[photos, 4]: marked spots of the part, those the detector names right, squares the
    detector calls the part, those that are it. part None: every marked spot."""
    out = np.zeros((len(photos), 4))
    for i, p in enumerate(photos):
        a = answers[p.key]
        pts = [(q, c) for q, c, _ in p.points if part is None or c == part]
        out[i, 0] = len(pts)
        out[i, 1] = sum(names_it(a[q], c) for q, c in pts)
        if part is not None:
            # Only squares someone put a part or background on: an edge square ("fungus") or
            # one left out says nothing about whether the call was right.
            for q in np.flatnonzero((p.labels != LEFT_OUT) & (p.labels != cp.CODES["fungus"])):
                if names_it(a[q], part):
                    out[i, 2] += 1
                    out[i, 3] += names_it(p.labels[q], part)
    return out


def _share(hit: float, n: float) -> float | None:
    return round(float(hit / n), 4) if n else None


def verdict(before: np.ndarray, after: np.ndarray) -> str:
    """better / worse / same / too few, for the share of marked spots named right: the change's
    95% range over photos (photos drawn again with replacement, both detectors on the same
    draw) must stay on one side of zero."""
    has = before[:, 0] > 0
    if has.sum() < MIN_PHOTOS or before[:, 0].sum() < MIN_SQUARES:
        return "too few"
    n, d = before[has, 0], (after[has, 1] - before[has, 1])
    draw = np.random.default_rng(0).integers(0, len(n), (DRAWS, len(n)))
    lo, hi = np.percentile(d[draw].sum(1) / n[draw].sum(1), [2.5, 97.5])
    return "better" if lo > 0 else "worse" if hi < 0 else "same"


def compare(photos: list[Photo], old: dict, new: dict, part: str | None) -> dict:
    """One line of the report: a part on these photos, before and after."""
    code = cp.CODES[part] if part else None
    b, a = per_photo(photos, old, code), per_photo(photos, new, code)
    out = {"photos": int((b[:, 0] > 0).sum()), "squares": int(b[:, 0].sum()),
           "before": _share(b[:, 1].sum(), b[:, 0].sum()),
           "after": _share(a[:, 1].sum(), a[:, 0].sum()), "verdict": verdict(b, a)}
    if part:
        out["called_before"] = {"squares": int(b[:, 2].sum()), "right": _share(b[:, 3].sum(), b[:, 2].sum())}
        out["called_after"] = {"squares": int(a[:, 2].sum()), "right": _share(a[:, 3].sum(), a[:, 2].sum())}
    return out


def pictures(photos: list[Photo], old: dict, new: dict, n: int = PICTURES) -> list[dict]:
    """Held-back round photos to show before and after: those whose marked spots changed most,
    the best change and the worst one in turn, so a report never shows only its wins. Check
    photos are never pictured: that would tell people which ones they are."""
    scored = []
    for p in photos:
        if p.gold or not p.points:
            continue
        b = sum(names_it(old[p.key][q], c) for q, c, _ in p.points)
        a = sum(names_it(new[p.key][q], c) for q, c, _ in p.points)
        scored.append((a - b, p, b, a))
    scored.sort(key=lambda s: (-s[0], s[1].key))
    order = []
    while scored and len(order) < n:
        order.append(scored.pop(0 if len(order) % 2 == 0 else -1))
    return [{"photo_key": p.key, "record_key": p.record_key, "name": p.name, "grid": list(p.grid),
             "spots": len(p.points), "right_before": b, "right_after": a,
             "before": old[p.key].tolist(), "after": new[p.key].tolist()} for _, p, b, a in order]


def next_target(parts: list[dict], marked: dict[str, int]) -> dict | None:
    """The part to ask for next: of those too few to tell even by the five-way check, the one
    marked on the fewest photos; with none, the one named right least often. Cut open and the "unsure" buttons are about the
    photo, not a part to look for."""
    rows = [r for r in parts if r["part"] not in ("section", "hymenium", "fungus")]
    if not rows:
        return None
    few = [r for r in rows if r["verdict"] == r["cross"]["verdict"] == "too few"]
    if few:
        r = min(few, key=lambda r: (marked.get(r["part"], 0), r["part"]))
        return {"part": r["part"], "label": r["label"], "why": "too few",
                "marked_photos": marked.get(r["part"], 0),
                "scored_photos": max(r["photos"], r["cross"]["photos"])}
    rows = [{**r, "after": (r if r["verdict"] != "too few" else r["cross"])["after"]} for r in rows]
    r = min(rows, key=lambda r: (r["after"], r["part"]))
    return {"part": r["part"], "label": r["label"], "why": "lowest", "after": r["after"],
            "marked_photos": marked.get(r["part"], 0), "scored_photos": r["photos"]}


# --- the round -----------------------------------------------------------------------------------------

def _sha(f: Path) -> str:
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def cleared_photos(data: Path, keys: list[str]) -> dict[str, dict]:
    """color_parts.cleared against the data folder's releases and manifest, read-only."""
    def ro(p: Path):
        return sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True)
    rel, man = ro(data / "research-releases" / "v1" / "release.sqlite"), ro(data / "manifest.sqlite")
    tst = ro(data / "research-releases" / "v1-test" / "release.sqlite")
    try:
        records = frozenset(r for (r,) in tst.execute("select record_key from records"))
        return cp.cleared(rel, man, records, sorted(keys))
    finally:
        rel.close(), man.close(), tst.close()


def run(data: Path, store_file: Path, set_code: str, number: int, out_dir: Path, model: Path,
        since: str | None = None, test: bool = False, epochs: int = EPOCHS, note=print) -> dict:
    """Retrain on a round, score old and new, write <out>/<set>-<n>/model.pt and report.json."""
    import torch
    out = Path(out_dir) / f"{set_code}-{number}"
    if (out / "model.pt").exists() or (out / "report.json").exists():
        raise ValueError(f"{out} already holds a detector or report; give another --out")
    started = time.time()
    folder = data / cp.SET_BY_CODE[set_code].folder
    store = read_store(store_file, set_code, since)
    model_sha = _sha(model)

    gold = {s.code: read_gold(data / s.folder, s.code) for s in cp.SETS}
    gold_train = [p for tr, _ in gold.values() for p in tr]
    gold_scored = {code: sc for code, (_, sc) in gold.items() if sc}
    gold_records = {p.record_key for tr, sc in gold.values() for p in tr + sc}
    note(f"gold marks: {len(gold_train)} photos to train on, "
         f"{sum(len(v) for v in gold_scored.values())} to score")

    keys = {r["key"] for r in store["rows"] if not r["check"]}
    ok = cleared_photos(data, sorted(keys))
    train, scorable, left = round_photos(store, read_features(folder, keys & set(ok)), ok, model,
                                         model_sha, set_code, gold_records)
    held = [p for p in scorable if fold_of(p.record_key) == HELD_FOLD]
    held_records = {p.record_key for p in held}
    fit = [p for p in train if fold_of(p.record_key) != HELD_FOLD]
    # Held back, but nothing on it fit to score against: neither trained on nor scored.
    waste = len([p for p in train if fold_of(p.record_key) == HELD_FOLD]) - len(held)
    if waste:
        left["held back, but not fit to score against"] += waste
    if not fit:
        raise ValueError("no colorings to train on in this copy: " + (json.dumps(dict(left)) or ""))
    assert not {p.record_key for p in fit} & (held_records | gold_records)
    note(f"round: {len(train)} photos usable, {len(fit)} to train on, {len(held)} held back; "
         f"left out {dict(left)}")

    ck = train_head(gold_train + fit, epochs=epochs)
    squares = ck.pop("squares")
    note(f"trained on {sum(squares.values()):,} squares ({time.time() - started:.0f} s)")

    here = gold_scored.get(set_code, []) + held
    everything = here + [p for c, v in gold_scored.items() if c != set_code for p in v] + scorable
    everything = list({p.key: p for p in everything}.values())
    old_ck = torch.load(model, map_location="cpu", weights_only=False)
    old, new = head_answers(old_ck, everything), head_answers(ck, everything)

    # The five-way check: each round photo scored by a detector that never saw its observation.
    unseen = {p.key: new[p.key] for p in held}
    for f in range(FOLDS):
        fold = [p for p in scorable if fold_of(p.record_key) == f]
        if f == HELD_FOLD or not fold:
            continue
        rest = [p for p in train if fold_of(p.record_key) != f]
        if not rest:
            continue
        unseen.update(head_answers(train_head(gold_train + rest, epochs=epochs), fold))
        note(f"five-way check: fold {f} scored on {len(fold)} photos ({time.time() - started:.0f} s)")
    cross = [p for p in scorable if p.key in unseen]

    # A set of one group names its parts by that group's buttons; a mixed set by plain names.
    group = cp.GROUP_BY_CODE["gilled"] if set_code == "gilled" else None
    marked = Counter()
    for p in train:
        for c in {c for _, c, _ in p.points}:
            marked[cp.NAME[c]] += 1
    used = {cp.NAME[c] for p in here + cross for _, c, _ in p.points}
    shown = sorted(used | {b for b in (group.parts if group else ())
                           if b not in ("fungus", "section", "hymenium")}, key=cp._sort_key)
    parts = [{"part": part, "label": group.label_of(part) if group else cp.LABELS[part],
              "color": cp.COLOURS[part], **compare(here, old, new, part),
              "cross": compare(cross, old, unseen, part), "marked_photos": marked.get(part, 0)}
             for part in shown]

    in_round = [r for r in store["rows"] if r["in_round"]]
    fixes: dict[str, Counter] = defaultdict(Counter)
    for r in in_round:
        fixes[r["user"]].update(r["missed"])
    everyone = Counter()
    for c in fixes.values():
        everyone.update(c)
    people = sorted({r["user"] for r in in_round})
    report = {
        "version": 1, "set": set_code, "set_label": cp.SET_BY_CODE[set_code].label,
        "round": number, "test": bool(test),
        "made_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "since": since, "until": max((r["created_at"] for r in in_round), default=None),
        "colored": len({r["key"] for r in in_round}), "people": len(people),
        "target": cp.ROUND_TARGET,
        "trust": {"full": sum(store["trust"][u] == 1 for u in people),
                  "part": sum(0 < store["trust"][u] < 1 for u in people),
                  "none": sum(store["trust"][u] == 0 for u in people)},
        "trained": {"gold": len(gold_train), "round": len(fit)},
        "scored": {"gold": len(gold_scored.get(set_code, [])), "round": len(held),
                   "cross": len(cross)},
        "left_out": dict(left),
        "old": {"name": model.parent.name, "sha256": model_sha},
        "overall": {**compare(here, old, new, None), "cross": compare(cross, old, unseen, None)},
        "parts": parts,
        "other_sets": [{"set": c, "label": cp.SET_BY_CODE[c].label, **compare(v, old, new, None)}
                       for c, v in gold_scored.items() if c != set_code],
        "pictures": pictures(held, old, new),
        "fixes": [{"part": p, "label": group.label_of(p) if group else cp.LABELS[p], "photos": n}
                  for p, n in sorted(everyone.items(), key=lambda kv: (-kv[1], kv[0]))],
        "by_person": {u: {"photos": len({r["key"] for r in in_round if r["user"] == u}),
                          "fixes": dict(fixes[u])} for u in people},
        "next": next_target(parts, marked),
    }
    out.mkdir(parents=True, exist_ok=True)
    torch.save(ck, out / "model.pt")
    report["new"] = {"name": out.name, "sha256": _sha(out / "model.pt")}
    (out / "report.json").write_text(json.dumps(report), encoding="utf-8")
    note(f"wrote {out} ({time.time() - started:.0f} s)")
    return report


def summary(report: dict) -> str:
    """The report as text, for the terminal."""
    def pc(v):
        return "  -  " if v is None else f"{v * 100:4.0f}%"
    lines = [f"Round {report['round']}, {report['set_label']}{' (TEST DATA)' if report['test'] else ''}: "
             f"{report['colored']} photos by {report['people']} people"]
    for r in [{"label": "All parts", **report["overall"]}] + report["parts"]:
        x = r["cross"]
        lines.append(f"  {r['label'][:22]:22} {pc(r['before'])} -> {pc(r['after'])}  {r['verdict']:8} "
                     f"({r['squares']} spots, {r['photos']} photos)   five-way {pc(x['before'])} -> "
                     f"{pc(x['after'])}  {x['verdict']:8} ({x['squares']}, {x['photos']})")
    for r in report["other_sets"]:
        lines.append(f"  {r['label'][:22]:22} {pc(r['before'])} -> {pc(r['after'])}  {r['verdict']}")
    return "\n".join(lines)


# --- copying the live colorings (read only) --------------------------------------------------------------

# Runs on the server through `python3 -`: opens the file read-only, prints it as SQL and writes
# nothing there. One transaction, so the copy is of one moment.
REMOTE_DUMP = """import sqlite3, sys
c = sqlite3.connect('file:%s?mode=ro', uri=True)
c.execute('begin')
sys.stdout.reconfigure(encoding='utf-8', newline='\\n')
for line in c.iterdump():
    print(line)
"""


def copy_store(host: str, remote: str, dest: Path, runner=subprocess.run) -> int:
    """Copy the live color-parts.sqlite to `dest` over SSH without writing on the server.
    Returns how many colorings it holds. Refuses to write over a file."""
    dest = Path(dest)
    if dest.exists():
        raise ValueError(f"{dest} exists; give a new file name")
    if any(ch in remote for ch in "'\"\\%\n"):
        raise ValueError("odd characters in the remote path")
    got = runner(["ssh", host, "python3 -"], input=(REMOTE_DUMP % remote).encode(),
                 capture_output=True, check=False)
    if got.returncode != 0:
        raise ValueError(f"the copy failed: {got.stderr.decode(errors='replace')[-400:]}")
    sql = got.stdout.decode("utf-8")
    if not sql.rstrip().endswith("COMMIT;"):
        raise ValueError("the copy was cut short; nothing was kept")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    part.unlink(missing_ok=True)
    con = sqlite3.connect(part)
    try:
        con.executescript(sql)
        n = con.execute("select count(*) from colorings").fetchone()[0]
    finally:
        con.close()
    part.replace(dest)
    return n


# --- reports the tab reads -----------------------------------------------------------------------------------

def read_reports(folder: Path, set_code: str) -> dict[int, dict]:
    """The finished rounds' reports of a set, by number: <folder>/rounds/<set>-<n>.json. A file
    that can't be read is skipped, never an error for the whole tab."""
    out = {}
    for f in sorted((Path(folder) / ROUNDS_DIR).glob(f"{set_code}-*.json")):
        try:
            r = json.loads(f.read_text(encoding="utf-8"))
            if r.get("version") == 1 and r.get("set") == set_code and isinstance(r.get("round"), int):
                out[r["round"]] = r
        except (OSError, ValueError, AttributeError):
            continue
    return dict(sorted(out.items()))


def for_viewer(report: dict, user: str, model_sha256: str, may_show, url_of) -> dict:
    """What one person gets: their own part in the round and nobody else's, whether the new
    detector is the one in use, and only pictures Vision may still show."""
    out = {k: v for k, v in report.items() if k not in ("by_person", "pictures", "left_out")}
    labels = {f["part"]: f["label"] for f in report["fixes"]}
    mine = report["by_person"].get(user)
    out["you"] = mine and {"photos": mine["photos"], "fixes": [
        {"part": p, "label": labels.get(p, p), "photos": n}
        for p, n in sorted(mine["fixes"].items(), key=lambda kv: (-kv[1], kv[0]))]}
    out["in_use"] = bool(model_sha256) and report["new"]["sha256"] == model_sha256
    out["pictures"] = [{**p, "image": f"/api/color-parts/photo/{p['photo_key']}",
                        "observation_url": url_of(p["record_key"])}
                       for p in report["pictures"] if may_show(p["photo_key"])]
    return out


# --- commands ---------------------------------------------------------------------------------------------------

def add_commands(csub) -> None:
    q = csub.add_parser("retrain", help="retrain the part detector on a round's colorings, score "
                                        "it against the current one and write the round report "
                                        "(color_parts_round.py); a work PC, CPU only")
    q.add_argument("--data", required=True, help="the Vision data folder")
    q.add_argument("--store", required=True, help="a copy of color-parts.sqlite (copy-store)")
    q.add_argument("--set", default=cp.FIRST_SET, choices=[s.code for s in cp.SETS])
    q.add_argument("--round", type=int, required=True)
    q.add_argument("--since", help="count only colorings saved after this time as this round's "
                                   "(the last report's `until`); older ones still train")
    q.add_argument("--model", help="the current detector (default <data>/sae-parts/"
                                   "head_nogrid_strict-hymenium-stem/model.pt)")
    q.add_argument("--out", help="default <data>/color-parts/rounds-work")
    q.add_argument("--test", action="store_true", help="mark the report as made from test data")
    q = csub.add_parser("copy-store", help="copy the live colorings to this PC over SSH, "
                                           "reading only")
    q.add_argument("out", help="the file to write, e.g. <data>/color-parts/round-1.sqlite")
    q.add_argument("--host", default="mycomap-vision")
    q.add_argument("--remote", default="/srv/mycomap-vision/state/color-parts.sqlite")


def run_cli(args, out=print) -> int:
    try:
        if args.action == "copy-store":
            n = copy_store(args.host, args.remote, Path(args.out))
            out(f"{n} colorings copied to {args.out}")
            return 0
        data = Path(args.data)
        model = Path(args.model) if args.model else cp.default_model(data)
        report = run(data, Path(args.store), args.set, args.round,
                     Path(args.out) if args.out else data / "color-parts" / "rounds-work", model,
                     since=args.since, test=args.test, note=out)
        out(summary(report))
        return 0
    except ValueError as e:
        out(f"stopped: {e}")
        return 1
