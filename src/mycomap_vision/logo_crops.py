"""Find the Recovered labels crops that show nothing but a field slip's printed logo.

The specimen detector (slipcrop.py) takes the mushroom printed on many field slips for a
specimen. Pictures of one printed logo have nearly the same fingerprint whatever the record, and
no specimen crop comes near them. Measured on 22 Dec 2026 with v2: logo crops checked by eye
matched another one at 0.65 or more, 264 checked crops with a specimen at 0.36 or less, and all 98
crops drawn at random at 0.50 or more were logos, of three designs.

`mv feedback logo-crops` lists every crop at or above THRESHOLD, starting from a list already
known; `mv feedback seed --logo-crops` marks them (recovered_labels.seed_logo_crops). Run it after
each batch of new crops is embedded. It reads only: no photo, model or decision is touched."""

from __future__ import annotations

import csv
import io
import sqlite3
from pathlib import Path

import numpy as np

from .embed import crop_vector_id
from .recovered_labels import LOGO_COLUMNS

THRESHOLD = 0.50
MIN_KNOWN = 5           # known logo crops with a fingerprint, or the search refuses


def crop_vectors(conn: sqlite3.Connection, backbone: str, root: Path
                 ) -> tuple[np.ndarray, np.ndarray]:
    """(ids, unit vectors) of every crop `backbone` has embedded, one shard at a time: a crop's id
    is negative (embed.crop_vector_id), so no real photo's vector is read."""
    rows = conn.execute("select photo_id, shard, row from embeddings where backbone = ? and "
                        "photo_id < 0 order by shard, row", (backbone,)).fetchall()
    ids, parts = [], []
    for shard in sorted({r[1] for r in rows}):
        mine = [r for r in rows if r[1] == shard]
        v = np.load(Path(root) / f"shard-{shard:05d}.npy", mmap_mode="r")
        parts.append(np.asarray(v[[r[2] for r in mine]], np.float32))
        ids += [r[0] for r in mine]
    if not ids:
        return np.zeros(0, np.int64), np.zeros((0, 0), np.float32)
    vecs = np.concatenate(parts)
    return np.array(ids), vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)


def matches(ids: np.ndarray, vecs: np.ndarray, known: set[int]) -> dict[int, float]:
    """Each crop's best cosine match to a KNOWN logo crop other than itself."""
    at = np.flatnonzero(np.isin(ids, list(known)))
    if len(at) < MIN_KNOWN:
        raise ValueError(f"only {len(at)} known logo crops have a fingerprint of this model "
                         f"(at least {MIN_KNOWN} are needed)")
    best = np.empty(len(ids), np.float32)
    for a in range(0, len(ids), 4096):
        s = vecs[a:a + 4096] @ vecs[at].T
        s[ids[a:a + 4096, None] == ids[at][None, :]] = -1.0
        best[a:a + 4096] = s.max(1)
    return dict(zip(ids.tolist(), best.tolist()))


def read_list(path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def find(conn: sqlite3.Connection, backbone: str, root: Path, known: list[dict],
         threshold: float = THRESHOLD) -> tuple[list[dict], dict]:
    """The known list and every crop in use that matches it, as LOGO_COLUMNS rows, with counts. A
    known crop stays whatever it scores: it was judged before."""
    from .feedback import photo_id_of
    known_ids = {crop_vector_id(photo_id_of(r["photo_key"]), int(r["n"])) for r in known}
    score = matches(*crop_vectors(conn, backbone, root), known_ids)
    rows, new = list(known), 0
    for pid, n, key, *box in conn.execute(
            "select photo_id, n, photo_key, l, t, r, b from feedback_photo_crops "
            "order by photo_id, n"):
        i = crop_vector_id(pid, n)
        if i not in known_ids and score.get(i, -1.0) >= threshold:
            new += 1
            rows.append({"photo_key": key, "n": n, **dict(zip("ltrb", box)),
                         "score": round(score[i], 3)})
    return rows, {"known": len(known), "new": new, "crops_compared": len(score)}


def write_list(rows: list[dict], path) -> None:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=LOGO_COLUMNS, delimiter="\t", lineterminator="\n",
                       extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    Path(path).write_bytes(buf.getvalue().encode("utf-8"))
