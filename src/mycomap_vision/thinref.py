"""A species' chance as far as its references can carry it (Steve, 2026-11-29).

Vision's chance is one softmax per rank with one fitted temperature (identify.py), so it
does not know how many DNA-verified records stand behind a name: one reference specimen
that happens to look like the photo can read 96%. On 50 records DNA-validated after v2's
cut, "settled" species answers resting on one reference were wrong both times (at 85% and
96%), those on 5-19 right about 7 times in 10, those on 20+ about 29 in 30.

Two adjustments, species only, applied where the chances are made (identify._ranks, so the
ranked names, the likely names' stated chances, a named record's position and the nightly
answers all agree):

  cap      a species with a single reference record never reads above SINGLE_CAP (0.49).
           Until 2026-12-20 that kept it under the settled rule's 0.50, so it was never the
           answer headline or the API's `confident`. Since then (settled.py: a 30-point lead
           over the next species at any chance) it can be, when nothing else comes within
           30 points and its genus is at 0.70 or more (2026-12-21); the "single DNA-verified specimen" hint still says so.
  depth    each candidate's chance times its reference band's factor, fitted on the
           comparison's held-out records (evaluate.py: fit_depth) so a band's chances
           average what that band actually gets right; never above 1. Until a comparison
           has fitted them there are no factors and only the cap applies.

Which names are in a likely set is still decided on the chances the sets were fitted on
(likely.py), so their stated coverage stays true; only the chance shown beside them moves.
"""

from __future__ import annotations

import numpy as np

SINGLE_CAP = 0.49
# Reference bands for the factors; the first is the cap's own.
DEPTH_BANDS = ((1, 1, "1"), (2, 4, "2-4"), (5, 19, "5-19"), (20, 99, "20-99"),
               (100, 10**9, "100+"))
MIN_BAND_RECORDS = 30      # fewer held-out records in a band: no factor for it
# Photo-count bands (Steve, 2026-11-29: "adjust the chances themselves by photo count, the
# way the reference-count fix does"), fitted and applied the same way: none until fitted.
PHOTO_BANDS = ((1, 1, "1"), (2, 2, "2"), (3, 3, "3"), (4, 10**6, "4+"))


def band(refs: int) -> str:
    """The band a reference count falls in (0 reads as the single band)."""
    n = max(1, int(refs))
    for lo, hi, label in DEPTH_BANDS:
        if lo <= n <= hi:
            return label
    return DEPTH_BANDS[-1][2]


def _band_of(n: int, bands) -> str:
    n = max(1, int(n))
    for lo, hi, label in bands:
        if lo <= n <= hi:
            return label
    return bands[-1][2]


def fit_depth(rows, bands=DEPTH_BANDS) -> dict:
    """The factors from held-out answers: `rows` are (reference records of the top species,
    its stated chance, whether it was right). Per band: how many, their mean chance, how many
    were right, and `factor` = min(1, right share / mean chance), or None below
    MIN_BAND_RECORDS records. `bands`: the reference bands, or PHOTO_BANDS (fit_photos)."""
    acc: dict[str, list] = {label: [0, 0.0, 0] for _, _, label in bands}
    for refs, conf, right in rows:
        a = acc[_band_of(refs, bands)]
        a[0] += 1
        a[1] += float(conf)
        a[2] += int(bool(right))
    out = {}
    for label, (n, total, right) in acc.items():
        mean = total / n if n else None
        factor = None
        if n >= MIN_BAND_RECORDS and mean:
            factor = round(min(1.0, (right / n) / mean), 4)
        out[label] = {"n": n, "mean_confidence": None if mean is None else round(mean, 4),
                      "right": right, "factor": factor}
    return {"bands": out, "min_band_records": MIN_BAND_RECORDS}


def fit_photos(rows) -> dict:
    """fit_depth by how many photos answered: `rows` are (photos, top species chance, right)."""
    return fit_depth(rows, PHOTO_BANDS)


def photo_factor(calibration: dict | None, n_photos: int | None, rank: str = "species") -> float | None:
    """The fitted factor for an answer from `n_photos` photos, or None (none fitted, or not known)."""
    if not n_photos:
        return None
    fit = ((calibration or {}).get("photos") or {}).get(rank) or {}
    b = (fit.get("bands") or {}).get(_band_of(n_photos, PHOTO_BANDS)) or {}
    return b.get("factor") if isinstance(b, dict) else None


def factors(calibration: dict | None, rank: str = "species") -> dict[str, float]:
    """The fitted factors of a calibration (evaluate.latest_calibration's `depth`), by band;
    empty when none were fitted."""
    fit = ((calibration or {}).get("depth") or {}).get(rank) or {}
    return {label: b["factor"] for label, b in (fit.get("bands") or {}).items()
            if isinstance(b, dict) and b.get("factor") is not None}


def adjust(conf: np.ndarray, refs: np.ndarray, band_factors: dict[str, float] | None = None,
           photos: float | None = None) -> np.ndarray:
    """The chances of one rank's names (`conf`, aligned with `refs`, their reference records),
    scaled by their band's factor and by the answer's photo-count factor (`photos`, below 1
    only), with the single-reference cap last. A new array."""
    out = np.asarray(conf, dtype=np.float64).copy()
    if photos is not None and photos < 1.0:
        out *= photos
    refs = np.asarray(refs, dtype=np.int64)
    if band_factors:
        for lo, hi, label in DEPTH_BANDS:
            f = band_factors.get(label)
            if f is not None and f < 1.0:
                sel = (refs >= lo) & (refs <= hi) if lo > 1 else refs <= 1
                out[sel] *= f
    single = refs <= 1
    out[single] = np.minimum(out[single], SINGLE_CAP)
    return out
