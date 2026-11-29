"""A species' chance as far as its references can carry it (Steve, 2026-11-29).

Vision's chance is one softmax per rank with one fitted temperature (identify.py), so it
does not know how many DNA-verified records stand behind a name: one reference specimen
that happens to look like the photo can read 96%. On 50 records DNA-validated after v2's
cut, "settled" species answers resting on one reference were wrong both times (at 85% and
96%), those on 5-19 right about 7 times in 10, those on 20+ about 29 in 30.

Two adjustments, species only, applied where the chances are made (identify._ranks, so the
ranked names, the likely names' stated chances, a named record's position and the nightly
answers all agree):

  cap      a species with a single reference record never reads above SINGLE_CAP (0.49):
           below the settled rule's 0.50, so it is never the answer headline, the API's
           `confident`, or "sure" in mycomap.org's collection rules.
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


def band(refs: int) -> str:
    """The band a reference count falls in (0 reads as the single band)."""
    n = max(1, int(refs))
    for lo, hi, label in DEPTH_BANDS:
        if lo <= n <= hi:
            return label
    return DEPTH_BANDS[-1][2]


def fit_depth(rows) -> dict:
    """The factors from held-out answers: `rows` are (reference records of the top species,
    its stated chance, whether it was right). Per band: how many, their mean chance, how many
    were right, and `factor` = min(1, right share / mean chance), or None below
    MIN_BAND_RECORDS records."""
    acc: dict[str, list] = {label: [0, 0.0, 0] for _, _, label in DEPTH_BANDS}
    for refs, conf, right in rows:
        a = acc[band(refs)]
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


def factors(calibration: dict | None, rank: str = "species") -> dict[str, float]:
    """The fitted factors of a calibration (evaluate.latest_calibration's `depth`), by band;
    empty when none were fitted."""
    fit = ((calibration or {}).get("depth") or {}).get(rank) or {}
    return {label: b["factor"] for label, b in (fit.get("bands") or {}).items()
            if isinstance(b, dict) and b.get("factor") is not None}


def adjust(conf: np.ndarray, refs: np.ndarray, band_factors: dict[str, float] | None = None
           ) -> np.ndarray:
    """The chances of one rank's names (`conf`, aligned with `refs`, their reference records),
    scaled by their band's factor and with the single-reference cap. A new array."""
    out = np.asarray(conf, dtype=np.float64).copy()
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
