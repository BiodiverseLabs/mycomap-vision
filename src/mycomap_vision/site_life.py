"""General names of life on the website's answers (Steve, 2026-12-17).

When MycoMap Vision decides that no photo of a find shows a fungus, or that it looks like a slime
mould, the Identify page answers with what the general names of life (life.py) make of the photos
(`other_life`), instead of stopping at "not a fungus". A find the gate is unsure of gets them too
(Steve, 2026-12-20), unless the general names themselves read it as a fungus: then MycoMap's own
look-alikes are the answer, and "Not a fungus? Likely genus Amanita" would contradict itself. In a
fungus find, a photo left out as no
fungus, or tagged a habitat photo (the host tree, the moss it grows in), gets an Ecology note
(`per_photo[i].ecology`) when the general names are sure of its genus.

Nothing is read twice: v2's own pass already gives BioCLIP 2.5's base vector of every photo (the
photo tagger and the quick check read it), and those are what the name list is compared with. So
the cost is the comparison alone, a fraction of a second, inside the same answer.

These names are never MycoMap Vision's: no chance is stated, and they never enter the fungus
answers, their statistics or the research pages. The developer API keeps its own route
(/api/v1/identify/life, life_api.py), which a caller chooses.

The state or province, used only to re-rank names by what is recorded there, comes from a grid
built from public boundary files: US Census counties and Statistics Canada census divisions
(`places.npz` in the list's folder, `mv life places FOLDER --boundaries ...`); without it, names
are not re-ranked. The older grid from the reference records' own stated states
(`--from-records`) is kept only as a fallback: where a state has few records, its neighbour's
records claim it (12 Delaware records let New Jersey's take most of Delaware). Off unless MV_SITE_LIFE is set and the list is served (MV_LIFE_DIR).
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import gzip
import hashlib
import json

import numpy as np

from . import config, life

SWITCH = "MV_SITE_LIFE"
PLACES = "places.npz"
STEP = 0.05                 # records grid: degrees a cell (~5 km); half-degree cells put border cities wrong
REACH = 80                  # records grid: cells an empty one may borrow its nearest state from (~400 km)
BOUNDARY_STEP = 0.02        # boundaries grid: degrees a cell (~2 km)
BOUNDARY_REACH = 50         # boundaries grid: cells a water or edge cell may borrow from (1 degree)
ECOLOGY_TYPES = ("habitat", "not_fungus")   # photo-type tags that may show the host or setting
LIFE_KEYS = ("answer", "likely_genus", "suggestions", "summary", "region")


def switched_on() -> bool:
    return (config.setting(SWITCH) or "").strip().lower() in ("1", "true", "on", "yes")


class Places:
    """A state or province for a point, from a grid of cells (the step is read from the file).
    `sources`: what the grid was made from, kept in the file for provenance."""

    def __init__(self, lat0: float, lng0: float, step: float, codes: list[str], grid: np.ndarray,
                 sources: list[str] | tuple = ()):
        self.lat0, self.lng0, self.step, self.codes, self.grid = lat0, lng0, step, codes, grid
        self.sources = list(sources)

    @classmethod
    def load(cls, path: Path) -> "Places":
        z = np.load(path, allow_pickle=False)
        sources = [str(c) for c in z["sources"]] if "sources" in z.files else []
        return cls(float(z["lat0"]), float(z["lng0"]), float(z["step"]),
                   [str(c) for c in z["codes"]], z["grid"], sources)

    def at(self, lat: float | None, lng: float | None) -> str | None:
        if lat is None or lng is None:
            return None
        i = int(np.floor((lat - self.lat0) / self.step))
        j = int(np.floor((lng - self.lng0) / self.step))
        if not (0 <= i < self.grid.shape[0] and 0 <= j < self.grid.shape[1]):
            return None
        k = int(self.grid[i, j])
        return self.codes[k - 1] if k > 0 else None

    def save(self, path: Path) -> None:
        extra = {"sources": np.array(self.sources)} if self.sources else {}
        np.savez_compressed(path, lat0=self.lat0, lng0=self.lng0, step=self.step,
                            codes=np.array(self.codes), grid=self.grid, **extra)


def _spread(grid: np.ndarray, reach: int) -> np.ndarray:
    """Each empty cell takes its nearest filled one's state, a cell at a time up to `reach`
    cells away (four-way steps), never round the grid's edge."""
    rows, cols = grid.shape
    filled = grid.copy()
    for _ in range(reach):
        grown = filled.copy()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            shifted = np.zeros_like(filled)      # moved one cell, never wrapped round the edge
            shifted[max(di, 0):rows + min(di, 0), max(dj, 0):cols + min(dj, 0)] = \
                filled[max(-di, 0):rows + min(-di, 0), max(-dj, 0):cols + min(-dj, 0)]
            take = (grown == 0) & (shifted > 0)
            grown[take] = shifted[take]
        filled = grown
    return filled


def build_places(points, regions: dict[str, str], *, lat0: float = 14.0, lat1: float = 84.0,
                 lng0: float = -170.0, lng1: float = -50.0, step: float = STEP,
                 reach: int = REACH) -> Places:
    """The grid from (latitude, longitude, state or province name or code) points: each cell
    takes the state most of its points name, and an empty cell its nearest filled one within
    `reach` cells. `regions` is the list's code -> name."""
    by_name = {name.lower(): code for code, name in regions.items()}
    codes = sorted(regions)
    index = {c: i + 1 for i, c in enumerate(codes)}
    rows, cols = int(round((lat1 - lat0) / step)), int(round((lng1 - lng0) / step))
    votes: dict[tuple[int, int], Counter] = {}
    for lat, lng, where in points:
        if lat is None or lng is None or not where:
            continue
        code = where.upper() if where.upper() in index else by_name.get(str(where).lower())
        if code is None:
            continue
        i, j = int(np.floor((lat - lat0) / step)), int(np.floor((lng - lng0) / step))
        if 0 <= i < rows and 0 <= j < cols:
            votes.setdefault((i, j), Counter())[code] += 1
    grid = np.zeros((rows, cols), np.uint8)
    for (i, j), c in votes.items():
        grid[i, j] = index[c.most_common(1)[0][0]]
    return Places(lat0, lng0, step, codes, _spread(grid, reach), ["reference records"])


def read_boundaries(paths) -> tuple[list[dict], list[str]]:
    """Features and source lines from boundary files: GeoJSON-like JSON (gzipped or not) whose
    features carry a postal `stateCode` (at the top or in `properties`) and a Polygon or
    MultiPolygon `geometry` in WGS84 longitude, latitude. Each file's source line is its own
    `source` text, else its name, with its sha256 so the grid says exactly what it came from."""
    features, sources = [], []
    for path in paths:
        path = Path(path)
        raw = path.read_bytes()
        data = json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
        for f in data["features"]:
            code = f.get("stateCode") or (f.get("properties") or {}).get("stateCode")
            features.append({"stateCode": code, "geometry": f["geometry"]})
        sources.append(f"{path.name} sha256:{hashlib.sha256(raw).hexdigest()[:16]}: "
                       f"{data.get('source') or 'no source line'}")
    return features, sources


def _outer_rings(geometry: dict):
    """Each polygon's outer ring, west of the antimeridian. Holes are left out: in county and
    census-division files a hole is another division of the same state, or water, which the
    spread fills. A ring crossing the antimeridian (the Aleutians) keeps its western points."""
    polys = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
    for poly in polys:
        ring = np.asarray(poly[0], float)
        if (ring[:, 0] > 0).any() and (ring[:, 0] < 0).any():
            ring = ring[ring[:, 0] <= 0]
        if len(ring) >= 3 and ring[:, 0].max() <= 0:
            yield ring


def build_places_from_boundaries(features, regions: dict[str, str], *, lat0: float = 14.0,
                                 lat1: float = 84.0, lng0: float = -170.0, lng1: float = -50.0,
                                 step: float = BOUNDARY_STEP, reach: int = BOUNDARY_REACH,
                                 sources: list[str] | tuple = ()) -> Places:
    """The grid from boundary polygons (`read_boundaries`): each cell takes the state whose
    county or division holds the cell's centre (the first polygon to claim it), then water and
    edge cells take their nearest state within `reach` cells. A state code not in `regions`
    (PR, GU, VI, AS, MP) is skipped. Unlike the records grid, a state with few records is still
    its own: the line is drawn by the boundary, not by who collected nearby."""
    codes = sorted(regions)
    index = {c: i + 1 for i, c in enumerate(codes)}
    rows, cols = int(round((lat1 - lat0) / step)), int(round((lng1 - lng0) / step))
    grid = np.zeros((rows, cols), np.uint8)
    for f in features:
        k = index.get(f.get("stateCode"))
        if k is None:
            continue
        for ring in _outer_rings(f["geometry"]):
            i0 = max(int(np.floor((ring[:, 1].min() - lat0) / step)), 0)
            i1 = min(int(np.floor((ring[:, 1].max() - lat0) / step)) + 1, rows)
            j0 = max(int(np.floor((ring[:, 0].min() - lng0) / step)), 0)
            j1 = min(int(np.floor((ring[:, 0].max() - lng0) / step)) + 1, cols)
            if i0 >= i1 or j0 >= j1:
                continue
            x1, y1 = ring[:, 0], ring[:, 1]
            x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
            sub = grid[i0:i1, j0:j1]
            xc = lng0 + (np.arange(j0, j1) + .5) * step          # cell centres
            for r, i in enumerate(range(i0, i1)):                  # scanline at the centre row
                y = lat0 + (i + .5) * step
                m = (y1 <= y) != (y2 <= y)                         # edges crossing this row
                if not m.any():
                    continue
                xs = np.sort(x1[m] + (y - y1[m]) * (x2[m] - x1[m]) / (y2[m] - y1[m]))
                inside = np.searchsorted(xs, xc) % 2 == 1          # odd crossings to the west
                row = sub[r]
                row[inside & (row == 0)] = k
    return Places(lat0, lng0, step, codes, _spread(grid, reach), list(sources))


class SiteLife:
    """Adds the general names to one model's answer, from the photos' BioCLIP 2.5 vectors."""

    def __init__(self, identifier: "life.LifeIdentifier", places: Places | None = None):
        self.identifier, self.places = identifier, places

    @classmethod
    def load(cls, folder: Path, identifier: "life.LifeIdentifier") -> "SiteLife":
        places = Places.load(folder / PLACES) if (folder / PLACES).exists() else None
        return cls(identifier, places)

    def region(self, lat: float | None, lng: float | None) -> str | None:
        code = self.places.at(lat, lng) if self.places is not None else None
        return code if code in self.identifier.regions else None

    def add(self, result: dict, bases: list, lat: float | None = None,
            lng: float | None = None) -> dict:
        """`result` with `other_life` for a find with no fungus, a slime mould, or one the gate is
        unsure of that the general names don't read as a fungus; else with
        Ecology notes on its left-out photos. `bases`: each photo's BioCLIP 2.5 vector, in the
        order sent; None where there is none, and then nothing is added."""
        gate = result.get("gate") or {}
        verdict = gate.get("verdict")
        if verdict is None or not bases:
            return result
        region = self.region(lat, lng)
        if verdict in ("not_fungus", "unsure") or gate.get("looks_like") == "slime":
            if any(b is None for b in bases):
                return result
            out = self.identifier.identify(np.stack([np.asarray(b) for b in bases]), region)
            # Unsure and not a slime mould: only when the general names don't read a fungus.
            if (verdict == "unsure" and gate.get("looks_like") != "slime"
                    and life_kind(out) in (None, life.FUNGUS)):
                return result
            result["other_life"] = {k: out[k] for k in LIFE_KEYS}
            return result
        if verdict != "fungus":
            return result
        for p in result.get("per_photo") or []:
            i = p.get("photo")
            if not isinstance(i, int) or not 0 <= i < len(bases) or bases[i] is None:
                continue
            if not ecology_photo(p):
                continue
            note = ecology_note(self.identifier.identify(np.asarray(bases[i])[None], region))
            if note:
                p["ecology"] = note
        return result


def ecology_photo(p: dict) -> bool:
    """A photo of a fungus find that may show its host or setting: left out as no fungus, or
    tagged a habitat photo."""
    if (p.get("gate") or {}).get("verdict") == "not_fungus":
        return True
    return ((p.get("photo_type") or {}).get("type") in ECOLOGY_TYPES)


def life_kind(out: dict) -> str | None:
    """What the general names read the photos as (life.KINDS): the answer's kind, else the
    first suggestion in the likely genus, else the first suggestion."""
    answer = out.get("answer") or {}
    if answer.get("kind"):
        return answer["kind"]
    suggestions = out.get("suggestions") or []
    genus = out.get("likely_genus")
    if genus:
        return next((s["kind"] for s in suggestions if s["name"].split(" ")[0] == genus["name"]),
                    None)
    return suggestions[0]["kind"] if suggestions else None


def ecology_note(out: dict) -> dict | None:
    """The genus the general names are sure of, and the species when sure; None when unsure, or
    when it reads a fungus (that is MycoMap Vision's to name)."""
    genus = out.get("likely_genus")
    if not genus or not genus.get("sure"):
        return None
    answer = out.get("answer") or {}
    kind = life_kind(out)
    if kind in (None, life.FUNGUS):
        return None
    pick = ("name", "common_name", "inat_taxon_id")
    return {"kind": kind, "genus": {k: genus.get(k) for k in pick},
            "species": ({k: answer.get(k) for k in pick} if answer.get("rank") == "species" else None)}
