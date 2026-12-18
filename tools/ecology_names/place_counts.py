"""How many observations of each taxon every state and province has, from iNaturalist's Open
Data file (already on this PC). Only counts are written: no coordinates, no observers.

Left out: anything observed from 2026-04-01 on, so no test photo is in its own evidence."""
import gzip, io, sys
import numpy as np, polars as pl, shapefile, shapely
from shapely.geometry import shape
from common import OPEN_DATA, ROOT, WORK, regions

STEP, W, E, S, N = 0.02, -180.0, -50.0, 18.0, 84.0
CUT = "2026-04-01"


def grid():
    codes = dict(regions(), HI="Hawaii")
    r = shapefile.Reader(str(ROOT / "natural-earth/ne_10m_admin_1_states_provinces.zip"))
    names = sorted(codes)
    g = np.zeros((int(round((N - S) / STEP)), int(round((E - W) / STEP))), np.uint8)
    lat, lon = S + STEP * (np.arange(g.shape[0]) + .5), W + STEP * (np.arange(g.shape[1]) + .5)
    found = set()
    for sr in r.iterShapeRecords():
        iso = sr.record["iso_3166_2"]
        if iso[:3] not in ("US-", "CA-") or iso[3:] not in codes:
            continue
        geo = shape(sr.shape.__geo_interface__)
        x0, y0, x1, y1 = geo.bounds
        i = np.flatnonzero((lat >= y0) & (lat <= y1)); j = np.flatnonzero((lon >= x0) & (lon <= x1))
        shapely.prepare(geo)
        xx, yy = np.meshgrid(lon[j], lat[i])
        sub = g[i[0]:i[-1] + 1, j[0]:j[-1] + 1]
        sub[shapely.contains_xy(geo, xx, yy)] = names.index(iso[3:]) + 1
        found.add(iso[3:])
    assert found == set(codes), set(codes) - found
    for _ in range(12):                  # shores and coastal water: the nearest land, ~25 km
        for ax, d in ((0, 1), (0, -1), (1, 1), (1, -1)):
            m = np.roll(g, d, ax)
            g = np.where(g == 0, m, g)
    return g, names


def main():
    g, names = grid()
    print("grid ready", flush=True)
    total, rest, rows = None, b"", 0
    f = gzip.open(OPEN_DATA / "observations.csv.gz", "rb")
    head = f.readline()
    while True:
        block = f.read(1 << 28)
        if not block and not rest:
            break
        buf = rest + block
        cut = buf.rfind(b"\n") + 1 if block else len(buf)
        rest, buf = buf[cut:], buf[:cut]
        d = pl.read_csv(io.BytesIO(head + buf), separator="\t", quote_char=None,
                        infer_schema=False,
                        columns=["latitude", "longitude", "taxon_id", "quality_grade", "observed_on"])
        rows += len(d)
        d = d.with_columns(pl.col("latitude", "longitude").cast(pl.Float64, strict=False),
                           pl.col("taxon_id").cast(pl.Int64, strict=False)).filter(
            pl.col("latitude").is_between(S, N - STEP), pl.col("longitude").is_between(W, E - STEP),
            pl.col("taxon_id").is_not_null(), pl.col("observed_on") < CUT,
            pl.col("quality_grade").is_in(["research", "needs_id"]))
        code = g[((d["latitude"].to_numpy() - S) / STEP).astype(int),
                 ((d["longitude"].to_numpy() - W) / STEP).astype(int)]
        c = (pl.DataFrame({"taxon_id": d["taxon_id"], "region": code,
                           "research": d["quality_grade"] == "research"})
             .filter(pl.col("region") > 0).group_by("taxon_id", "region")
             .agg(pl.len().alias("seen").cast(pl.Int64), pl.col("research").sum().cast(pl.Int64)))
        total = c if total is None else (pl.concat([total, c]).group_by("taxon_id", "region")
                                         .agg(pl.col("seen", "research").sum()))
        print(rows, total["seen"].sum(), flush=True)
        if not block:
            break
    total = total.with_columns(pl.Series("region", [names[i - 1] for i in total["region"]]))
    total = total.sort("taxon_id", "region")
    np.savez_compressed(WORK / "place_counts.npz", taxon=total["taxon_id"].to_numpy(),
                        region=total["region"].to_numpy().astype("U2"), seen=total["seen"].to_numpy(),
                        research=total["research"].to_numpy())


if __name__ == "__main__":
    main()
