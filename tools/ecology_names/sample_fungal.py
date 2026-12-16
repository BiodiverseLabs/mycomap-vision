"""Lichen and slime mold photos for the comparison with the fungus model: uploaded from
2026-10-15 on (after its sealed out-of-domain set was built), none in the sealed v1-test (by
record id alone), none the fungus model trained on or holds, nor a cross-posted twin of one."""
import collections, json, random, sqlite3, sys
import numpy as np
from common import *
from sample import FIELDS, stratum

DATA = ROOT.parent
SINCE = "2026-10-15"


def held():
    """Observation ids to leave out, by rule. Of the sealed release only source_id is read."""
    ro = lambda p: sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True)
    ids = lambda rows: {int(x) for (x,) in rows if x and str(x).isdigit()}
    with ro(DATA / "research-releases/v1-test/release.sqlite") as c:
        sealed = ids(c.execute("select source_id from records where source = 'inat'"))
    with ro(DATA / "v25-launch/manifest.sqlite") as c:
        known = ids(c.execute("select observation_id from records"))
    with open(DATA / "twins-links-inat-mo-2026-10-18.tsv", encoding="utf-8") as f:
        next(f)
        links = {int(line.split("\t")[0]) for line in f}      # the iNaturalist side of each pair
    return {"sealed v1-test": sealed, "fungus model's records": known, "cross-posted twins": links}


def main(out):
    inat, rng = INat(), random.Random(1015)
    places = {int(k): v for k, v in json.loads((WORK / "places.json").read_text()).items()}
    base = {int(k): v for k, v in json.loads((WORK / "frames.json").read_text())["us_ca_verifiable"].items()}
    rules, dropped, photos = held(), collections.Counter(), []
    print({k: len(v) for k, v in rules.items()})
    for group, taxon in (("lichens", LECANOROMYCETES), ("slime molds", SLIME)):
        below, seen = None, []
        while True:
            extra = {"id_below": below} if below else {}
            r = inat.get("/v2/observations", taxon_id=str(taxon), place_id=US_CA, quality_grade="research",
                         photo_license=LICENCES, created_d1=SINCE, created_d2=REPORTED[1],
                         order_by="id", order="desc", per_page=200, fields=FIELDS, **extra)
            if not r["results"]:
                break
            seen += r["results"]; below = r["results"][-1]["id"]
        rng.shuffle(seen)
        mine = collections.defaultdict(set)
        for o in seen:
            line = o["taxon"]["ancestor_ids"]
            sp = o["taxon"]["id"] if o["taxon"]["rank"] == "species" else next(
                (t for t in reversed(line) if t in base), None)
            ph = next((p for p in o["photos"] if p.get("license_code") in LICENCES.split(",")
                       and "inaturalist-open-data" in p["url"]), None)
            state = next((places[p] for p in o["place_ids"] if p in places), None)
            assert o["created_at"][:10] >= SINCE
            if not sp or not ph or not state:
                dropped[group, "no species, open photo or state"] += 1
                continue
            hit = next((k for k, v in rules.items() if o["id"] in v), None)
            if hit:
                dropped[group, hit] += 1
                continue
            if len(mine[sp]) >= 5 or o["user"]["id"] in mine[sp]:
                continue
            mine[sp].add(o["user"]["id"])
            photos.append({"group": group, "species": sp, "stratum": stratum(base.get(sp, 0)),
                           "observation": o["id"], "region": state, "photo": ph["id"], "url": ph["url"],
                           "licence": ph["license_code"], "uploaded": o["created_at"][:10]})
        print(group, "observations", len(seen), "photos", sum(p["group"] == group for p in photos),
              "species", len(mine), flush=True)
    print("dropped", dict(dropped))
    json.dump({"photos": photos, "dropped": {" | ".join(k): v for k, v in dropped.items()}}, open(out, "w"))


if __name__ == "__main__":
    main(sys.argv[1])
