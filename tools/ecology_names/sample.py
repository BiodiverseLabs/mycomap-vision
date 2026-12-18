"""Pick the test species and one openly licensed, research-grade photo per observation.

Species: 100 of each group's common (over 2,000 observations in the US and Canada), middling
(200 to 2,000) and rare (under 200) species, at random among those with a usable photo in the
reported window; what a stratum lacks is filled from the others. Six insect orders are topped up
to 100 species each; those extra species count only in the orders' own rows.

Photos: the first photo of up to 5 observations per species by different observers (3 for the
settings), drawn at random, none from an observer with 20 already. No observer of a reported
photo is in the settings. Kept: ids, licence, date, state. Never asked for: coordinates, names."""
import collections, json, random, sys
from common import *
from frames import GROUPS
from map_names import load_taxa

FIELDS = ("(id:!t,uuid:!t,created_at:!t,place_ids:!t,captive:!t,user:(id:!t),"
          "taxon:(id:!t,rank:!t,ancestor_ids:!t),photos:(id:!t,license_code:!t,url:!t))")


def stratum(n):
    return "common" if n > 2000 else "middle" if n >= 200 else "rare"


def draw(pool, base, want, rng):
    """`want` species of `pool`, a third from each stratum, short strata filled from the rest."""
    by = {s: sorted(t for t in pool if stratum(base.get(t, 0)) == s)
          for s in ("common", "middle", "rare")}
    for v in by.values():
        rng.shuffle(v)
    out = []
    for left, s in zip((3, 2, 1), sorted(by, key=lambda s: len(by[s]))):
        out += by[s][:(want - len(out)) // left]
    if len(out) < want:
        rest = sorted(set(pool) - set(out))
        rng.shuffle(rest)
        out += rest[:want - len(out)]
    return out


def main():
    rng = random.Random(20261216)
    frames = {k: {int(t): n for t, n in v.items()}
              for k, v in json.loads((WORK / "frames.json").read_text()).items()}
    base = frames["us_ca_verifiable"]
    taxa = load_taxa(ROOT / "inat-taxonomy/taxa-2026-11-27.csv.gz")
    trees = {t["id"] for t in json.loads(TREE_LIST.read_text(encoding="utf-8"))["trees"]}
    places = {int(k): v for k, v in json.loads((WORK / "places.json").read_text()).items()}
    plan = []
    for part, want, (d1, d2) in (("reported", 300, REPORTED), ("settings", 120, SETTINGS)):
        f = {g: set(frames[f"{part}:{g}"]) & set(taxa) for g in GROUPS}
        pools = {"trees": f["vascular"] & trees, "other plants": f["vascular"] - trees,
                 "mosses and liverworts": f["bryo"], "lichens": f["lichens"],
                 "slime molds": f["slime"], "insects": f["insects"], "spiders": f["spiders"],
                 "other animals": f["animals"] - f["insects"] - f["spiders"],
                 "fungi": f["fungi"] - f["lichens"]}
        for g, pool in pools.items():
            got = draw(pool, base, want, rng)
            print(part, g, "of", len(pool), collections.Counter(stratum(base.get(t, 0)) for t in got))
            plan += [(part, g, t, True) for t in got]
        if part == "settings":
            continue
        main_insects = {t for p, g, t, _ in plan if g == "insects"}
        for order, oid in ORDERS.items():
            pool = {t for t in f["insects"] if oid in taxa[t][2]}
            if order == "bees and wasps":
                pool -= f["ants"]
            have = pool & main_insects
            more = draw(pool - have, base, max(0, 100 - len(have)), rng)
            print(part, order, "of", len(pool), "had", len(have))
            plan += [(part, "insects", t, False) for t in more]

    kept_only = "--so-far" in sys.argv          # only the answers already on disk; asks nothing
    inat, used, photos, seen_obs, spoken_for = INat(kept_only=kept_only), collections.Counter(), [], set(), set()
    for n, (part, g, t, in_main) in enumerate(plan):
        if part == "settings" and not spoken_for:
            spoken_for = {p["observer"] for p in photos}
            used.clear()
        d1, d2 = REPORTED if part == "reported" else SETTINGS
        try:
            r = inat.get("/v2/observations", taxon_id=str(t), place_id=US_CA, quality_grade="research",
                         photo_license=LICENCES, created_d1=d1, created_d2=d2, order_by="random",
                         per_page=40, fields=FIELDS)
        except LookupError:
            continue
        mine = set()
        for o in r["results"]:
            u = o["user"]["id"]
            ph = next((p for p in o["photos"] if p.get("license_code") in LICENCES.split(",")
                       and "inaturalist-open-data" in p["url"]), None)
            state = next((places[p] for p in o["place_ids"] if p in places), None)
            if (not ph or not state or o.get("captive") or u in mine or u in spoken_for
                    or used[u] >= 20 or o["id"] in seen_obs):
                continue
            mine.add(u); used[u] += 1; seen_obs.add(o["id"])
            photos.append({"part": part, "group": g, "main": in_main, "species": t,
                           "stratum": stratum(base.get(t, 0)), "records": base.get(t, 0),
                           "observation": o["id"], "uuid": o["uuid"], "observer": u,
                           "uploaded": o["created_at"][:10], "region": state, "photo": ph["id"],
                           "url": ph["url"], "licence": ph["license_code"]})
            if len(mine) == (5 if part == "reported" else 3):
                break
        if n % 100 == 0:
            print(n, "of", len(plan), "photos", len(photos), "asked", inat.asked, flush=True)
    (WORK / "photos.json").write_text(json.dumps(photos))
    print("photos", collections.Counter((p["part"], p["group"], p["main"]) for p in photos))


if __name__ == "__main__":
    main()
