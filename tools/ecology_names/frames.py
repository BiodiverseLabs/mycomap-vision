"""The lists the sample is drawn from: every species iNaturalist has recorded in the US and
Canada, and for each group the research-grade species with openly licensed photos uploaded in
the reported and the settings window. Also the place ids of the states and provinces."""
import json
from common import *

GROUPS = {"vascular": TRACHEOPHYTA, "bryo": f"{BRYOPHYTA},{MARCHANTIOPHYTA},{HORNWORTS}",
          "lichens": LECANOROMYCETES, "slime": SLIME, "insects": INSECTS, "spiders": SPIDERS,
          "animals": ANIMALS, "fungi": FUNGI, "ants": ORDERS["ants"]}


def counts(inat, **params):
    out, page = {}, 1
    while True:
        r = inat.get("/v2/observations/species_counts", per_page=500, page=page, place_id=US_CA,
                     fields="(count:!t,taxon:(id:!t,name:!t,rank:!t))", **params)
        out.update({x["taxon"]["id"]: x["count"] for x in r["results"]
                    if x["taxon"]["rank"] == "species"})
        if page * 500 >= r["total_results"] or not r["results"]:
            return out
        page += 1


def main():
    inat = INat()
    assert inat.get("/v2/taxa", id=",".join(str(v) for k, v in GROUPS.items() if k != "bryo"),
                    fields="(id:!t,name:!t,rank:!t)", per_page=30)
    names = inat.get("/v2/taxa", id=",".join(
        [str(v) for v in GROUPS.values()] + [str(v) for v in ORDERS.values()]),
        fields="(id:!t,name:!t,rank:!t)", per_page=50)
    for t in names["results"]:
        print(t["id"], t["rank"], t["name"], flush=True)
    places = {}
    for code, name in dict(regions(), HI="Hawaii").items():
        r = inat.get("/v1/places/autocomplete", q=name, per_page=30)
        hit = [p for p in r["results"] if p.get("admin_level") == 10
               and {1, 6712} & set(p.get("ancestor_place_ids") or [])]
        assert len(hit) >= 1, (name, [(p["name"], p.get("admin_level")) for p in r["results"]])
        exact = [p for p in hit if p["name"].lower() == name.lower()] or hit
        places[exact[0]["id"]] = code
        print(code, name, exact[0]["id"], exact[0]["name"], flush=True)
    (WORK / "places.json").write_text(json.dumps(places))
    out = {"us_ca_verifiable": counts(inat, verifiable="true")}
    print("US+CA", len(out["us_ca_verifiable"]), flush=True)
    for label, (d1, d2) in (("reported", REPORTED), ("settings", SETTINGS)):
        for g, taxon in GROUPS.items():
            out[f"{label}:{g}"] = counts(inat, taxon_id=str(taxon), quality_grade="research",
                                         photo_license=LICENCES, created_d1=d1, created_d2=d2)
            print(label, g, len(out[f"{label}:{g}"]), "asked", inat.asked, flush=True)
    (WORK / "frames.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
