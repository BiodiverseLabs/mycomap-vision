"""Put every name of the TreeOfLife list on an iNaturalist taxon, or as close above it as its
genus, family, order, class, phylum or kingdom is known there; then list the species recorded in
the US and Canada that the list lacks. Writes work/list.npz, work/missing.json, work/map.json."""
import collections, gzip, json, sys
import numpy as np
from common import INat, ROOT, WORK

RANKS = ("species", "genus", "family", "order", "class", "phylum", "kingdom")
KINGDOM = {"Animalia": 1, "Metazoa": 1, "Plantae": 47126, "Archaeplastida": 47126,
           "Fungi": 47170, "Chromista": 48222, "Bacillariophyta": 48222, "Protozoa": 47686,
           "Eumycetozoa": 47686, "Bacteria": 67333, "Viruses": 131236, "Archaea": 151817}
ENDINGS = ("orum", "arum", "ensis", "ense", "ium", "ius", "ia", "ii", "ae", "us", "um", "is", "es",
           "er", "ra", "rum", "on", "os", "a", "e", "i")


def stem(epithet):
    """An epithet without its Latin ending and doubled letters, so that smithi = smithii and
    albus = alba. Only ever compared inside one genus, and only when one species fits."""
    e = epithet.lower().replace("-", "")
    for s in sorted(ENDINGS, key=len, reverse=True):
        if e.endswith(s) and len(e) - len(s) >= 4:
            e = e[:-len(s)]
            break
    return "".join(c for i, c in enumerate(e) if i == 0 or c != e[i - 1])


def load_taxa(path):
    """{id: (name, rank, ancestor ids, active)}"""
    taxa = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        next(f)
        for line in f:
            i, anc, _, rank, name, active = line.rstrip("\n").split("\t")
            taxa[int(i)] = (name, rank, tuple(int(x) for x in anc.split("/") if x), active == "true")
    return taxa


def lineage(taxa, tid):
    """The taxon's own id and its ancestors' at RANKS; 0 where iNaturalist has none."""
    out = dict.fromkeys(RANKS, 0)
    for i in (*taxa[tid][2], tid):
        if i in taxa and taxa[i][1] in out:
            out[taxa[i][1]] = i
    return [out[r] for r in RANKS]


def choose(found, taxa, ranks, kingdom):
    """Which of several same-named taxa is meant: the same kingdom, then the most shared
    higher names, then an active one. In another kingdom only when a family, order or class
    is shared (slime molds filed as fungi), else it is a homonym and no match."""
    def shared(t):
        names = {taxa[a][0] for a in taxa[t][2] if a in taxa}
        return len(names & set(ranks[1:5]))
    same = [t for t in found if kingdom in taxa[t][2]]
    pool = same or [t for t in found if shared(t)]
    if not pool:
        return None
    return max(pool, key=lambda t: (shared(t), taxa[t][3], -t))


def main():
    names = json.load(open(ROOT / "tol200m/txt_emb_bioclip-2.5-vith14.json", encoding="utf-8"))
    taxa = load_taxa(ROOT / "inat-taxonomy/taxa-2026-11-27.csv.gz")
    print("taxa", len(taxa), flush=True)
    by_name, by_stem, above = (collections.defaultdict(list) for _ in range(3))
    for t, (name, rank, anc, active) in taxa.items():
        if rank == "species":
            by_name[name.lower()].append(t)
            g, _, e = name.partition(" ")
            if active and e:
                by_stem[g.lower(), stem(e)].append(t)
        elif rank in RANKS and active:
            above[rank, name.lower()].append(t)

    how, put, inactive = [], np.zeros(len(names), np.int64), {}
    for n, (ranks, _) in enumerate(names):
        k = KINGDOM.get(ranks[0], 0)
        genus, epithet = ranks[5].strip(), ranks[6].strip()
        t = choose(by_name.get(f"{genus} {epithet}".lower(), ()), taxa, ranks, k)
        if t:
            put[n] = t
            how.append("name" if taxa[t][3] else "inactive")
            if not taxa[t][3]:
                inactive.setdefault(t, []).append(n)
            continue
        fit = [t for t in by_stem.get((genus.lower(), stem(epithet)), ()) if k in taxa[t][2]]
        if len(fit) == 1:
            put[n] = fit[0]
            how.append("spelling")
            continue
        for rank, name in zip(RANKS[1:], (ranks[5], ranks[4], ranks[3], ranks[2], ranks[1], ranks[0])):
            t = choose(above.get((rank, name.lower()), ()), taxa, ranks, k) if name else None
            if t:
                put[n] = t
                break
        how.append("above" if put[n] else "none")
    print(collections.Counter(how), "inactive taxa to ask about", len(inactive), flush=True)
    if "--no-api" in sys.argv:
        return

    inat, now = INat(), {}
    ids = sorted(inactive)
    for a in range(0, len(ids), 200):
        r = inat.get("/v2/taxa", id=",".join(map(str, ids[a:a + 200])), per_page=200, is_active="false",
                     fields="(id:!t,is_active:!t,current_synonymous_taxon_ids:!t)")
        for t in r["results"]:
            cur = [c for c in t.get("current_synonymous_taxon_ids") or () if c in taxa and taxa[c][3]]
            if t.get("is_active"):
                cur = [t["id"]]
            now[t["id"]] = cur
        if a % 10000 == 0:
            print("synonyms", a, "of", len(ids), flush=True)
    for t, rows in inactive.items():
        cur = [c for c in now.get(t, ()) if taxa[c][1] == "species"]
        for n in rows:
            if len(cur) == 1:                       # a name since split up stays at its genus
                put[n], how[n] = cur[0], "synonym"
            else:
                line = lineage(taxa, t)
                put[n] = next((x for x in line[1:] if x and taxa[x][3]), line[-1])
                how[n] = "split" if len(cur) > 1 else "dropped"

    frames = json.loads((WORK / "frames.json").read_text())
    here = {int(t) for t in frames["us_ca_verifiable"]}
    mapped = np.isin(how, ["name", "spelling", "synonym"])
    have = set(put[mapped].tolist())
    missing = sorted(t for t in here if t in taxa and t not in have)
    lines = {t: lineage(taxa, t) for t in set(put.tolist()) - {0} | here & set(taxa)}
    ids = put.tolist() + missing
    leaf = np.array([lines.get(t, [0] * 7) for t in ids], np.int64)
    leaf[:len(names)][~mapped, 0] = 0
    np.savez(WORK / "list.npz", leaf=leaf, how=np.array(how + ["added"] * len(missing)),
             missing=np.array(missing, np.int64), us_ca=np.array(sorted(here), np.int64))
    by_k = collections.defaultdict(collections.Counter)
    for h, (ranks, _) in zip(how, names):
        by_k[ranks[0]][h] += 1
    lack = collections.Counter(taxa[lines[t][6]][0] if lines[t][6] else "?" for t in missing)
    all_here = collections.Counter(taxa[lines[t][6]][0] if lines[t][6] else "?" for t in here if t in taxa)
    report = {"names": len(names), "how": collections.Counter(how),
              "by_kingdom": {k: v for k, v in by_k.items() if sum(v.values()) > 100},
              "species_on_list": len(have), "us_ca_species": len(here),
              "us_ca_missing": len(missing), "missing_by_kingdom": lack, "us_ca_by_kingdom": all_here,
              "new_since_taxonomy_file": len(here - set(taxa))}
    (WORK / "map.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
