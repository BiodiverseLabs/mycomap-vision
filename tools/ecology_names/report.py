"""Tables from the reported photos, with 95% intervals from resampling species (photos of one
species go together). Writes work/report.json and prints it.

The recommended rank was fixed before any reported photo was scored: the finest rank at which
the answers given were right as often as the target asks (species 90%, genus and family 95%)
and which at least 20% of the group's photos reached, there or finer; else "broad group"."""
import argparse, json
import numpy as np
from common import ORDERS, ROOT, WORK
from kinds import BROAD, kind, kinds_of
from map_names import load_taxa
from rollup import Rule, decide

NAMES = ("species", "genus", "family", "broad", "none")
GROUPS = ("trees", "other plants", "mosses and liverworts", "lichens", "slime molds", "insects",
          "spiders", "other animals", "fungi")


def interval(num, den, species, reps=2000, seed=1):
    """(share, low, high) of num/den, resampling species; Wilson's on the photos where every
    answer is right or wrong and resampling says nothing."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if den.sum() == 0:
        return None
    _, g = np.unique(species, return_inverse=True)
    a, b = np.bincount(g, num), np.bincount(g, den)
    p = a.sum() / b.sum()
    if 0 < p < 1:
        w = np.random.default_rng(seed).multinomial(len(a), np.full(len(a), 1 / len(a)), reps)
        with np.errstate(invalid="ignore", divide="ignore"):
            q = (w @ a) / (w @ b)
        lo, hi = np.nanpercentile(q, [2.5, 97.5])
    else:
        n, z = (b > 0).sum(), 1.96
        mid, half = (p + z * z / 2 / n) / (1 + z * z / n), z * np.sqrt(z * z / 4 / n / n) / (1 + z * z / n)
        lo, hi = max(0, mid - half), min(1, mid + half)
    return [round(float(x), 4) for x in (p, lo, hi)] + [int(den.sum())]


def measure(r, d, kinds, taxa, photos, on):
    """Everything the tables show, for the photos `on`."""
    on = np.flatnonzero(on)
    sp = np.array([photos[i]["species"] for i in on])
    truth, ids = r["truth"][on], r["ids"][on]
    rank, name = d[on, 0], d[on, 1]
    right = np.array([rk >= 0 and t[rk] == n for rk, n, t in zip(rank, name, truth)])
    level = np.where(rank < 0, 4, np.minimum(rank, 3))
    said = np.array([kind(int(n), taxa) if rk >= 0 else "" for rk, n in zip(rank, name)])
    true = np.array([kind(int(t[0]), taxa) for t in truth])
    broad = lambda a: np.array([BROAD.get(x, "") for x in a])
    ones = np.ones(len(on))
    fungal = np.isin(said, ["fungi", "lichens", "slime molds"])
    out = {"species": int(len(set(sp))), "photos": int(len(on)),
           "first": interval(ids[:, 0] == truth[:, 0], ones, sp),
           "five": interval((r["five"][on] == truth[:, :1]).any(1), ones, sp),
           "first_genus": interval(ids[:, 1] == truth[:, 1], ones, sp),
           "first_family": interval(ids[:, 2] == truth[:, 2], ones, sp),
           "wrong_life": interval((rank >= 0) & (broad(said) != broad(true)), ones, sp),
           "wrong_kind": interval((rank >= 0) & (said != true) & ~((rank == 6)), ones, sp),
           "called_fungal": interval(fungal, ones, sp),
           "called_fungus_kingdom": interval(broad(said) == "fungus", ones, sp),
           "kingdom_first": interval(ids[:, 6] == truth[:, 6], ones, sp)}
    for i, n in enumerate(NAMES):
        out[f"share_{n}"] = interval(level == i, ones, sp)
        if i < 4:
            out[f"right_{n}"] = interval(right & (level == i), level == i, sp)
    gf = (level == 1) | (level == 2)
    out["right_genus_family"] = interval(right & gf, gf, sp)
    reach, out["recommended"] = 0.0, "broad group"
    for n, want in (("species", .90), ("genus", .95), ("family", .95)):
        reach += out[f"share_{n}"][0]
        if out[f"right_{n}"] and out[f"right_{n}"][0] >= want and reach >= .20:
            out["recommended"] = n
            break
    return out


def stated(r, photos, on):
    """Is a stated percentage right that often? For species, genus and family: photos by the
    chance given to the first answer, with the mean chance and how many were right."""
    out, sp = {}, np.array([p["species"] for p in photos])[on]
    for i, rank in enumerate(NAMES[:3]):
        top, right = r["top"][on, i], (r["ids"][on, i] == r["truth"][on, i])
        out[rank] = [[lo, round(float(top[m].mean()), 3), interval(right[m], np.ones(m.sum()), sp[m])]
                     for lo in np.arange(0, 1, .1).round(1) for m in [(top >= lo) & (top < lo + .1 + 1e-6 * (lo > .85))]
                     if m.sum() >= 20]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="full,full+place,here,here+place")
    a = ap.parse_args()
    taxa = load_taxa(ROOT / "inat-taxonomy/taxa-2026-11-27.csv.gz")
    choices = json.loads((WORK / "choices.json").read_text())
    by_photo = {p["photo"]: p for p in json.loads((WORK / "photos.json").read_text())}
    added = set(np.load(WORK / "list.npz")["missing"].tolist())
    out = {}
    for label in a.runs.split(","):
        r = dict(np.load(WORK / f"reported-{label}.npz"))
        photos = [by_photo[int(p)] for p in r["photo"]]
        kinds = kinds_of(r["ids"], taxa)
        d = decide(r["ids"], r["top"], kinds, Rule(choices[label]["at"]))
        group = np.array([p["group"] for p in photos]); main_ = np.array([p["main"] for p in photos])
        strat = np.array([p["stratum"] for p in photos]); species = np.array([p["species"] for p in photos])
        new = np.isin(species, list(added))
        o = out[label] = {"groups": {}, "orders": {}, "strata": {}, "added": {}}
        for g in GROUPS:
            on = (group == g) & main_
            o["groups"][g] = measure(r, d, kinds, taxa, photos, on)
            o["strata"][g] = {s: measure(r, d, kinds, taxa, photos, on & (strat == s))
                              for s in ("common", "middle", "rare") if (on & (strat == s)).any()}
            o["added"][g] = {k: measure(r, d, kinds, taxa, photos, on & (new == v))
                             for k, v in (("ours", True), ("published", False)) if (on & (new == v)).any()}
        o["stated"] = {"all": stated(r, photos, main_), **{g: stated(r, photos, main_ & (group == g)) for g in GROUPS}}
        for order, oid in ORDERS.items():
            on = np.array([oid in taxa[s][2] and not (order == "bees and wasps" and ORDERS["ants"] in taxa[s][2])
                           for s in species]) & (group == "insects")
            o["orders"][order] = measure(r, d, kinds, taxa, photos, on)
    (WORK / "report.json").write_text(json.dumps(out, indent=1))
    pc = lambda x: "   -  " if x is None else f"{100 * x[0]:5.1f} [{100 * x[1]:.0f}-{100 * x[2]:.0f}]"
    for label, o in out.items():
        print("\n==", label)
        for part in ("groups", "orders"):
            for g, m in o[part].items():
                print(f"{g:24s} sp {m['species']:3d} ph {m['photos']:4d} | first {pc(m['first'])} five {pc(m['five'])}"
                      f" | species {pc(m['share_species'])} right {pc(m['right_species'])}"
                      f" | genus {pc(m['share_genus'])} right {pc(m['right_genus'])}"
                      f" | family {pc(m['share_family'])} right {pc(m['right_family'])}"
                      f" | broad {pc(m['share_broad'])} right {pc(m['right_broad'])} none {pc(m['share_none'])}"
                      f" | wrong life {pc(m['wrong_life'])} wrong kind {pc(m['wrong_kind'])}"
                      f" fungal {pc(m['called_fungal'])} | {m['recommended']}")


if __name__ == "__main__":
    main()
