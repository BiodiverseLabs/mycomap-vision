"""Further tables from the reported scores, for reading only: stated percentages, common against
rare, list lengths, our added names, and the most common confident mistakes."""
import collections, json
import numpy as np
from common import *
from map_names import load_taxa
from report import GROUPS

R = json.loads((WORK / "report.json").read_text())
f = lambda x: "  - " if x is None else f"{100*x[0]:.0f}[{100*x[1]:.0f}-{100*x[2]:.0f}]"
print("STATED, all groups: from, mean stated, right, photos")
for lab in ("full", "full+place"):
    for rk in ("species", "genus", "family"):
        print(lab, rk, [(lo, round(100 * m), f(i), i[3]) for lo, m, i in R[lab]["stated"]["all"][rk]])
print("\nCOMMON / MIDDLE / RARE, full+place: photos, first, five, share given species, right")
for g, s in R["full+place"]["strata"].items():
    print(f"{g:22s}", {k: (v["photos"], f(v["first"]), f(v["five"]), f(v["share_species"]), f(v["right_species"])) for k, v in s.items()})
print("\nOUR ADDED NAMES, full+place: species, first right")
for g, s in R["full+place"]["added"].items():
    print(f"{g:22s}", {k: (v["species"], f(v["first"])) for k, v in s.items()})
print("\nLIST LENGTH: first, five, share given species / right")
for g in GROUPS:
    print(f"{g:22s}", *(f"{l}: {f(m['first'])} {f(m['five'])} {f(m['share_species'])}/{f(m['right_species'])} {m['recommended']} |"
                        for l in ("full", "here", "full+place", "here+place") for m in [R[l]["groups"][g]]))
by = {p["photo"]: p for p in json.loads((WORK / "photos.json").read_text())}
print("\nFIRST NAME RIGHT, other lists")
for l in ("full", "published", "state-only", "full+place"):
    r = dict(np.load(WORK / f"reported-{l}.npz"))
    ok = r["ids"][:, 0] == r["truth"][:, 0]
    gr = np.array([by[int(p)]["group"] if by[int(p)]["main"] else "x" for p in r["photo"]])
    print(l, {g: round(100 * ok[gr == g].mean(), 1) for g in GROUPS})
taxa = load_taxa(ROOT / "inat-taxonomy/taxa-2026-11-27.csv.gz")
nm = lambda t: taxa[int(t)][0] if int(t) in taxa else "-"
r = dict(np.load(WORK / "reported-full+place.npz"))
for title in ("bees and wasps", "trees", "other plants", "fungi", "other animals"):
    c = collections.Counter()
    for i, p in enumerate(r["photo"]):
        s = by[int(p)]
        line = taxa[s["species"]][2]
        mine = (47201 in line and 47336 not in line) if title == "bees and wasps" else (s["group"] == title and s["main"])
        if mine and r["ids"][i, 0] != r["truth"][i, 0] and r["top"][i, 0] > .7:
            c[nm(r["truth"][i, 0]) + " -> " + nm(r["ids"][i, 0])] += 1
    print("\nconfident misses,", title, sum(c.values()), c.most_common(14))

# What each group was called, the rule with species switched off, and each group as photographed.
from kinds import kind, kinds_of
from report import interval, measure
from rollup import Rule, decide
frames = {k: {int(t): n for t, n in v.items()} for k, v in json.loads((WORK / "frames.json").read_text()).items()}
base = frames["us_ca_verifiable"]
choices = json.loads((WORK / "choices.json").read_text())
photos = [by[int(p)] for p in r["photo"]]
group = np.array([p["group"] if p["main"] else "x" for p in photos]); sp = np.array([p["species"] for p in photos])
strat = np.array([p["stratum"] for p in photos]); kinds = kinds_of(r["ids"], taxa)
at = choices["full+place"]["at"]
d = decide(r["ids"], r["top"], kinds, Rule(at))
print("\nCALLED (share of photos), full+place")
for g in GROUPS:
    on = np.flatnonzero(group == g)
    c = collections.Counter(("(kingdom only) " if d[i, 0] == 6 else "") + kind(int(d[i, 1]), taxa) if d[i, 0] >= 0 else "no answer" for i in on)
    print(f"{g:22s}", {k: round(100 * v / len(on), 1) for k, v in c.most_common()})
off = decide(r["ids"], r["top"], kinds, Rule({k: [2.0] + v[1:] for k, v in at.items()}))
print("\nSPECIES SWITCHED OFF, full+place: share at genus / right, family / right")
for g in GROUPS:
    m = measure(r, off, kinds, taxa, photos, group == g)
    print(f"{g:22s}", f(m["share_genus"]), f(m["right_genus"]), "|", f(m["share_family"]), f(m["right_family"]))
print("\nAS PHOTOGRAPHED (strata weighted by their share of US and Canada observations), full+place")
trees = {t["id"] for t in json.loads(TREE_LIST.read_text(encoding="utf-8"))["trees"]}
def member(t, g):
    line = set(taxa[t][2]) if t in taxa else set()
    k = kind(t, taxa)
    return {"trees": t in trees, "other plants": k == "plants" and t not in trees}.get(g, k == g)
for g in GROUPS:
    from sample import stratum
    w = collections.Counter()
    for t, n in base.items():
        if member(t, g): w[stratum(n)] += n
    tot = sum(w.values()); ok = r["ids"][:, 0] == r["truth"][:, 0]; named = d[:, 0] == 0
    s = {k: w[k] / tot for k in w if (strat[group == g] == k).any()}
    get = lambda x, on: sum(v * x[(group == g) & (strat == k) & on].mean() for k, v in s.items() if ((group == g) & (strat == k) & on).any())
    share = sum(v * named[(group == g) & (strat == k)].mean() for k, v in s.items())
    good = sum(v * (named & ok)[(group == g) & (strat == k)].mean() for k, v in s.items())
    print(f"{g:22s} common share {100*w['common']/tot:.0f}% | first right {100*get(ok, np.ones(len(ok), bool)):.0f}% | given a species {100*share:.0f}%, right {100*good/share if share else 0:.0f}%")
