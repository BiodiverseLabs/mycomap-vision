"""Choose the settings on the settings photos alone. Writes work/choices.json.

1. Temperature and place rule: the ones giving the true species, genus and family the highest
   chance (least mean -log), for each list, with and without place.
2. The least chance for an answer, per kind of life named and per rank: the lowest at which
   the settings photos answered there were right as often as the target asks, with one standard
   error to spare. A rank that can't reach it for at least 5% of that kind is switched off."""
import argparse, itertools, json, time
import numpy as np, torch
from common import WORK
from kinds import KINDS, kinds_of
from map_names import lineage
from rollup import Rule
from score import SCALE, Scorer, load_photos

TARGET = {"species": .90, "genus": .95, "family": .95, "broad": .95, "kingdom": .98}
GRID = np.round(np.arange(.10, .996, .01), 3)
OFF = 2.0


def losses(s, photos, v, configs, batch=32):
    """Mean -log chance of the true species, genus and family for every configuration."""
    tree, total = s.tree, np.zeros((len(configs), 3))
    truth = np.array([lineage(s.taxa, p["species"]) for p in photos])
    lines = torch.as_tensor(np.column_stack([tree.species, tree.lines[:, 1:3]]), device=s.device)
    for a in range(0, len(photos), batch):
        z = tree.leaves(SCALE * torch.as_tensor(v[a:a + batch], device=s.device) @ s.v.T)
        hit = [lines[:, r][None] == torch.as_tensor(truth[a:a + batch, r:r + 1], device=s.device)
               for r in range(3)]
        for c, (temp, place) in enumerate(configs):
            q = z / temp
            if place:
                q = q + torch.stack([s.penalty(p["region"], *place, False)
                                     for p in photos[a:a + batch]])
            p = torch.softmax(q, 1)
            for r in range(3):
                total[c, r] -= (p * hit[r]).sum(1).clamp_min(1e-6).log().sum().item()
    return total / len(photos)


def thresholds(r, taxa):
    """Rule for the photos of one scoring run (see the module's note)."""
    ids, top, truth = r["ids"], r["top"], r["truth"]
    kinds = kinds_of(ids, taxa)
    at = {k: [OFF] * 7 for k in KINDS}
    open_ = np.ones(len(ids), bool)                   # photos no finer rank has answered
    for rank in range(3):                             # rank by rank, as decide() goes
        for k in KINDS:
            mine = open_ & (kinds[:, rank] == k) & (ids[:, rank] > 0)
            right = ids[:, rank] == truth[:, rank]
            want = TARGET[("species", "genus", "family")[rank]]
            of_kind = max(1, (kinds[:, 6] == k).sum() if rank else (kinds[:, 0] == k).sum())
            for t in GRID:
                on = mine & (top[:, rank] >= t)
                n = on.sum()
                if n < max(8, .05 * of_kind):
                    break
                acc = right[on].mean()
                if acc - np.sqrt(max(acc * (1 - acc), .02) / n) >= want:
                    at[k][rank] = float(t)
                    open_ &= ~on
                    break
    # Above family the kinds are pooled: one bar for each rank, on the photos still unanswered.
    for rank in range(3, 7):
        mine = open_ & (ids[:, rank] > 0)
        right = ids[:, rank] == truth[:, rank]
        want = TARGET["kingdom" if rank == 6 else "broad"]
        for t in GRID:
            on = mine & (top[:, rank] >= t)
            n = on.sum()
            if n < 20:
                break
            acc = right[on].mean()
            if acc - np.sqrt(max(acc * (1 - acc), .005) / n) >= want:
                for k in KINDS:
                    at[k][rank] = float(t)
                open_ &= ~on
                break
    return Rule(at)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", default="bioclip-2.5-336")
    ap.add_argument("--lists", default="full,here"); ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--more", action="store_true", help="keep the lists already chosen")
    a = ap.parse_args()
    kept = WORK / "choices.json"
    out = json.loads(kept.read_text()) if a.more else {}
    for which in a.lists.split(","):
        if a.gpu:
            import gpu_gate
            gpu_gate.wait()
        s = Scorer(which, "cuda" if a.gpu else "cpu")
        photos, v = load_photos("settings", a.photos)
        t0 = time.time()
        temps = [(t, None) for t in (.7, 1.0, 1.2, 1.4, 1.6, 2.0)]
        l = losses(s, photos, v, temps)
        temp = temps[int(l.mean(1).argmin())][0]
        print(which, "temperature", temp, dict(zip([t for t, _ in temps], l.mean(1).round(3))), flush=True)
        grid = [(t, (how, w, f)) for t, how, w, f in itertools.product(
            (1.6, 2.0, 2.4), ("all", "class"), (.45, .6, .75), (6.0, 9.0))]
        l = losses(s, photos, v, grid)
        for i in np.argsort(l.mean(1))[:6]:
            print(" ", grid[i], l[i].round(3), flush=True)
        temp2, place = grid[int(l.mean(1).argmin())]
        print(which, "place", place, "temperature with place", temp2, f"{time.time() - t0:.0f}s", flush=True)
        for label, t, pl_ in ((which, temp, None), (which + "+place", temp2, place)):
            r = s.run(v, photos, t, *(pl_ or (None, 0.0, 0.0)))
            rule = thresholds(r, s.taxa)
            out[label] = {"list": which, "temp": t, "place": pl_, "at": rule.at}
            np.savez(WORK / f"settings-{label}.npz", **r, photo=[p["photo"] for p in photos])
            (WORK / "choices.json").write_text(json.dumps(out, indent=1))
            for k, v_ in rule.at.items():
                print("   ", label, k, v_, flush=True)
        del s


if __name__ == "__main__":
    main()
