"""Score test photos against the list and keep, per photo, only what the analysis needs: the
best taxon and chance at every rank, the top five species, and the chance and place of the
true one. Run on the CPU (the default) or, once it is clear, the GPU.

  score.py PART OUT --photos bioclip-2.5-336 --list full|known|here --temp 1.0
           [--place all|class --weight .45 --floor 4] [--hard]"""
import argparse, collections, json, time
import numpy as np, torch
from common import ROOT, WORK
from map_names import lineage, load_taxa
from rollup import Tree, place_penalty

SCALE = 98.8644790649414


def place_table(tree, taxa):
    """{state: records of every leaf}: a subspecies' records are its species'."""
    z = np.load(WORK / "place_counts.npz")
    ids, back = np.unique(z["taxon"], return_inverse=True)
    sp = np.array([lineage(taxa, int(t))[0] if int(t) in taxa else 0 for t in ids])[back]
    at = {int(s): i for i, s in enumerate(tree.species) if s}
    col = np.array([at.get(int(t), -1) for t in sp])
    out = {}
    for code in np.unique(z["region"]):
        on = (z["region"] == code) & (col >= 0)
        out[str(code)] = np.bincount(col[on], z["seen"][on], len(tree.species)).astype(np.int64)
    return out


class Scorer:
    def __init__(self, which="full", device="cpu"):
        z = np.load(WORK / "list.npz")
        leaf, how, here = z["leaf"], z["how"], set(z["us_ca"].tolist())
        use = {"full": None, "known": leaf[:, 0] > 0,
               "published": how != "added",
               "here": np.isin(leaf[:, 0], list(here))}[which]
        self.taxa = load_taxa(ROOT / "inat-taxonomy/taxa-2026-11-27.csv.gz")
        self.tree = Tree(leaf, use, device)
        v = np.load(WORK / "vectors.f16.npy", mmap_mode="r", allow_pickle=False)
        self.v = torch.as_tensor(np.array(v[self.tree.rows.cpu().numpy()], np.float32)).to(device)
        self.tree.rows = torch.arange(len(self.v), device=device)
        self.device, self.seen = device, None

    def penalty(self, region, how, weight, floor, hard):
        if self.seen is None:
            self.seen, self.kept = place_table(self.tree, self.taxa), {}
        key = (region, how, weight, floor, hard)
        if key not in self.kept:
            seen = self.seen.get(region, np.zeros(len(self.tree.species), np.int64))
            if hard:
                p = np.where(seen > 0, 0.0, -1e4)
            else:
                peer = (np.unique(self.tree.lines[:, 4], return_inverse=True)[1]
                        if how == "class" else np.zeros(len(seen), np.int64))
                p = place_penalty(seen, peer, weight, floor)
            self.kept[key] = torch.as_tensor(p, dtype=torch.float32, device=self.device)
        return self.kept[key]

    def run(self, vectors, photos, temp=1.0, place=None, weight=0.0, floor=0.0, hard=False, batch=32):
        out = collections.defaultdict(list)
        tree = self.tree
        for a in range(0, len(photos), batch):
            some = photos[a:a + batch]
            x = torch.as_tensor(vectors[a:a + batch], device=self.device)
            z = tree.leaves(SCALE * x @ self.v.T)
            if a == 0:
                assert torch.isfinite(z).all()
            z = z / temp
            if place or hard:
                z = z + torch.stack([self.penalty(p["region"], place, weight, floor, hard)
                                     for p in some])
            chances = tree.chances(z)
            ids, top = tree.best(chances)
            truth = np.array([lineage(self.taxa, p["species"]) for p in some])
            p_true = np.zeros(truth.shape, np.float32)
            for r in range(7):
                hit = tree.ids[r][None, :] == torch.as_tensor(truth[:, r:r + 1], device=self.device)
                p_true[:, r] = (chances[r] * hit).sum(1).cpu().numpy()
            named = chances[0].masked_fill(tree.ids[0] == 0, -1.0)
            five = tree.ids[0][named.topk(5, 1).indices].cpu().numpy()
            for k, val in (("ids", ids), ("top", top), ("truth", truth), ("p_true", p_true),
                           ("five", five)):
                out[k].append(val)
        return {k: np.concatenate(v) for k, v in out.items()}


def load_photos(part, name, tag=""):
    z = np.load(WORK / f"photos-{name}{tag}.npz")
    at = {int(p): i for i, p in enumerate(z["photo"])}
    photos = [p for p in json.loads((WORK / "photos.json").read_text())
              if p["part"] == part and p["photo"] in at]
    return photos, z["v"][[at[p["photo"]] for p in photos]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part"); ap.add_argument("out")
    ap.add_argument("--photos", default="bioclip-2.5-336")
    ap.add_argument("--list", default="full"); ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--place"); ap.add_argument("--weight", type=float, default=0.0)
    ap.add_argument("--floor", type=float, default=0.0); ap.add_argument("--hard", action="store_true")
    ap.add_argument("--gpu", action="store_true")
    a = ap.parse_args()
    if a.gpu:
        import gpu_gate
        gpu_gate.wait()
    s = Scorer(a.list, "cuda" if a.gpu else "cpu")
    photos, v = load_photos(a.part, a.photos)
    t0 = time.time()
    r = s.run(v, photos, a.temp, a.place, a.weight, a.floor, a.hard)
    print(a.out, len(photos), "photos", f"{time.time() - t0:.0f}s", "first right",
          (r["ids"][:, 0] == r["truth"][:, 0]).mean().round(4))
    np.savez(WORK / f"{a.out}.npz", **r, photo=[p["photo"] for p in photos])


if __name__ == "__main__":
    main()
