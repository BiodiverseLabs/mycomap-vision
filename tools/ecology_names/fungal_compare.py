"""Stock BioCLIP 2.5 with the long name list beside the served fungus model, on the same lichen
and slime mold photos (sample_fungal.py). Both see the photo alone, then each also the state
(the fungus model's own place rule needs its place store, so it is run photos only).

The fungus model's files are opened read-only and its manifest is copied; everything made here goes to OUT.
Usage: fungal_compare.py SAMPLE.json OUT_DIR"""
import json, shutil, sqlite3, sys
from pathlib import Path
import numpy as np
import gpu_gate
from common import ROOT, WORK
from map_names import lineage, load_taxa
from report import interval

LAUNCH = ROOT.parent / "v25-launch"
MODEL = "bioclip-2.5-336-ft-20261122-171257"
METHOD = "nearest+mean-records-balanced"
NEAR = 4                         # dHash bits: the same picture


def main(sample, out):
    out = Path(out); out.mkdir(exist_ok=True)
    photos = json.loads(Path(sample).read_text())["photos"]
    import httpx
    from PIL import Image
    from mycomap_vision import dhash
    with httpx.Client(timeout=60, headers={"User-Agent": "ecology-name-test/1.0"}) as http:
        for p in photos:
            f = out / f"{p['photo']}.jpg"
            if not f.exists():
                f.write_bytes(http.get(p["url"].replace("/square.", "/medium.")).raise_for_status().content)
    hashes = np.array([dhash.dhash64((out / f"{p['photo']}.jpg").read_bytes()) for p in photos], np.uint64)
    with np.load(ROOT.parent / "twins.npz", allow_pickle=False) as z:
        ref = z["dhash"]
    same = np.array([int(np.bitwise_count(ref ^ h).min()) <= NEAR for h in hashes])
    print("same picture as a reference photo, dropped:", int(same.sum()))
    photos = [p for p, s in zip(photos, same) if not s]

    vectors = out / "vectors.npz"
    if not vectors.exists():
        gpu_gate.wait()
        from mycomap_vision.models import FinetunedBackbone
        net = FinetunedBackbone(MODEL, MODEL, root=LAUNCH / "pulled/models")
        tuned, base = [], []
        for i in range(0, len(photos), 16):
            a, b = net.encode_with_base([Image.open(out / f"{p['photo']}.jpg").convert("RGB")
                                         for p in photos[i:i + 16]])
            tuned.append(a); base.append(b)
        unit = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)
        np.savez(vectors, tuned=unit(np.concatenate(tuned)), base=unit(np.concatenate(base)))
        del net
    z = dict(np.load(vectors))
    taxa = load_taxa(ROOT / "inat-taxonomy/taxa-2026-11-27.csv.gz")
    old = np.array([p["species"] in taxa for p in photos])
    print("of species newer than the taxonomy file, dropped:", int((~old).sum()))
    photos, z = [p for p, o in zip(photos, old) if o], {k: v[old] for k, v in z.items()}

    from mycomap_vision.identify import Identifier
    copy = out / "manifest.sqlite"              # the loader upgrades what it opens: never the original
    if not copy.exists():
        with sqlite3.connect(f"file:{(LAUNCH / 'manifest.sqlite').as_posix()}?mode=ro", uri=True) as src, \
                sqlite3.connect(copy) as dst:
            src.backup(dst)
        shutil.copytree(LAUNCH / "taxonomy", out / "taxonomy", dirs_exist_ok=True)
    conn = sqlite3.connect(copy)
    fungus = Identifier(conn, MODEL, METHOD, embeddings_root=LAUNCH / "pulled/embeddings" / MODEL,
                        model_cache=out, photo_info=False, specimen_groups={})
    print("fungus model: records", fungus.records, "species", len(fungus.index.species))
    from score import Scorer
    choices = json.loads((WORK / "choices.json").read_text())
    stock = Scorer("full")
    names = {}
    known = json.load(open(ROOT / "tol200m/txt_emb_bioclip-2.5-vith14.json", encoding="utf-8"))
    for (ranks, _), t in zip(known, np.load(WORK / "list.npz")["leaf"][:, 0]):
        if t:
            names.setdefault(int(t), set()).add(f"{ranks[5]} {ranks[6]}".lower())
    said = {lab: stock.run(z["base"].astype(np.float32), photos, c["temp"], *(c["place"] or (None, 0, 0)))
            for lab, c in choices.items() if lab in ("full", "full+place")}
    held_species = {s.lower() for s in fungus.index.species}
    rows = []
    for i, p in enumerate(photos):
        line = lineage(taxa, p["species"])
        ok = names.get(p["species"], set()) | {taxa[p["species"]][0].lower()}
        genus, family = (taxa[t][0].lower() if t else None for t in line[1:3])
        r = fungus.identify_vectors(z["tuned"][i:i + 1].astype(np.float32), top_k=5)
        if i == 0:
            print("answer fields", {k: type(v).__name__ for k, v in r.items()})
        got = {k: [str(c["name"]).lower() for c in r["ranks"][k][:5]] for k in ("species", "genus", "family")}
        rows.append({"group": p["group"], "species": p["species"], "has_reference": bool(ok & held_species),
                     "fungus_first": got["species"][:1] != [] and got["species"][0] in ok,
                     "fungus_five": any(x in ok for x in got["species"]),
                     "fungus_genus": got["genus"][:1] == [genus], "fungus_family": got["family"][:1] == [family],
                     **{f"{lab} {what}": bool(v) for lab, s in said.items() for what, v in (
                         ("first", s["ids"][i, 0] == line[0]), ("five", line[0] in s["five"][i]),
                         ("genus", s["ids"][i, 1] == line[1]), ("family", s["ids"][i, 2] == line[2]))}})
    json.dump(rows, open(out / "rows.json", "w"))
    for g in ("lichens", "slime molds"):
        mine = [r for r in rows if r["group"] == g]
        sp = np.array([r["species"] for r in mine])
        print(f"\n{g}: {len(mine)} photos, {len(set(sp))} species; with a DNA record in the fungus "
              f"model: {len({r['species'] for r in mine if r['has_reference']})} species")
        for k in list(mine[0])[2:]:
            print(f"  {k:24s}", interval([r[k] for r in mine], np.ones(len(mine)), sp))


if __name__ == "__main__":
    main(*sys.argv[1:])
