"""The stock model's vector of every test photo, at 336 px (as the fungus model runs) and 224.
Run with the repo's src on PYTHONPATH. Usage: embed_photos.py bioclip-2.5-336 [limit]"""
import json, sys, time
import numpy as np
from PIL import Image
import gpu_gate
from common import ROOT, WORK
from mycomap_vision.models import ALIASES, Alias, load_backbone

NATIVE = "bioclip-2.5-224"
ALIASES.setdefault(NATIVE, Alias("open_clip:hf-hub:imageomics/bioclip-2.5-vith14", "224 px"))


def main(name, limit=None):
    photos = [p for p in json.loads((WORK / "photos.json").read_text())
              if (ROOT / "photos" / f"{p['photo']}.jpg").exists()]
    if limit:                       # a first look: settings photos of common species, every group
        known = [p for p in photos if p["part"] == "settings" and p["stratum"] == "common"]
        groups = sorted({p["group"] for p in known})
        photos = [p for g in groups for p in [q for q in known if q["group"] == g][:limit]]
    tag = "-first" if limit else ""
    file, had = WORK / f"photos-{name}{tag}.npz", None
    if file.exists() and not limit:                   # only the photos added since
        had = dict(np.load(file))
        done = set(had["photo"].tolist())
        photos = [p for p in photos if p["photo"] not in done]
    if not photos:
        return print(name, "nothing new")
    gpu_gate.wait()
    import torch
    net = load_backbone(name)
    out, ids, t0 = [], [], time.time()
    for i in range(0, len(photos), 16):
        batch = photos[i:i + 16]
        out.append(net.encode([Image.open(ROOT / "photos" / f"{p['photo']}.jpg").convert("RGB")
                               for p in batch]))
        ids += [p["photo"] for p in batch]
        if i % 1600 == 0:
            print(i, f"{time.time() - t0:.0f}s", flush=True)
    v = np.concatenate(out).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    n, ids = len(ids), np.array(ids)
    if had:
        ids, v = np.concatenate([had["photo"], ids]), np.concatenate([had["v"], v])
    np.savez(file, photo=ids, v=v)
    print(name, v.shape, f"{(time.time() - t0) / n:.3f} s/photo,",
          f"GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB (this PC)")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
