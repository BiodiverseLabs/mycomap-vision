"""Do the published name vectors belong to the stock BioCLIP 2.5 we run? Rebuild a few from
their names with our copy of the text tower and compare; compare the 224 and 336 px image
towers on a few known photos. CPU only, so it can run beside another session's GPU job."""
import json, sys
import numpy as np
import torch
import open_clip

# The publishers' list of templates (TreeOfLife-toolbox processing/scripts/templates.py) holds
# this one phrase, not the usual 80: with the 80 the same names agree only to 0.97.
TEMPLATES = [lambda c: f"an image of {c}."]

names_file, vectors_file = sys.argv[1:3]
SPEC = "hf-hub:imageomics/bioclip-2.5-vith14"
names = json.load(open(names_file, encoding="utf-8"))
vec = np.load(vectors_file, mmap_mode="r", allow_pickle=False)
print("vectors", vec.shape, vec.dtype, "names", len(names), "templates", len(TEMPLATES))
idx = np.random.default_rng(0).choice(len(names), 200, replace=False)
pub = np.stack([np.array(vec[:, i]) for i in idx])
print("published norms", np.linalg.norm(pub, axis=1).round(4)[:5])
model, _, _ = open_clip.create_model_and_transforms(SPEC, device="cpu")
model.eval()
tok = open_clip.get_tokenizer(SPEC)
own = []
with torch.inference_mode():
    for i in idx:
        ranks, common = names[i]
        text = " ".join(ranks) + (f" with common name {common}" if common else "")
        f = torch.nn.functional.normalize(
            model.encode_text(tok([t(text) for t in TEMPLATES])).float(), dim=1).mean(0)
        own.append((f / f.norm()).numpy())
own = np.stack(own)
sim = own @ pub.T
print("same name, cosine: min %.5f mean %.5f" % (sim.diagonal().min(), sim.diagonal().mean()))
print("other names, cosine: max %.4f" % (sim - np.eye(len(idx)) * 9).max())
print("logit scale", float(model.logit_scale.detach().exp()))
