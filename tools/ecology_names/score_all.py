"""Score the reported photos once with every choice tune.py made, and, for comparison only, with
the published list as it comes (none of our added names) and with a state's species alone."""
import json
import numpy as np, torch
import gpu_gate
from common import WORK
from score import Scorer, load_photos

choices = json.loads((WORK / "choices.json").read_text())
gpu_gate.wait()
photos, v = load_photos("reported", "bioclip-2.5-336")
none = (None, 0.0, 0.0)
for which, labels in (("full", ("full", "full+place")), ("here", ("here", "here+place")),
                      ("published", ("published",))):
    s = Scorer(which, "cuda")
    for label in labels:
        c = choices.get(label, choices["full"])
        np.savez(WORK / f"reported-{label}.npz", photo=[p["photo"] for p in photos],
                 **s.run(v, photos, c["temp"], *(c["place"] or none)))
        print(label, len(photos), flush=True)
    if which == "full":
        np.savez(WORK / "reported-state-only.npz", photo=[p["photo"] for p in photos],
                 **s.run(v, photos, choices["full"]["temp"], *none, hard=True))
    del s; torch.cuda.empty_cache()
