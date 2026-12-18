"""Vectors for the US and Canadian species the published list lacks, made as the publishers
made theirs ("an image of <seven ranks> with common name <name>."), and one float16 file of
the whole list, (names, 1024), in the order of list.npz."""
import csv, io, zipfile
import numpy as np, torch, open_clip
import gpu_gate
from common import ROOT, WORK
from map_names import lineage, load_taxa

SPEC = "hf-hub:imageomics/bioclip-2.5-vith14"


def main():
    missing = np.load(WORK / "list.npz")["missing"].tolist()
    taxa = load_taxa(ROOT / "inat-taxonomy/taxa-2026-11-27.csv.gz")
    want, common = set(missing), {}
    with zipfile.ZipFile(ROOT / "inat-taxonomy/inaturalist-taxonomy.dwca.zip") as z:
        for r in csv.DictReader(io.TextIOWrapper(z.open("VernacularNames-english.csv"), "utf-8")):
            t = int(r["id"])
            if t in want:
                common.setdefault(t, r["vernacularName"])
    texts = []
    for t in missing:
        species, *above = lineage(taxa, t)
        ranks = [taxa[a][0] for a in reversed(above) if a] + [taxa[t][0].split(" ", 1)[-1]]
        texts.append("an image of " + " ".join(ranks)
                     + (f" with common name {common[t]}" if t in common else "") + ".")
    print(len(texts), "to make,", len(common), "with a common name;", texts[0], texts[-1], flush=True)
    gpu_gate.wait()
    model, _, _ = open_clip.create_model_and_transforms(SPEC)
    model.visual = None
    model.eval().cuda()
    tok, out = open_clip.get_tokenizer(SPEC), []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(texts), 256):
            f = model.encode_text(tok(texts[i:i + 256]).cuda()).float()
            out.append(torch.nn.functional.normalize(f, dim=1).cpu().numpy())
    own = np.concatenate(out)
    pub = np.load(ROOT / "tol200m/txt_emb_bioclip-2.5-vith14.npy", mmap_mode="r", allow_pickle=False)
    n = pub.shape[1]
    full = np.lib.format.open_memmap(WORK / "vectors.f16.npy", mode="w+", dtype=np.float16,
                                     shape=(n + len(own), pub.shape[0]))
    for a in range(0, pub.shape[0], 128):          # the file is (1024, names): turned in strips
        full[:n, a:a + 128] = np.array(pub[a:a + 128]).T
    full[n:] = own
    full.flush()
    print("written", full.shape)


if __name__ == "__main__":
    main()
