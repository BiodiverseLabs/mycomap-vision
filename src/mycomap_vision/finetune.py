"""Fine-tune a backbone on DNA-verified labels, so its sense of "looks alike" follows DNA.

Only the last few transformer blocks (and what comes after them) are trained; the
rest stays frozen, so the model shifts towards our labels without forgetting the
fungi it knows and we don't. Training uses the reference records of the
comparison it will be judged in, never the test weeks: the date it was trained
through is saved, and evaluate.compare refuses to score it on records up to that
date.

The loss is a cosine classifier at species, genus and family, each initialised
from the frozen model's class averages (so training starts where the species-mean
method already is). The output vector stays the model's embedding, so the
fine-tuned model is used like any other backbone: embed, then nearest specimen,
species average or a trained head on top. Photos are drawn with probability
1 / (species photos) ** sampling_power: 0 is the natural mix, 1 fully balanced;
the default 0.5 keeps common species from drowning rare ones without pretending
they're rare (balanced training lost badly on the sample, see methods.LinearHead).

A fine-tuned model is registered as `<base>-ft-<tag>`: data/models/<name>.json
(what it was trained on) and <name>.pt (only the trained weights; the rest are
the base model's). models.load_backbone finds it by that name. Since 2026-10-11
the trained classifier itself is kept too, in <name>.heads.npz (read_heads), so the
fine-tune's own classifier can be scored as a method (methods.FinetuneHead); models
trained before then have no heads file and load as before.
"""

from __future__ import annotations

import io
import json
import re
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import config, evaluate

RANKS = ("species", "genus", "family")


@dataclass
class FinetuneConfig:
    epochs: float = 2.0
    blocks: int = 4                 # last transformer blocks trained; earlier ones frozen
    batch_size: int = 64
    lr_backbone: float = 1e-5
    lr_heads: float = 1e-3
    weight_decay: float = 1e-4
    scale: float = 20.0             # cosine-classifier sharpness
    sampling_power: float = 0.5     # 0 natural mix, 1 balanced
    rank_weights: tuple = (1.0, 0.5, 0.25)   # species, genus, family
    warmup: float = 0.05            # share of steps with a rising learning rate
    workers: int = 6
    seed: int = 0
    max_steps: int | None = None    # cap, for smoke tests
    # Photos per forward pass; None = the whole batch. A batch the GPU can't hold (a larger
    # input size) is split, halving on an out-of-memory error; the loss is the same sum
    # over the batch either way, so the recipe doesn't change (`micro_batch` in the meta).
    micro_batch: int | None = None


@dataclass
class TrainSet:
    # (photo_id, path in the store), or (crop vector id, its photo's path, box) for a specimen
    # crop (Release.use_photo_crops): the box is cut from the decoded photo in memory.
    items: list[tuple]
    labels: np.ndarray                      # (n, 3): species, genus, family index; -1 unknown
    names: dict[str, list[str]]
    base_rows: np.ndarray                   # row of each item in the base embeddings
    trained_through: str                    # the comparison cutoff: newest date trained on
    records: int
    vectors: np.ndarray = field(repr=False, default=None)   # the base model's embeddings
    # Per item: its record's group (a species, or a one-word name, which has no species
    # label but still trains at genus and family). Photos are drawn by group.
    units: np.ndarray = field(repr=False, default=None)
    # Which photos the model may learn from, and how many of each licence class it got
    # (train_photo_policy); None without a release.
    photo_policy: dict | None = None


PHOTO_POLICIES = ("all", "public_trainable")


def train_photo_policy(release, photo_ids, public_trainable_only: bool, left_out: int) -> dict:
    """What a model trained on `release` learnt from: the policy ('all' included photos, or
    'public_trainable': CC including NC, plus all-rights-reserved photos whose owner granted
    permission), the photos and their licence classes, and the photos the policy left out."""
    from .dataset_release import CC_CLASSES
    ids = [int(p) for p in photo_ids]
    want = {p for p in ids if p >= 0}
    crops = [p for p in ids if p < 0]           # crop vectors (use_photo_crops), not photos
    by: dict[str, int] = {}
    for pid, lclass, pt in release.db.execute(
            "select manifest_photo_id, license_class, public_trainable from photos "
            "where included = 1"):
        if pid in want:
            key = lclass if lclass in CC_CLASSES else (
                f"{lclass}_permission_granted" if pt else lclass)
            by[key] = by.get(key, 0) + 1
    out = {"policy": PHOTO_POLICIES[int(public_trainable_only)], "photos": len(want),
           "photos_by_licence_class": dict(sorted(by.items())),
           "photos_left_out_by_policy": left_out}
    if getattr(release, "photo_exclusions", None) is not None:
        out["photo_exclusions"] = dict(release.photo_exclusions)    # use_photo_exclusions
    if getattr(release, "photo_crops", None) is not None:
        out["photo_crops"] = {**release.photo_crops, "crops_trained_on": len(crops)}
    return out


def build_trainset(conn: sqlite3.Connection, base: str, store_location: str, size: str,
                   test_days: int = 28, embeddings_root=None, release=None,
                   public_trainable_only: bool = False) -> TrainSet:
    """Every photo of the reference records a comparison of `base` would use, with its
    labels. The base must be embedded: its vectors seed the classifier.

    With a dataset `release` (dataset_release.load_release) those are the release's
    `train` records only: never `val` (what the model is judged on), never a test
    release, never an excluded record; trained_through is the release's val cutoff.
    `public_trainable_only` (a release only; the public model, paper E23): only the
    photos the released weights may learn from (photos.public_trainable: CC including
    NC, or permission granted); a record left with none is left out, and so is a class
    no photo is left for. The policy and the licence classes go into photo_policy."""
    if public_trainable_only and release is None:
        raise ValueError("public-trainable-only training reads each photo's licence from a "
                         "dataset release: give --release")
    if release is not None:
        release.training_records()      # raises SealedLeak for a test release
        if not release.val_cutoff:
            raise ValueError(f"release {release.id} records no val cutoff: nothing says "
                             "which records the model may not see")
    shared = evaluate.shared_records(conn, [base], test_days, embeddings_root=embeddings_root,
                                     release=release)
    from . import cutoff
    if late := cutoff.not_before(conn, {r.observation_id for r in shared.ref}):
        raise ValueError(f"{late:,} training records were not first validated before "
                         f"{cutoff.S2}, the v2 test's cut-off: never trained on")
    left_out = 0
    if public_trainable_only:
        allowed = set(release.photo_ids(("train",), public_trainable_only=True))
        allowed |= {vid for vid, pid, _ in release.crop_rows() if pid in allowed}
        kept_ref = []
        for rec in shared.ref:
            before = len(rec.photo_rows)
            rec.photo_rows = [p for p in rec.photo_rows if p in allowed]
            left_out += before - len(rec.photo_rows)
            if rec.photo_rows:
                kept_ref.append(rec)
        shared.ref = kept_ref
    ids, vecs = shared.loaded[base]
    row_of = {int(p): i for i, p in enumerate(ids.tolist())}
    paths = dict(conn.execute("select photo_id, path from photo_copies where store = ? and "
                              "size = ?", (store_location, size)).fetchall())
    # A one-word name ("Russula") has no species label: -1 there, trained at genus and
    # family only, and it adds no species class.
    names = {rank: sorted({evaluate.truth(r, rank) for r in shared.ref} - {""}) for rank in RANKS}
    pos = {rank: {n: i for i, n in enumerate(names[rank])} for rank in RANKS}
    unit_pos = {u: i for i, u in enumerate(sorted({r.unit for r in shared.ref}))}
    items, labels, rows, units = [], [], [], []
    for rec in shared.ref:
        lab = [pos[rank].get(evaluate.truth(rec, rank), -1) for rank in RANKS]
        for pid in rec.photo_rows:              # photo ids here (shared_records)
            crop = release.crop_photo(pid) if release is not None and pid < 0 else None
            if crop is not None and crop[0] in paths:      # a specimen crop: its photo, boxed
                items.append((pid, paths[crop[0]], crop[1]))
            elif pid in paths:
                items.append((pid, paths[pid]))
            else:
                continue
            labels.append(lab)
            rows.append(row_of[pid])
            units.append(unit_pos[rec.unit])
    if not items:
        raise ValueError(f"no {size} photos of reference records in {store_location}")
    policy = (train_photo_policy(release, [it[0] for it in items], public_trainable_only,
                                 left_out) if release is not None else None)
    return TrainSet(items, np.asarray(labels, dtype=np.int64).reshape(-1, 3), names,
                    np.asarray(rows, dtype=np.int64), shared.cutoff, len(shared.ref), vecs,
                    np.asarray(units, dtype=np.int64), policy)


def class_prototypes(vectors: np.ndarray, labels: np.ndarray, n_classes: int) -> np.ndarray:
    """Unit-length average vector per class (zeros for a class with no photos)."""
    v = vectors.astype(np.float32)
    keep = labels >= 0
    sums = np.zeros((n_classes, v.shape[1]), dtype=np.float32)
    np.add.at(sums, labels[keep], v[keep])
    norms = np.linalg.norm(sums, axis=1, keepdims=True)
    return np.where(norms > 0, sums / np.maximum(norms, 1e-12), 0).astype(np.float32)


def photos_per_second(seen: int, elapsed: float) -> float:
    """The progress line's rate. A tiny run can log before the clock moves (Windows'
    monotonic clock ticks every ~15 ms), so elapsed is floored above zero."""
    return seen / max(elapsed, 1e-9)


def sampling_weights(species: np.ndarray, power: float) -> np.ndarray:
    """Per photo: 1 / (photos of its species) ** power, summing to 1."""
    counts = np.bincount(species[species >= 0], minlength=max(int(species.max()) + 1, 1))
    w = np.where(species >= 0, 1.0 / np.maximum(counts[np.clip(species, 0, None)], 1) ** power,
                 0.0)
    return w / w.sum()


_BLOCK = re.compile(r"(?:^|\.)(?:resblocks|blocks)\.(\d+)\.")
# Parameters that come after the last block: final norms, projection, pooling, head.
_AFTER_BLOCKS = {"ln_post", "proj", "norm", "fc_norm", "head", "attn_pool"}


def block_count(names: list[str]) -> int:
    found = {int(m.group(1)) for n in names if (m := _BLOCK.search(n))}
    return max(found) + 1 if found else 0


def is_trainable(name: str, n_blocks: int, tail: int) -> bool:
    """True for the last `tail` blocks and everything after them; embeddings, the
    patch projection and earlier blocks stay frozen."""
    m = _BLOCK.search(name)
    if m:
        return int(m.group(1)) >= n_blocks - tail
    top = name.removeprefix("trunk.").split(".")[0]
    return top in _AFTER_BLOCKS


# --- the finetune registry (read by evaluate's leak guard) ----------------------

def register(conn: sqlite3.Connection, meta: dict) -> None:
    conn.executescript(evaluate.FINETUNE_SCHEMA)
    with conn:
        conn.execute("insert or replace into finetunes (name, base, trained_through, test_days, "
                     "meta_json, created_at) values (?, ?, ?, ?, ?, ?)",
                     (meta["name"], meta["base"], meta["trained_through"], meta["test_days"],
                      json.dumps(meta), meta["created_at"]))


def models_dir() -> Path:
    return config.DATA_DIR / "models"


def read_meta(name: str, root: Path | None = None) -> dict:
    path = (root or models_dir()) / f"{name}.json"
    if not path.is_file():
        raise FileNotFoundError(f"no fine-tuned model {name!r} in {path.parent}")
    return json.loads(path.read_text(encoding="utf-8"))


def release_fields(release) -> dict:
    """What a model trained on a dataset release records about it: the citation
    (id, release_hash, reference_hash, labels_hash, ...) and `version`, the training-data
    snapshot date the public name shows (Steve, 2026-10-11). Nothing without a release."""
    if release is None:
        return {}
    return {"dataset_release": release.cite(), "version": release.snapshot_date,
            "split_trained": "train", "val_cutoff": release.val_cutoff}


def model_version(meta: dict) -> str | None:
    """A model's version (its training-data snapshot date), or None for a model trained
    before releases (the API then falls back to its own label)."""
    return meta.get("version")


# --- the trained classifier heads ------------------------------------------------

HEADS_SUFFIX = ".heads.npz"
# Every file a fine-tune writes, in the order they are uploaded and pulled. The heads
# file is optional when reading: models trained before 2026-10-11 have none.
MODEL_SUFFIXES = (".pt", ".json", HEADS_SUFFIX)
REQUIRED_SUFFIXES = (".pt", ".json")


def save_heads(path: Path, heads: dict[str, np.ndarray], names: dict[str, list[str]],
               scale: float) -> Path:
    """The cosine classifier per rank: unit-length class vectors (float16) and their
    class names in the same order. Plain numpy (no pickle), readable without torch."""
    arrays = {"scale": np.asarray(scale, dtype=np.float32)}
    for rank in RANKS:
        h = np.asarray(heads[rank], dtype=np.float32)
        if len(h) != len(names[rank]):
            raise ValueError(f"{rank}: {len(h)} class vectors for {len(names[rank])} names")
        norms = np.linalg.norm(h, axis=1, keepdims=True)
        arrays[rank] = np.where(norms > 0, h / np.maximum(norms, 1e-12), 0).astype(np.float16)
        arrays[f"{rank}_names"] = np.asarray(names[rank], dtype=str)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    tmp.replace(path)
    return path


def read_heads(name: str, root: Path | None = None) -> dict:
    """{rank: (class vectors, names)} and "scale" for a fine-tuned model. A model trained
    before the heads were kept says so, rather than scoring with nothing."""
    root = root or models_dir()
    meta = read_meta(name, root)
    file = meta.get("heads")
    if not file or not (root / file).is_file():
        raise FileNotFoundError(
            f"{name!r} kept no classifier heads (trained before 2026-10-11, or its "
            f"{HEADS_SUFFIX} file is missing): only its embeddings can be scored")
    with np.load(root / file, allow_pickle=False) as z:
        out = {rank: (z[rank], [str(n) for n in z[f"{rank}_names"]]) for rank in RANKS}
        out["scale"] = float(z["scale"])
    return out


# --- training (needs torch) -----------------------------------------------------

class PhotoDataset:
    """(image tensor, labels) per training photo, read from a store by location, so it
    pickles into DataLoader workers (each opens its own S3 client)."""

    def __init__(self, location: str, items, labels, transform, draft: int | None = None):
        self.location, self.items, self.labels = location, items, labels
        self.transform, self.draft = transform, draft
        self._store = None

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i):
        from PIL import Image, ImageOps

        from . import guards
        from .storage import open_store
        if self._store is None:
            self._store = open_store(self.location, Path(self.location))
        item = self.items[i]
        try:
            img = Image.open(io.BytesIO(self._store.get(item[1])))
            # A specimen crop is decoded whole: a draft would shrink its box's pixels too.
            if self.draft and img.format == "JPEG" and len(item) < 3:
                guards.draft(img, "RGB", (self.draft, self.draft))     # decode big JPEGs smaller, fast
            img = ImageOps.exif_transpose(img).convert("RGB")
            if len(item) > 2:                    # (crop vector id, path, box): as embed.py does
                from .embed import apply_box
                img = apply_box(img, item[2])
            return self.transform(img), self.labels[i]
        except Exception:
            return None


def _collate(batch):
    import torch
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    return (torch.stack([b[0] for b in batch]),
            torch.as_tensor(np.stack([b[1] for b in batch])))


def train_transform(eval_transform):
    """Augmentation matching the model's own input size and normalisation. No hue or
    saturation changes: colour is how many fungi are told apart."""
    from torchvision import transforms as T
    size, normalize = 224, None
    for t in getattr(eval_transform, "transforms", []):
        if isinstance(t, T.CenterCrop):
            size = t.size[0] if isinstance(t.size, (tuple, list)) else t.size
        if isinstance(t, T.Normalize):
            normalize = t
    if normalize is None:
        raise ValueError("the model's transform has no Normalize step")
    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.4, 1.0), interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2),
        T.ToTensor(),
        T.Normalize(normalize.mean, normalize.std),
    ]), size


def is_worker_crash(error: BaseException) -> bool:
    """A DataLoader worker died or failed: "DataLoader worker (pid(s) ...) exited
    unexpectedly", or an error raised inside a worker process."""
    text = str(error)
    return isinstance(error, (RuntimeError, OSError)) and (
        "DataLoader worker" in text or "in DataLoader worker process" in text)


def batches_with_fallback(make_loader, workers: int, steps: int, seed: int, current_step,
                          on_fallback):
    """Batches from make_loader(workers, steps_left, seed). If the loader's worker
    processes crash (on Windows a semaphore can be refused; anywhere a worker can be
    killed), carry on from the same step with no workers, so training keeps its
    progress. A failure with no workers is a real error and is raised."""
    loader = iter(make_loader(workers, steps, seed))
    while True:
        try:
            batch = next(loader)
        except StopIteration:
            return
        except Exception as error:  # noqa: BLE001 - only worker crashes are absorbed
            if workers == 0 or not is_worker_crash(error):
                raise
            at = current_step()
            on_fallback(at, error)
            workers = 0
            if steps - at <= 0:
                return
            loader = iter(make_loader(0, steps - at, seed + at))
            continue
        yield batch


def finetune(conn: sqlite3.Connection, base: str, store, size: str, name: str,
             cfg: FinetuneConfig | None = None, test_days: int = 28, embeddings_root=None,
             out_dir: Path | None = None, loader=None, log=print, should_stop=None,
             release=None, public_trainable_only: bool = False) -> dict:
    """Train, save <name>.pt, <name>.heads.npz and <name>.json in out_dir, register;
    returns the metadata. `should_stop()` is asked before each step; when it says stop,
    screening.Stopped is raised and nothing is saved (a half-trained model is not the
    model asked for). `release`: train on a dataset release's train split (build_trainset);
    the model then carries the release's citation and its snapshot date as `version`, and
    `train_photos` (the photo policy and licence classes; `public_trainable_only` for the
    public model). The seed is cfg.seed, kept in `config` and as `seed`."""
    import torch
    import torch.nn.functional as F

    from . import models
    from .screening import Stopped
    cfg = cfg or FinetuneConfig()
    out_dir = out_dir or models_dir()
    started = time.monotonic()
    ts = build_trainset(conn, base, store.location, size, test_days, embeddings_root, release,
                        public_trainable_only)
    log(f"[{name}] {len(ts.items):,} photos of {ts.records:,} records, "
        f"{len(ts.names['species']):,} species, trained through {ts.trained_through}, "
        f"seed {cfg.seed}" + (f", photos: {ts.photo_policy['policy']}" if ts.photo_policy
                              else ""))
    backbone = (loader or models.load_backbone)(base)
    module = backbone.image_module()
    dev = backbone.device
    torch.manual_seed(cfg.seed)
    param_names = [n for n, _ in module.named_parameters()]
    n_blocks = block_count(param_names)
    if cfg.blocks > n_blocks:
        raise ValueError(f"{base} has {n_blocks} blocks; can't train the last {cfg.blocks}")
    tail = []
    for n, p in module.named_parameters():
        p.requires_grad = is_trainable(n, n_blocks, cfg.blocks)
        if p.requires_grad:
            tail.append((n, p))
    module.eval()          # ViTs have no batch norm; keep any dropout off
    base_vecs = ts.vectors[ts.base_rows]
    heads = torch.nn.ParameterList([
        torch.nn.Parameter(torch.from_numpy(class_prototypes(base_vecs, ts.labels[:, k],
                                                             len(ts.names[rank]))).to(dev))
        for k, rank in enumerate(RANKS)])
    opt = torch.optim.AdamW([{"params": [p for _, p in tail], "lr": cfg.lr_backbone},
                             {"params": list(heads), "lr": cfg.lr_heads}],
                            weight_decay=cfg.weight_decay)
    per_epoch = len(ts.items)
    steps = max(1, int(cfg.epochs * per_epoch) // cfg.batch_size)
    if cfg.max_steps:
        steps = min(steps, cfg.max_steps)
    warm = max(1, int(cfg.warmup * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(s / steps, 1))))
    transform, crop = train_transform(backbone.transform)
    # By group, not species label: a one-word record has none and would never be drawn.
    weights = sampling_weights(ts.units if ts.units is not None else ts.labels[:, 0],
                               cfg.sampling_power)
    dataset = PhotoDataset(store.location, ts.items, ts.labels, transform, draft=2 * crop)

    def make_loader(workers: int, steps_left: int, seed: int):
        sampler = torch.utils.data.WeightedRandomSampler(
            torch.from_numpy(weights), num_samples=steps_left * cfg.batch_size, replacement=True,
            generator=torch.Generator().manual_seed(seed))
        return torch.utils.data.DataLoader(
            dataset, batch_size=cfg.batch_size, sampler=sampler, num_workers=workers,
            collate_fn=_collate, drop_last=True, persistent_workers=workers > 0,
            pin_memory=dev == "cuda")

    use_bf16 = dev == "cuda" and torch.cuda.is_bf16_supported()
    micro = {"n": cfg.micro_batch or cfg.batch_size}

    def batch_loss(x, y, n: int) -> torch.Tensor:
        """Zero the gradients, then forward and backward the batch `n` photos at a time:
        each rank's loss is summed over the chunks and divided by the batch's labelled
        photos, so the gradient is the whole batch's mean, whatever `n` is. Returns the
        batch loss (detached)."""
        opt.zero_grad(set_to_none=True)
        labelled = [(y[:, k] >= 0).sum().clamp(min=1) for k in range(len(heads))]
        total = torch.zeros((), device=x.device)
        for s in range(0, len(x), n):
            xs, ys = x[s:s + n], y[s:s + n]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                f = backbone.forward_features(xs)
            f = F.normalize(f.float(), dim=1)
            part = sum(w * F.cross_entropy(cfg.scale * f @ F.normalize(h, dim=1).T,
                                           ys[:, k], ignore_index=-1, reduction="sum")
                       / labelled[k]
                       for k, (w, h) in enumerate(zip(cfg.rank_weights, heads)))
            part.backward()
            total += part.detach()
        return total

    step, seen, t0, losses = 0, 0, time.monotonic(), []
    fallback = {"at_step": None}

    def fell_back(at_step: int, error: Exception):
        fallback["at_step"] = at_step
        log(f"[{name}] loader workers crashed at step {at_step:,} ({error}); "
            f"carrying on without workers")

    for batch in batches_with_fallback(make_loader, cfg.workers, steps, cfg.seed,
                                       lambda: step, fell_back):
        if should_stop is not None and should_stop():
            raise Stopped(f"stopped at step {step:,} of {steps:,} (time limit); not saved")
        if batch is None:
            continue
        x, y = batch[0].to(dev, non_blocking=True), batch[1].to(dev)
        while True:
            try:
                loss = batch_loss(x, y, micro["n"])
                break
            except torch.cuda.OutOfMemoryError:
                if micro["n"] <= 1:
                    raise
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                micro["n"] = max(1, micro["n"] // 2)
                log(f"[{name}] out of GPU memory at step {step:,}: {micro['n']} photos per "
                    "pass from now on (same loss, same batch)")
        torch.nn.utils.clip_grad_norm_([p for _, p in tail] + list(heads), 1.0)
        opt.step()
        sched.step()
        step += 1
        seen += len(x)
        losses.append(float(loss.detach()))
        if step % 100 == 0 or step == steps:
            log(f"[{name}] step {step:,}/{steps:,}, loss {np.mean(losses[-100:]):.3f}, "
                f"{photos_per_second(seen, time.monotonic() - t0):.0f} photos/s")
        if step >= steps:
            break
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({n: p.detach().cpu() for n, p in tail}, out_dir / f"{name}.pt")
    heads_file = save_heads(out_dir / f"{name}{HEADS_SUFFIX}",
                            {rank: h.detach().float().cpu().numpy()
                             for rank, h in zip(RANKS, heads)}, ts.names, cfg.scale)
    meta = {"name": name, "base": base,
            "base_spec": getattr(backbone, "spec", None) or models.resolve_spec(base),
            "weights": f"{name}.pt", "heads": heads_file.name,
            "trained_through": ts.trained_through,
            "test_days": test_days, "records": ts.records, "photos": len(ts.items),
            "species": len(ts.names["species"]), "steps": step, "photos_seen": seen,
            "final_loss": round(float(np.mean(losses[-100:])), 4) if losses else None,
            "blocks_trained": cfg.blocks, "of_blocks": n_blocks, "size": size,
            "loader_fallback_at_step": fallback["at_step"], "micro_batch": micro["n"],
            "config": asdict(cfg), "seed": cfg.seed,
            "minutes": round((time.monotonic() - started) / 60, 1),
            **({"train_photos": ts.photo_policy} if ts.photo_policy else {}),
            "code_version": config.code_version(),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **release_fields(release)}
    (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    register(conn, meta)
    log(f"[{name}] saved to {out_dir}, {meta['minutes']} min")
    return meta
