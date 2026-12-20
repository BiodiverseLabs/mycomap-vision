"""SAM for Color the parts (docs/color-the-parts.md, "Where SAM runs"): facebook/sam-vit-base
through transformers, in the API process, on CPU only.

- Loaded on the first request that needs it, never at startup, and never moved to a GPU
  (DEVICE is fixed; the GPU belongs to identification and the nightly work).
- A photo's image embedding (the slow part: a few seconds on CPU) is computed once and kept
  for the last CACHE photos, so every later click on it takes a fraction of a second. The page
  asks for it (warm) as soon as a photo loads.
- One SAM job at a time (a lock).
- Unloaded, embeddings and all, after IDLE_SECONDS without a request.

The click-to-mask calls are mark_parts.py's (research repo): the processor scales the points,
SAM's mask decoder runs on the cached embedding, and post_process_masks returns masks at the
photo's own size.
"""

from __future__ import annotations

import gc
import importlib.util
import threading
import time
from collections import OrderedDict
from typing import Callable

import numpy as np

SAM_MODEL = "facebook/sam-vit-base"
DEVICE = "cpu"
CACHE = 8
IDLE_SECONDS = 600.0


class SamUnavailable(RuntimeError):
    """transformers (the `parts` extra) is not installed here."""


def installed() -> bool:
    return importlib.util.find_spec("transformers") is not None


def load_sam() -> tuple[object, object]:
    """(processor, model) on CPU."""
    if not installed():
        raise SamUnavailable("SAM is not installed on this server (pip install '.[parts]')")
    from transformers import SamModel, SamProcessor
    proc = SamProcessor.from_pretrained(SAM_MODEL)
    model = SamModel.from_pretrained(SAM_MODEL).to(DEVICE).eval()
    return proc, model


class SamMasker:
    """`masks(key, image, points, labels, multimask)`: SAM's masks for one prompt on the photo
    `image()` (a PIL image, called only when `key`'s embedding is not cached)."""

    def __init__(self, loader: Callable[[], tuple[object, object]] = load_sam,
                 idle_seconds: float = IDLE_SECONDS, cache: int = CACHE,
                 clock: Callable[[], float] = time.monotonic, watch: bool = True):
        self.loader = loader
        self.idle_seconds = idle_seconds
        self.cache_size = cache
        self.clock = clock
        self.watch = watch
        self.lock = threading.Lock()
        self.proc = self.model = None
        self.cache: "OrderedDict[str, tuple[object, object, object]]" = OrderedDict()
        self.last_used = clock()
        self.loads = 0
        self._watcher: threading.Thread | None = None

    # --- state ---
    @property
    def loaded(self) -> bool:
        return self.model is not None

    def state(self) -> dict:
        return {"installed": self.loader is not load_sam or installed(), "loaded": self.loaded,
                "device": DEVICE, "photos_cached": len(self.cache)}

    def _ensure(self) -> None:
        if self.model is None:
            self.proc, self.model = self.loader()
            self.loads += 1
            self._start_watch()

    def unload_if_idle(self) -> bool:
        """Drop the model and every embedding once idle_seconds have passed since the last use."""
        with self.lock:
            if self.model is None or self.clock() - self.last_used < self.idle_seconds:
                return False
            self.proc = self.model = None
            self.cache.clear()
        gc.collect()
        return True

    def _start_watch(self) -> None:
        if not self.watch or (self._watcher and self._watcher.is_alive()):
            return

        def run():
            while self.model is not None:
                time.sleep(min(60.0, self.idle_seconds / 4 or 1.0))
                if self.unload_if_idle():
                    return
        self._watcher = threading.Thread(target=run, name="color-parts-sam-idle", daemon=True)
        self._watcher.start()

    # --- SAM ---
    def _embedding(self, key: str, image: Callable[[], object]):
        hit = self.cache.get(key)
        if hit is not None:
            self.cache.move_to_end(key)
            return hit
        import torch
        im = image()
        inp = self.proc(im, return_tensors="pt").to(DEVICE)
        with torch.inference_mode():
            emb = self.model.get_image_embeddings(inp["pixel_values"])
        self.cache[key] = (im, inp, emb)
        while len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return self.cache[key]

    def warm(self, key: str, image: Callable[[], object]) -> float:
        """Compute (or find) the photo's embedding; seconds it took."""
        t = time.perf_counter()
        with self.lock:
            self._ensure()
            self.last_used = self.clock()
            self._embedding(key, image)
            self.last_used = self.clock()
        return time.perf_counter() - t

    def masks(self, key: str, image: Callable[[], object], points: list, labels: list,
              multimask: bool) -> tuple[list[np.ndarray], list[float]]:
        import torch
        with self.lock:
            self._ensure()
            self.last_used = self.clock()
            im, inp, emb = self._embedding(key, image)
            p = self.proc(im, input_points=[[points]], input_labels=[[labels]],
                          return_tensors="pt").to(DEVICE)
            with torch.inference_mode():
                o = self.model(image_embeddings=emb, input_points=p["input_points"],
                               input_labels=p["input_labels"], multimask_output=multimask)
            ms = self.proc.image_processor.post_process_masks(
                o.pred_masks.cpu(), inp["original_sizes"].cpu(),
                inp["reshaped_input_sizes"].cpu())[0]
            out = [ms[0, k].numpy().astype(bool) for k in range(ms.shape[1])]
            scores = o.iou_scores[0, 0].float().cpu().numpy().tolist()
            self.last_used = self.clock()
        return out, scores[:len(out)]
