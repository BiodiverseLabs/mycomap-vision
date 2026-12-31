"""The GPU worker: turns Vision's photos into vectors on this computer (homegpu.py explains the
box's side and what is sent).

    python -m mycomap_vision.homeworker --url https://vision.mycomap.org --key-file KEY \\
        --models bioclip-2.5-336-ft-20261122-171257,bioclip-2-336-ft-20261018-171420

It needs the fine-tuned models' files in data/models/ and their public base models. It makes only
outgoing HTTPS calls, keeps the models loaded, writes no photo anywhere, and can be stopped at any
time: the box then does the work itself.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from . import config, homegpu

POLLS = 2                  # one waits while the other works, so the box never finds nobody
FIRST_RETRY, LAST_RETRY = 1.0, 60.0


class Engine:
    """The loaded models. One pass at a time."""

    def __init__(self, names: list[str], loader=None, log=print):
        from .models import load_backbone
        self.models, self.weights, self._norm = {}, {}, {}
        self._lock = threading.Lock()
        for name in names:
            t = time.monotonic()
            model = (loader or load_backbone)(name)
            path, norm = homegpu.weights_file(model), homegpu.normalisation(model.transform)
            if path is None or norm is None:
                raise ValueError(f"{name} is not a fine-tuned model this worker can run")
            self.models[model.name], self._norm[model.name] = model, norm
            self.weights[model.name] = homegpu.file_sha256(path)
            log(f"{model.name}: loaded on {model.device} in {time.monotonic() - t:.1f} s")

    def run(self, backbone: str, kind: str, pixels: np.ndarray) -> dict[str, np.ndarray]:
        import torch
        if kind not in homegpu.KINDS:
            raise ValueError(f"unknown pass {kind!r}")
        if pixels.dtype != np.uint8 or pixels.ndim != 4 or pixels.shape[1] != 3:
            raise ValueError(f"not photos: {pixels.dtype} {pixels.shape}")
        model = self.models[backbone]
        items = list(torch.from_numpy(homegpu.to_input(pixels, *self._norm[backbone])))
        with self._lock:
            out = getattr(model, kind)(items)
        if out is None:
            raise ValueError(f"{backbone} has no {kind}")
        names = homegpu.KINDS[kind]
        return {n: np.asarray(a, np.float32) for n, a in zip(names, out if len(names) > 1 else (out,))}


class Refused(RuntimeError):
    """The box does not accept this worker: asking again would not help."""


class Worker:
    def __init__(self, url: str, key: str, engine, post=None, log=print):
        parts = urlsplit(url)
        if parts.scheme != "https" and parts.hostname not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("the address must be https: the key and people's photos travel over it")
        self.url, self.engine, self.log = url.rstrip("/"), engine, log
        self.session = uuid.uuid4().hex
        self.stop = threading.Event()
        self.done = 0
        self.can = [homegpu.FIND, *([homegpu.WEBP] if homegpu.can_webp() else [])]
        self._headers = {"Authorization": f"Bearer {key}", "User-Agent": config.USER_AGENT}
        self._post = post or self._requests_post
        self._local = threading.local()

    def _requests_post(self, path: str, body: bytes, timeout: float):
        import requests
        s = getattr(self._local, "session", None)
        if s is None:
            s = self._local.session = requests.Session()
        # Never follow a redirect: it could carry the key, or a photo's vector, elsewhere.
        r = s.post(self.url + path, data=body, headers=self._headers, timeout=(10, timeout),
                   allow_redirects=False)
        return r.status_code, r.content

    def once(self) -> bool:
        """One poll, and its job when there was one. True: a job was done."""
        ask = json.dumps({"session": self.session, "models": self.engine.weights,
                          "can": self.can}).encode()
        status, body = self._post("/api/gpu-worker/next", ask, homegpu.POLL_SECONDS + 20)
        if status == 204:
            return False
        if status in (401, 403, 404):
            raise Refused({404: "the site has no GPU worker turned on"}.get(
                status, "the site refused this key, or locked it out after a wrong answer"))
        if status != 200:
            raise ConnectionError(f"HTTP {status}")
        t = time.monotonic()
        job, arrays = homegpu.unpack(body)
        try:
            if "passes" in job:
                about, out = self._find(job, arrays)
            else:
                about = f"{len(arrays['pixels'])} photo(s), {job['backbone']}, {job['kind']}"
                out = self.engine.run(job["backbone"], job["kind"], arrays["pixels"])
            answer = homegpu.pack({"session": self.session,
                                   "ms": round(1000 * (time.monotonic() - t), 1)}, out)
        except Exception as e:  # noqa: BLE001 - the box is told, and does it itself
            self.log(f"job failed: {type(e).__name__}: {e}")
            about = "failed"
            answer = homegpu.pack({"session": self.session, "error": type(e).__name__})
        ms = 1000 * (time.monotonic() - t)
        status, _ = self._post(f"/api/gpu-worker/result/{int(job['id'])}", answer, 20)
        if status != 200:
            raise ConnectionError(f"HTTP {status} for a result")
        self.done += 1
        self.log(f"{about}: {ms:.0f} ms")
        return True

    def _find(self, job: dict, arrays: dict) -> tuple[str, dict[str, np.ndarray]]:
        """A whole find: every pass over its squares, one photo at a time, so that a photo's
        vector is the same whatever it came with."""
        squares = [homegpu.unsqueeze(arrays[f"s{i}"], want) for i, want in enumerate(job["squares"])]
        out = {}
        for i, (backbone, kind, which) in enumerate(job["passes"]):
            rows = [self.engine.run(backbone, kind, squares[s][None]) for s in which]
            for name in homegpu.KINDS[kind]:
                out[f"{i}.{name}"] = np.concatenate([r[name] for r in rows])
        return f"{len(squares)} photo(s), {len(job['passes'])} pass(es) each", out

    def _loop(self) -> None:
        wait = FIRST_RETRY
        while not self.stop.is_set():
            try:
                self.once()
                wait = FIRST_RETRY
            except Refused as e:
                self.log(f"stopping: {e}")
                self.refused = True
                self.stop.set()
            except Exception as e:  # noqa: BLE001 - a lost connection comes back
                self.log(f"{type(e).__name__}: {str(e)[:150]}; again in {wait:.0f} s")
                self.stop.wait(wait)
                wait = min(wait * 2, LAST_RETRY)

    refused = False

    def run(self) -> int:
        threads = [threading.Thread(target=self._loop, daemon=True) for _ in range(POLLS)]
        for t in threads:
            t.start()
        while not self.stop.wait(0.5):
            pass
        return 1 if self.refused else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mycomap_vision.homeworker", description=__doc__.split("\n\n")[0])
    p.add_argument("--url", required=True, help="the Vision site, e.g. https://vision.mycomap.org")
    p.add_argument("--key-file", required=True, type=Path, help="file holding the worker's key")
    p.add_argument("--models", required=True, help="comma-separated fine-tuned model names")
    args = p.parse_args(argv)

    def log(text: str) -> None:
        print(f"{time.strftime('%H:%M:%S')} {text}", flush=True)
    key = args.key_file.read_text(encoding="utf-8").strip()
    engine = Engine([m.strip() for m in args.models.split(",") if m.strip()], log=log)
    for name, model in engine.models.items():            # the first pass on a GPU is slow
        size = model.transform.transforms
        side = next((s.size for s in size if type(s).__name__ == "CenterCrop"), (224, 224))
        side = side if isinstance(side, (tuple, list)) else (side, side)
        for kind in homegpu.KINDS:
            engine.run(name, kind, np.zeros((1, 3, *side), np.uint8))
    worker = Worker(args.url, key, engine, log=log)
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: worker.stop.set())
    log(f"ready; session {homegpu.short(worker.session)}; asking {worker.url} for work")
    return worker.run()


if __name__ == "__main__":
    sys.exit(main())
