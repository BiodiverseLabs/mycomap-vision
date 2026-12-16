"""POST /api/trees/identify: which tree is this? (trees.py), for treebarkid.com.

Open to anyone, without an account, so it has limits of its own. It runs behind everyone
identifying a fungus and ahead of the finds nobody is waiting on, developers' and
mycomap.org's by observation (Steve, 2026-12-16):

- at most MAX_PHOTOS photos a request, MV_TREES_RATE requests per address (default 20 in
  600 s) and MV_TREES_DAILY for everyone together in a day (default 2000);
- one photo in the model queue at a time, so a fungus identification that arrives waits for
  one tree photo at most, as a tree photo does for one of an automatic find's; refused
  (503) while people identifying fungi keep the model busy.

Nothing of a request is kept: not the photos, not where they were taken, not the answer.
A photo's own location (EXIF) is never read into the answer; the caller may name a state or
province.

Off unless MV_TREES=1. MV_TREES_ORIGINS is the sites whose pages may call it (comma list;
default https://treebarkid.com). Reads BioCLIP 2.5's frozen vector from the fine-tune
already loaded (encode_base); when no served model is on that base, the route answers 503
rather than loading a second model.
"""

from __future__ import annotations

import threading
from typing import Callable

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response

from . import config, trees, workqueue
from .guards import MAX_FILE_BYTES, Gate, RateLimiter, parse_rate
from .signin import TREES_API, origin_of

PATH = TREES_API + "identify"
REGIONS_PATH = TREES_API + "regions"
MAX_REQUEST_BYTES = trees.MAX_PHOTOS * MAX_FILE_BYTES
DAY = 86400.0
PREFLIGHT_SECONDS = 86400
# Requests held at once, the one being answered included: each holds one of the server's
# worker threads, which fungus identifications need too.
MAX_WAITING = 3


class NoTreeVector(RuntimeError):
    """No served model gives the frozen vector the tree list is matched with."""


def enabled() -> bool:
    return (config.setting("MV_TREES") or "0").strip().lower() in ("1", "true", "yes", "on")


def origins() -> frozenset[str]:
    """The sites whose pages may call this from a browser."""
    given = config.setting("MV_TREES_ORIGINS") or "https://treebarkid.com"
    return frozenset(o for o in (origin_of(x) for x in given.split(",")) if o)


def register(app: FastAPI, *, model_queue: "workqueue.ModelQueue",
             base_model: Callable[[], object], read_photo: Callable[[UploadFile], tuple],
             identifier: "trees.TreeIdentifier | None" = None,
             allowed: frozenset[str] | None = None,
             rate: RateLimiter | None = None, daily: RateLimiter | None = None,
             note: Callable[[str], None] = print) -> None:
    """Add the routes. `base_model` (called with the model lock held) is a loaded model
    whose `encode_base` gives trees.BASE vectors; it raises NoTreeVector when none is served.
    `read_photo` is api.read_photo: the same size, pixel and format limits as Identify."""
    identifier = identifier or trees.TreeIdentifier.load()
    allowed = origins() if allowed is None else allowed
    rate = rate or RateLimiter(*parse_rate(config.setting("MV_TREES_RATE"), (20, 600.0)))
    daily = daily or RateLimiter(int(config.setting("MV_TREES_DAILY") or 2000), DAY)
    one_at_a_time = threading.Lock()
    waiting = Gate(MAX_WAITING)
    note(f"[trees] {len(identifier.trees)} trees served to {', '.join(sorted(allowed))}")

    @app.middleware("http")
    async def cross_site(request: Request, call_next):
        """Lets a listed site's page read these answers, and no other site's."""
        if not request.url.path.startswith(TREES_API):
            return await call_next(request)
        origin = request.headers.get("origin")
        known = origin in allowed
        if request.method == "OPTIONS":
            response = Response(status_code=204 if known else 403)
            if known:
                response.headers["Access-Control-Allow-Methods"] = "GET, POST"
                response.headers["Access-Control-Max-Age"] = str(PREFLIGHT_SECONDS)
        elif request.method == "POST" and origin and not known:
            response = JSONResponse({"detail": "this site may not ask"}, status_code=403)
        else:
            length = request.headers.get("content-length") or ""
            if length.isdigit() and int(length) > MAX_REQUEST_BYTES:
                response = JSONResponse({"detail": "the photos are too large together"},
                                        status_code=413)
            else:
                response = await call_next(request)
        if known:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Access-Control-Expose-Headers"] = "Retry-After"
        response.headers["Vary"] = "Origin"
        return response

    def refuse(status: int, detail: str, after: float) -> HTTPException:
        return HTTPException(status, detail, headers={"Retry-After": str(int(after) + 1)})

    @app.get(REGIONS_PATH)
    def tree_regions():
        """The states and provinces `region` takes, and how many trees are compared."""
        return {"regions": identifier.regions, "trees": len(identifier.trees),
                "max_photos": trees.MAX_PHOTOS}

    # A plain (not async) route: it runs in a worker thread, so the model never blocks the
    # event loop.
    @app.post(PATH)
    def identify_tree(request: Request, photos: list[UploadFile] = File(...),
                      region: str = Form("")):
        region = region.strip().upper() or None
        if region is not None and region not in identifier.regions:
            raise HTTPException(400, "unknown state or province")
        if len(photos) > trees.MAX_PHOTOS:
            raise HTTPException(400, f"at most {trees.MAX_PHOTOS} photos of one tree")
        wait = rate.check(request.client.host if request.client else "unknown")
        if wait:
            raise refuse(429, "too many photos from this address; try again later", wait)
        if not waiting.enter():
            raise refuse(503, "busy with other trees; try again shortly", 10)
        try:
            return answer(photos, region)
        finally:
            waiting.leave()

    def answer(photos: list[UploadFile], region: str | None) -> dict:
        if not one_at_a_time.acquire(timeout=20.0):
            raise refuse(503, "busy with other trees; try again shortly", 10)
        try:
            try:
                model_queue.admit(interactive=False, rank=workqueue.TREE)
            except workqueue.Busy as e:
                raise refuse(503, "busy; try again shortly", e.wait_seconds) from e
            wait = daily.check("all")
            if wait:
                raise refuse(429, "tree identification is full for today", wait)
            images = [read_photo(f)[0] for f in photos]

            def vector(image) -> np.ndarray:
                def embed():                         # the queue's worker holds the model lock
                    model = base_model()
                    prepare = getattr(model, "prepare", None) or (lambda im: im)
                    v = model.encode_base([prepare(image)])
                    if v is None:
                        raise NoTreeVector("the loaded model can't give its base vectors")
                    return np.asarray(v, dtype=np.float32)

                return model_queue.run(workqueue.Job(
                    key=identifier, photos=1, embed=embed,
                    search=None, finish=lambda v, _: v, interactive=False,
                    rank=workqueue.TREE, measured=False))

            try:
                # A job a photo, the next one queued when the last is done: a fungus
                # identification that arrives in between goes first.
                return identifier.identify(np.concatenate([vector(im) for im in images]), region)
            except NoTreeVector as e:
                note(f"[trees] not served: {e}")
                raise HTTPException(503, "tree identification isn't available now") from e
        finally:
            one_at_a_time.release()
