"""POST /api/v1/identify/life: names for anything living, not only fungi (life.py, docs/life.md).

A separate route, which a caller chooses (Steve, 2026-12-16). The fungus route never runs it: a
photo that is no fungus costs that route a full not-a-fungus check, its answers are logged and
counted as fungus identifications, and naming other life would add a second pass to every one.
Where no photo of a find shows a fungus, its answer points here instead (`pointer`).

It takes the same tokens as the rest of API v1, the same photos-a-minute window and the same
monthly allowance: one identification a call. It ranks below everyone identifying a fungus, one
photo in the model queue at a time, beside treebarkid.com's visitors for the app and mycomap.org
and with the finds nobody is waiting on for a developer's token.

iNaturalist is asked too (Steve, 2026-12-16), as it is for fungi (inat_suggest.py): the photos
go to mycomap.org, which asks with the linked iNaturalist account of the member whose token it
is. A token that doesn't name its member gets none, nor does `second_opinion=false`. No place
goes with them, not the state either. The answer waits for it only a moment and never depends
on it.

Vision keeps nothing of a request but its count: not the photos, the state or the answer.
mycomap.org keeps iNaturalist's answer, as it does for fungi.

Off unless MV_LIFE_DIR names a folder `mv life build` made.
"""

from __future__ import annotations

import secrets
from concurrent.futures import Future, wait
from pathlib import Path
from typing import Callable

import numpy as np
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse

from . import apiv1, config, inat_suggest, life, workqueue
from .guards import MAX_FILE_BYTES, Gate
from .trees_api import NoTreeVector

PATH = "/api/v1/identify/life"
MAX_REQUEST_BYTES = life.MAX_PHOTOS * MAX_FILE_BYTES
MAX_WAITING = 4                   # requests held at once: each holds a worker thread
MAX_REF_LENGTH = 64
INAT_PHOTOS = 3                   # sent to iNaturalist at most: each is a call of a daily budget
INAT_WAIT = 4.0                   # seconds the finished answer waits for it
NAME = "General names of life"    # not MycoMap's DNA-trained model, and never called it


def folder() -> Path | None:
    given = (config.setting("MV_LIFE_DIR") or "").strip()
    return Path(given) if given else None


def pointer(gate: dict | None) -> dict | None:
    """What a fungus answer says when its photos show no fungus, or a slime mold."""
    gate = gate or {}
    if gate.get("verdict") != "not_fungus" and gate.get("looks_like") != "slime":
        return None
    return {"path": PATH.removeprefix("/api/v1"),
            "message": "These photos don't look like a fungus. Send them to this path for names "
                       "of other living things."}


def register(app: FastAPI, *, identifier: life.LifeIdentifier,
             model_queue: workqueue.ModelQueue, base_model: Callable[[], object],
             read_photos: Callable[[list, "apiv1.Timer"], list],
             take_photos: Callable[..., None], quotas,
             inat: inat_suggest.Suggestions | None = None,
             note: Callable[[str], None] = print) -> None:
    """Add the route. `base_model` (called with the model lock held) is a loaded model whose
    `encode_base` gives life.BASE vectors; it raises NoTreeVector when none is served.
    `read_photos` and `take_photos` are API v1's own (api.py). `inat`: None asks nobody."""
    waiting = Gate(MAX_WAITING)
    note(f"[life] {identifier.card.get('species', 0):,} species served")

    # A plain (not async) route: it runs in a worker thread, so the model never blocks the
    # event loop.
    @app.post(PATH)
    def identify_life(request: Request, photos: list[UploadFile] = File([]),
                      region: str = Form(""), client_ref: str | None = Form(None),
                      second_opinion: bool = Form(True), chances: bool = Form(False)):
        timer = apiv1.Timer()
        cred: apiv1.Credential = request.state.credential
        if not 1 <= len(photos) <= life.MAX_PHOTOS:
            raise apiv1.V1Error(400, "too_many_photos",
                                f"send 1 to {life.MAX_PHOTOS} photos of one thing")
        if sum(f.size or 0 for f in photos) > MAX_REQUEST_BYTES:
            raise apiv1.V1Error(413, "too_large", "the photos are over "
                                f"{MAX_REQUEST_BYTES // 2**20} MB together")
        where = region.strip().upper() or None
        if where is not None and where not in identifier.regions:
            raise apiv1.V1Error(400, "bad_request", "region is the two-letter code of a US state "
                                "or Canadian province, such as IN or ON")
        if client_ref is not None and not 1 <= len(client_ref) <= MAX_REF_LENGTH:
            raise apiv1.V1Error(400, "bad_request",
                                f"client_ref is 1 to {MAX_REF_LENGTH} characters")
        # The same find, already counted on the fungus route within a day, is free here.
        same_find = quotas.counted_before(cred, client_ref)
        if not same_find:
            quotas.check(cred)
        rank = workqueue.TREE if cred.interactive else workqueue.AUTOMATIC
        take_photos(cred, len(photos), interactive=False, rank=rank)
        if not waiting.enter():
            raise apiv1.V1Error(503, "busy", "busy identifying other photos",
                                retry_after=10, estimated_wait_seconds=10)
        try:
            images = [image for image, _ in read_photos(photos, timer)]
            request_id = "r_" + secrets.token_urlsafe(12)
            asked = ask_inat(cred, images, request_id) if second_opinion else None
            out = identifier.identify(vectors(images, rank, timer), where, with_chances=chances)
        except NoTreeVector as e:
            note(f"[life] not served: {e}")
            raise apiv1.V1Error(503, "not_served", "other living things can't be named here "
                                "now") from e
        finally:
            waiting.leave()
        quotas.count(cred, 0 if same_find else 1, len(photos))
        if not same_find:
            quotas.remember_counted(cred, client_ref)
        names, given = out.pop("names_compared"), out.pop("given")
        out["second_opinion"] = heard(asked, given, out)
        timing = timer.block()
        body = {"request_id": request_id, "photos": len(photos), **out,
                "model": {"name": NAME, "species": names,
                          "covers": identifier.card.get("covers")},
                "usage": quotas.usage(cred), "timing": timing}
        return JSONResponse(body, headers={"Cache-Control": "no-store",
                                           "Server-Timing": apiv1.Timer.header(timing)})

    def ask_inat(cred: "apiv1.Credential", images: list, request_id: str) -> list[Future] | None:
        """Sends the photos on while the model reads them. None: nobody to ask as."""
        key_id = cred.key_id if cred.kind == "key" else None
        if inat is None or not (cred.uid or key_id):
            return None
        sent = [inat.forward(cred.uid, image, key_id=key_id, client_ref="life-" + request_id,
                             photo_ref=str(i + 1), full=True)
                for i, image in enumerate(images[:INAT_PHOTOS])]
        return [f for f in sent if f is not None]

    def heard(asked: list[Future] | None, given: list[str], out: dict) -> dict | None:
        if asked is None:
            return None
        wait(asked, timeout=INAT_WAIT)
        # `_send` answers None for a failure, so a result never raises.
        return life.second_opinion([f.result() for f in asked if f.done()], given,
                                   out["answer"], out["likely_genus"])

    def vectors(images: list, rank: int, timer: "apiv1.Timer") -> np.ndarray:
        """Each photo's frozen vector, a photo at a time in the model queue."""
        got: list[np.ndarray] = []

        def read(image):
            def step():                              # the queue's worker holds the model lock
                model = base_model()
                prepare = getattr(model, "prepare", None) or (lambda im: im)
                v = model.encode_base([prepare(image)])
                if v is None:
                    raise NoTreeVector("the loaded model can't give its base vectors")
                got.append(np.asarray(v, dtype=np.float32)[0])
            return step
        return model_queue.run(workqueue.Job(
            key=object(), photos=len(images), steps=[read(im) for im in images],
            embed=lambda: np.stack(got), search=None, finish=lambda v, _: v,
            interactive=False, rank=rank, measured=False, timer=timer))
