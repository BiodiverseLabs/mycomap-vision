"""The GPU worker's two calls to the box (homegpu.py), apart from it so that the worker itself
needs no web server package."""

from __future__ import annotations

import json
import struct

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response

from .homegpu import FIND, MAX_BODY, WEBP, Hub, LockedOut, pack, unpack


def add_routes(app: FastAPI, hub: Hub) -> None:
    """The worker's two calls. They check the worker's key themselves (signin.GPU_WORKER_API)."""
    async def read(request: Request) -> bytes:
        if not hub.allowed(request.headers.get("authorization", "")):
            raise HTTPException(401, "the GPU worker's key")
        body = b""
        async for part in request.stream():
            body += part
            if len(body) > MAX_BODY:
                raise HTTPException(413, "too large")
        return body

    @app.post("/api/gpu-worker/next", include_in_schema=False)
    async def next_job(request: Request):
        try:
            asked = json.loads(await read(request))
            session, models = str(asked["session"])[:64], asked["models"]
            can = asked.get("can") or []                 # a worker from before `can`: one pass a job
            if not isinstance(can, list):
                raise ValueError("can is a list")
            can = frozenset(c for c in can if c in (FIND, WEBP))
            if not isinstance(models, dict) or len(models) > 20 or not all(
                    isinstance(v, str) for v in models.values()):
                raise ValueError("models is {name: sha256}")
        except (ValueError, KeyError, TypeError) as e:
            raise HTTPException(400, f"not understood: {e}") from None
        try:
            job = await run_in_threadpool(hub.next_job, session, models, can)
        except LockedOut as e:
            raise HTTPException(403, str(e)) from None
        except OverflowError as e:
            raise HTTPException(429, str(e), headers={"Retry-After": "30"}) from None
        if job is None:
            return Response(status_code=204)
        return Response(pack(*job.message()), media_type="application/octet-stream",
                        headers={"Cache-Control": "no-store"})

    @app.post("/api/gpu-worker/result/{job_id}", include_in_schema=False)
    async def result(job_id: str, request: Request):
        body = await read(request)
        try:
            header, arrays = unpack(body)
            session, error = str(header["session"]), header.get("error")
            ms = header.get("ms")
            ms = float(ms) if isinstance(ms, (int, float)) and 0 <= ms < 1e6 else None
        except (ValueError, KeyError, TypeError, struct.error) as e:
            raise HTTPException(400, f"not understood: {e}") from None
        return {"used": hub.finish(job_id, session, arrays, str(error)[:200] if error else None,
                                   ms)}
