"""Color the parts' routes, /api/color-parts/ (docs/color-the-parts.md).

(No `from __future__ import annotations` here: FastAPI reads the routes' `Request`
annotations as real objects.)

Staff only for now: mycomap.org Contributors, Lab Contributors, Project Leaders and admins, by
Human Feedback's own role rule (feedback_api's viewer: .org's staff or admin flag, or
MV_FEEDBACK_ADMINS). Signed out: 401; any other account: 403. Off (MV_COLOR_PARTS not 1, or no
pool built): every route answers 404 and /api/feedback/me says color_parts false.

Photos: only those in a pool (built from photos cleared for training, never v1 val or test;
color_parts.cleared), and each time one is served its owner must not have declined or withdrawn
and its licence must still let Vision show it (the photo rule, photo_review.ReviewPhotos).
"""

import base64
import io
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import color_parts as cp
from . import color_parts_round as cpr
from . import config

STAFF_ONLY = ("Color the parts is open to mycomap.org Contributors, Lab Contributors, Project "
              "Leaders and admins for now")
SIGN_IN = "sign in with your mycomap.org account"
PRIVATE = {"Cache-Control": "private, no-store", "Pragma": "no-cache",
           "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer"}


@dataclass
class Settings:
    enabled: bool
    folder: Path
    store_path: Path
    masker: object | None = None        # color_parts_sam.SamMasker or a stand-in (tests)
    sets: tuple = field(default_factory=lambda: tuple(s.code for s in cp.SETS))

    @classmethod
    def from_settings(cls, manifest_path: Path | None = None) -> "Settings":
        store = config.setting("MV_COLOR_PARTS_STORE")       # a local run's own store
        return cls(enabled=config.setting("MV_COLOR_PARTS") == "1",
                   folder=cp.default_dir(manifest_path),
                   store_path=Path(store) if store else cp.store_path(manifest_path))


def observation_url(record_key: str) -> str | None:
    if record_key.startswith("mo:"):
        return f"https://mushroomobserver.org/obs/{record_key[3:]}"
    if record_key.isdigit():
        return f"https://www.inaturalist.org/observations/{record_key}"
    return None


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def register(app, *, settings: Settings, photos, linked: Callable | None = None,
             note=print) -> None:
    """The routes. Needs feedback_api.add_routes to have run first (app.state.feedback_viewer)."""
    from fastapi import Body, HTTPException, Request
    from fastapi.responses import Response

    pools = {}
    if settings.enabled:
        for code in settings.sets:
            try:
                pool = cp.Pool.load(settings.folder, code)
            except (OSError, ValueError, KeyError) as e:
                note(f"[color-parts] {code}: pool not read: {type(e).__name__}: {e}")
                pool = None
            if pool is not None and pool.photos:
                pools[code] = pool
    on = bool(settings.enabled and pools)
    app.state.color_parts_open = on
    if not on:
        @app.api_route("/api/color-parts/{rest:path}", methods=["GET", "POST"],
                       include_in_schema=False)
        def color_parts_off(rest: str):
            raise HTTPException(404, "Color the parts is not turned on here")
        return

    store = cp.Store(settings.store_path)
    masker = settings.masker
    if masker is None:
        from .color_parts_sam import SamMasker
        masker = SamMasker()
    note(f"[color-parts] on: {', '.join(f'{c} ({len(p.photos)} photos)' for c, p in pools.items())}"
         f"; store {settings.store_path}")

    # --- who --------------------------------------------------------------------------------
    def staff(request: Request) -> dict:
        who, _, _, cut = app.state.feedback_viewer(request)
        if not who:
            raise HTTPException(401, SIGN_IN)
        if cut:
            raise HTTPException(403, STAFF_ONLY)
        return who

    def pool_of(set_code: str):
        pool = pools.get(set_code)
        if pool is None:
            raise HTTPException(404, f"no photo set {set_code!r} here")
        return pool

    # --- photos -----------------------------------------------------------------------------
    owners: dict[str, dict] = {}          # set -> photo key -> (source, owner id, owner login)

    def owners_of(pool) -> dict:
        if pool.set_code not in owners:
            ids = [p.photo_id for p in pool.photos]
            got = {}
            for i in range(0, len(ids), 500):
                chunk = ids[i:i + 500]
                for pid, src, uid, sowner, login in photos.query(
                        "select photo_id, source, owner_user_id, source_owner_id, owner_login "
                        f"from photos where photo_id in ({','.join('?' * len(chunk))})",
                        tuple(chunk)):
                    got[int(pid)] = (src, uid, sowner, (login or "").lower())
            owners[pool.set_code] = {p.photo_key: got.get(p.photo_id) for p in pool.photos}
        return owners[pool.set_code]

    def mine(request: Request, pool) -> set[str]:
        """The pool's photos whose owner is one of the person's linked accounts (yours.py)."""
        acc = linked(request) if linked else None
        if acc is None or not getattr(acc, "linked", False):
            return set()
        out = set()
        for key, o in owners_of(pool).items():
            if not o:
                continue
            src, uid, sowner, login = o
            if src == "mo":
                if (sowner is not None and int(sowner) in acc.mo_ids) or login in acc.mo_logins:
                    out.add(key)
            elif (uid is not None and int(uid) in acc.inat_ids) or login in acc.inat_logins:
                out.add(key)
        return out

    def shown_row(key: str):
        """The photo's manifest row while Vision may still show it, else None."""
        row = photos.one(key)
        if row is None:
            return None
        view = photos.permission_view()
        if photos.declined(row, view) or not view.may_show(row.license_class, row.owner_user_id):
            return None
        return row

    images: "OrderedDict[str, tuple[bytes, int, int]]" = OrderedDict()
    images_lock = threading.Lock()

    def work_image(key: str) -> tuple[bytes, int, int]:
        """The photo as the page and SAM see it: JPEG, at most WORK_SIDE on its long side."""
        with images_lock:
            if key in images:
                images.move_to_end(key)
                return images[key]
        row = shown_row(key)
        if row is None:
            raise HTTPException(403, "this photo can't be shown now (its licence or owner)")
        got = photos.image(row, "full")
        if got is None:
            raise HTTPException(404, "the photo could not be read just now")
        from PIL import Image
        with Image.open(io.BytesIO(got[0])) as im:
            im = im.convert("RGB")
        im.thumbnail((cp.WORK_SIDE, cp.WORK_SIDE))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=90)
        hit = (buf.getvalue(), im.width, im.height)
        with images_lock:
            images[key] = hit
            while len(images) > 24:
                images.popitem(last=False)
        return hit

    def pil_image(key: str):
        from PIL import Image
        data, _, _ = work_image(key)
        return Image.open(io.BytesIO(data)).convert("RGB")

    def find(photo_key: str):
        for pool in pools.values():
            if photo_key in pool.by_key:
                return pool
        raise HTTPException(404, "this photo is not in a Color the parts set")

    def group_of(code) -> "cp.PartGroup":
        """A group the page names, refusing one that isn't."""
        g = cp.GROUP_BY_CODE.get(str(code or ""))
        if g is None:
            bad(ValueError(f"no part group {code!r}"))
        return g

    def need_sam() -> None:
        st = masker.state()
        if not st.get("installed", True):
            raise HTTPException(503, "SAM is not installed on this server, so clicks can't be "
                                     "turned into masks here")

    answers_memo: "OrderedDict[tuple, tuple]" = OrderedDict()
    memo_lock = threading.Lock()

    def sam_for(key: str) -> Callable:
        """SAM on this photo, each prompt's answer kept a while: a mask and its Fill ladder, and
        a Save after the clicks, ask the same prompts again."""
        def sam(pts, labs, multi):
            k = (key, tuple(tuple(round(v, 2) for v in p) for p in pts), tuple(labs), bool(multi))
            with memo_lock:
                if k in answers_memo:
                    answers_memo.move_to_end(k)
                    return answers_memo[k]
            got = masker.masks(key, lambda: pil_image(key), pts, labs, multi)
            with memo_lock:
                answers_memo[k] = got
                while len(answers_memo) > 24:      # each up to three 1024-px masks
                    answers_memo.popitem(last=False)
            return got
        return sam

    def bad(e: Exception):
        raise HTTPException(400, str(e))

    def round_now(set_code: str, reports: dict | None = None) -> dict:
        """The round being colored: the one after the last report, counting from when it ended."""
        reports = cpr.read_reports(settings.folder, set_code) if reports is None else reports
        last = max(reports, default=0)
        since = reports[last].get("until") if last else None
        return {"number": last + 1, **store.set_stats(set_code, since),
                "target": cp.ROUND_TARGET, "reports": sorted(reports)}

    # --- what the person has done -----------------------------------------------------------
    def me_stats(user: str, set_code: str) -> dict:
        return {**store.user_stats(user, set_code), "check": cp.check_score(store.checks(user))}

    # --- routes -----------------------------------------------------------------------------
    @app.get("/api/color-parts/report")
    def cp_report(request: Request, set: str = cp.FIRST_SET, round: int | None = None):
        """A finished round's report (the last one unless `round` names one), or report null
        with the round so far when none is finished."""
        who = staff(request)
        pool = pool_of(set)
        reports = cpr.read_reports(settings.folder, pool.set_code)
        number = round if round is not None else max(reports, default=None)
        if number is not None and number not in reports:
            raise HTTPException(404, f"no report for round {number} of this set")
        return {"set": pool.set_code, "rounds": sorted(reports),
                "now": round_now(pool.set_code, reports),
                "report": None if number is None else cpr.for_viewer(
                    reports[number], str(who["sub"]), pool.model_sha256,
                    lambda key: key in pool.by_key and shown_row(key) is not None,
                    observation_url)}

    @app.get("/api/color-parts/state")
    def cp_state(request: Request, set: str = cp.FIRST_SET):
        who = staff(request)
        pool = pool_of(set)
        user = str(who["sub"])
        seen = store.seen(user)
        own = mine(request, pool)
        return {
            "set": pool.set_code,
            "sets": [{"code": s.code, "label": s.label, "open": s.code in pools,
                      "photos": len(pools[s.code].photos) if s.code in pools else 0,
                      "check_photos": len(cp.read_answers(settings.folder).get(s.code, {}))}
                     for s in cp.SETS],
            "parts": [{"code": c, "label": lab, "color": col} for c, lab, col in cp.PARTS],
            "groups": [{"code": g.code, "label": g.label,
                        "buttons": [{"code": b.part, "label": b.label, "what": b.what,
                                     "color": cp.COLOURS[b.part]} for b in g.buttons]}
                       for g in cp.GROUPS],
            "round": round_now(pool.set_code),
            "queues": {"mine": len([k for k in own if k not in seen]),
                       "unsure": len([p for p in pool.photos if not p.gold
                                      and p.photo_key not in seen])},
            "me": me_stats(user, pool.set_code),
            "sam": masker.state(),
            "model": Path(pool.model).parent.name or pool.model,
        }

    @app.get("/api/color-parts/next")
    def cp_next(request: Request, set: str = cp.FIRST_SET, queue: str = "unsure"):
        """The next photo to color: a check photo about every CHECK_EVERY photos (never said),
        else the person's own observations ("mine") or the photos Vision is least sure about."""
        who = staff(request)
        pool = pool_of(set)
        if queue not in ("mine", "unsure"):
            bad(ValueError("queue is mine or unsure"))
        user = str(who["sub"])
        seen = store.seen(user)
        due = (store.colored_count(user) + 1) % cp.CHECK_EVERY == 0
        golds = [k for k in pool.order if pool.by_key[k].gold and k in pool.answers
                 and k not in seen]
        if queue == "mine":
            own = mine(request, pool)
            plain = [k for k in pool.order if k in own and k not in seen]
        else:
            plain = [k for k in pool.order if not pool.by_key[k].gold and k not in seen]
        for key in (golds + plain if due else plain + (golds if queue == "unsure" else [])):
            if shown_row(key) is None:
                continue
            p = pool.by_key[key]
            try:
                _, w, h = work_image(key)
            except HTTPException:
                continue
            group = cp.group_for_name(p.label)
            return {"photo": {
                "photo_key": key, "record_key": p.record_key, "name": p.label,
                "observation_url": observation_url(p.record_key),
                "image": f"/api/color-parts/photo/{key}", "width": w, "height": h,
                "group": group, "genus": (p.label or "").split(" ")[0],
                "guess": pool.guess(key, cp.GROUP_BY_CODE[group]), "queue": queue}}
        return {"photo": None,
                "reason": ("None of your own observations are in this set yet."
                           if queue == "mine" else "Every photo in this set is colored.")}

    @app.get("/api/color-parts/guess")
    def cp_guess(request: Request, photo_key: str, group: str):
        """Vision's guess on a photo read within another group, when the person switches the
        photo's buttons (the photo shows something its genus's group doesn't fit)."""
        staff(request)
        pool = find(photo_key)
        return {"guess": pool.guess(photo_key, group_of(group))}

    @app.get("/api/color-parts/photo/{photo_key}")
    def cp_photo(request: Request, photo_key: str):
        staff(request)
        find(photo_key)
        data, _, _ = work_image(photo_key)
        return Response(data, media_type="image/jpeg", headers=PRIVATE)

    @app.post("/api/color-parts/warm")
    def cp_warm(request: Request, body: dict = Body(...)):
        """Compute SAM's view of the photo while the person looks (the slow part, a few
        seconds on CPU), so their first click is quick."""
        staff(request)
        key = str(body.get("photo_key") or "")
        find(key)
        need_sam()
        seconds = masker.warm(key, lambda: pil_image(key))
        return {"ready": True, "seconds": round(seconds, 2)}

    @app.post("/api/color-parts/mask")
    def cp_mask(request: Request, body: dict = Body(...)):
        """One part's mask from its clicks, and the Fill - / + ladder of its last include click."""
        staff(request)
        key = str(body.get("photo_key") or "")
        find(key)
        try:
            clicks = [cp.parse_click(c) for c in (body.get("clicks") or [])][:cp.MAX_CLICKS]
        except cp.BadClicks as e:
            bad(e)
        if not any(c.label == 1 for c in clicks):
            bad(ValueError("a part's clicks need an include click"))
        need_sam()
        _, w, h = work_image(key)
        sam = sam_for(key)
        m = cp.part_mask(sam, w, h, clicks)
        last = max(i for i, c in enumerate(clicks) if c.label == 1)
        rungs, at = cp.ladder(sam, w, h, clicks, last)
        return {"png": b64(cp.mask_png(m)), "width": w, "height": h, "area": int(m.sum()),
                "ladder": {"index": last, "at": at,
                           "rungs": [{"size": r.size, "grow": r.grow, "area": r.area}
                                     for r in rungs]}}

    def expert_masks(pool, key: str, w: int, h: int) -> dict[str, np.ndarray]:
        got = store.answer_masks(key)
        if got and all(m.shape == (h, w) for m in got.values()):
            return got
        need_sam()
        sam = sam_for(key)
        answer = cp.parse_part_clicks(pool.answers[key].get("clicks") or {})
        masks = {part: cp.part_mask(sam, w, h, cs) for part, cs in answer.items()}
        masks = {p: m for p, m in masks.items() if m.any()}
        store.put_answer_masks(key, masks)
        return masks

    @app.post("/api/color-parts/save")
    def cp_save(request: Request, body: dict = Body(...)):
        """Done or "Vision's guess is right": the clicks (marks.json's shape) and each part's
        mask; on a check photo, the grade against the expert's colors."""
        who = staff(request)
        user = str(who["sub"])
        key = str(body.get("photo_key") or "")
        pool = find(key)
        accepted = bool(body.get("accepted"))
        p = pool.by_key[key]
        # The buttons it was colored with: the page's, else its genus's group.
        group = group_of(body.get("group") or cp.group_for_name(p.label))
        try:
            clicks = cp.parse_part_clicks(body.get("clicks") or {})
            cp.check_group_parts(group, clicks)
        except cp.BadClicks as e:
            bad(e)
        if not clicks and not accepted:
            bad(ValueError("Nothing colored yet. Click a part, or press “Vision’s "
                           "guess is right”."))
        note_text = str(body.get("note") or "")[:2000]
        views = [str(v)[:40] for v in (body.get("views") or [])][:10]
        _, w, h = work_image(key)
        if clicks:
            need_sam()
        sam = sam_for(key)
        masks = {part: cp.part_mask(sam, w, h, cs) for part, cs in clicks.items()}
        masks = {p: m for p, m in masks.items() if m.any()}
        guess = cp.guess_parts(p.labels, p.grid, w, h, group)
        missed = cp.missed_by_vision(masks, guess)
        check = None
        is_check = p.gold and key in pool.answers
        if is_check:
            expert = expert_masks(pool, key, w, h)
            graded = {**guess, **masks} if accepted else masks
            check = cp.grade(graded, expert, group,
                             own=cp.group_or_general(cp.group_for_name(p.label)))
        if check and check["total"]:
            check["expert"] = {part: b64(cp.mask_png(m)) for part, m in expert.items()}
            check["yours"] = {part: b64(cp.mask_png(m)) for part, m in graded.items()}
        else:                       # not a check photo, or nothing on it to ask for
            check, is_check = None, False
        score = cp.check_score(store.checks(user)
                               + ([(check["matched"], check["total"])] if check else []))
        entry = cp.marks_entry(key, clicks, accepted, note_text, views, group.code)
        store.save(user, key, pool.set_code, "accepted" if accepted and not clicks else "done",
                   entry, masks, check_photo=is_check, weight=score["weight"], missed=missed,
                   guess_model=pool.model_sha256 or None,
                   check={"matched": check["matched"], "total": check["total"],
                          "rows": check["rows"]} if check else None)
        return {"saved": True, "status": "accepted" if accepted and not clicks else "done",
                "missed_parts": missed,
                "missed_labels": [group.label_of(m) for m in missed],
                "check": check, "me": me_stats(user, pool.set_code)}

    @app.post("/api/color-parts/skip")
    def cp_skip(request: Request, body: dict = Body(...)):
        """Skip photo: nothing is saved but that this person skipped it (it is not served again)."""
        who = staff(request)
        key = str(body.get("photo_key") or "")
        pool = find(key)
        user = str(who["sub"])
        had = store.entry(user, key)
        if had and had["status"] != "skipped":       # never undo a saved coloring
            return {"skipped": False, "status": had["status"]}
        store.save(user, key, pool.set_code, "skipped", {"photo_key": key})
        return {"skipped": True}
