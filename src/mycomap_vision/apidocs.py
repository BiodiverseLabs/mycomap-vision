"""The public outline of the MycoMap Vision API (v1), as data.

One source for every page that documents the API: the Vision site's API page (Research > API) and the
"MycoMap Vision API" tab on mycomap.org/api-docs both render GET /api/docs/v1.json, which
`outline()` builds. Each endpoint says whether this server has it turned on, so neither
page promises what isn't there. docs/api.md is the full contract; this is what a developer
needs, in plain words, with nothing internal (no backbone or method names, Steve
2026-10-11).

Blocks are deliberately few, so both renderers stay small:
  {"type": "p", "text"}                     inline `code` and [label](https://…) links
  {"type": "list", "items": [text]}
  {"type": "table", "columns": [..], "rows": [[..]]}
  {"type": "code", "lang", "text"}
  {"type": "endpoint", "method", "path", "status", "summary", "auth",
   "fields": [[name, type, required, notes]], "request", "response", "notes": [text]}
"""

from __future__ import annotations

import json

from .apiv1 import CONFIDENT_AT, confident_rule
from .settled import FAMILY_AT, GENUS_AT, SPECIES_AT

BASE_URL = "https://vision.mycomap.org/api/v1"
PAGE_URL = "https://vision.mycomap.org/research/api"   # /api-docs leads there too
STATUSES = ("available", "planned")

# The model answering on vision.mycomap.org: v2, the default (checked 2026-12-16). Every example
# below shows it, so the outline matches what a caller sees. The release's card describes v1, so
# v2 has no version or data of its own (modelcard.belongs_to).
LIVE_MODEL = {"name": "MycoMap Vision v2", "label": "MycoMap Vision v2", "version": None,
              "data": None, "calibrated_on": "2026-11-24"}
LIVE_REFERENCE = {"records": 186913, "species": 18296, "photos": 789421}
# The other model a call may name, as it was when it went live (2026-10-14).
V1_MODEL = {"name": "MycoMap Vision v1", "label": "MycoMap Vision v1", "version": "2026-10-13",
            "data": {"snapshot": "2026-10-13", "records": 176655, "species": 18944,
                     "genera": 1543},
            "calibrated_on": "2026-10-13"}
V1_REFERENCE = {"records": 169129, "species": 17854, "photos": 684135}
# p(fungus) below this, the gate says "not sure" (GET /api/health, 2026-12-16).
GATE_NOT_SURE_BELOW = 0.6
SHORT_MODEL = {"name": LIVE_MODEL["name"], "version": LIVE_MODEL["version"]}

ANSWER_EXAMPLE = {
    "request_id": "r_8sK2…",
    "model": LIVE_MODEL,
    "photos": 2,
    "context_used": {"latitude": 40.1, "longitude": -83.0, "observed_on": "2026-10-11",
                     "place_from": "entered", "date_from": "photo"},
    "gate": {"verdict": "fungus", "message": None, "left_out": [],
             "photos": [{"verdict": "fungus", "p_fungus": 0.98, "message": None}]},
    "answer": {"rank": "genus", "name": "Amanita", "confidence": 0.91},
    "rating_species": None,
    "confidence_withheld": False,
    "species_url": "https://mycomap.org/species/Amanita%20muscaria",
    "ranks": {
        "species": [{"name": "Amanita muscaria", "score": 0.81, "confidence": 0.62,
                     "confident": False, "reference_records": 412,
                     "place": {"nearest_record_km": 20, "in_season": True,
                               "far_from_known": False, "note": None}}],
        "genus": [{"name": "Amanita", "confidence": 0.91, "confident": True,
                   "reference_records": 3120,
                   "place": {"nearest_record_km": 10, "in_season": True,
                             "far_from_known": False, "note": None}}],
        "family": ["…"], "order": ["…"], "class": ["…"], "phylum": ["…"]},
    "prior": {"applied": True},
    "photo_only_top": {},
    "likely": {"species": {"coverage": 0.9, "checked_coverage": 0.6, "names": ["…"]}},
    "specimens": [{"name": "Amanita muscaria", "similarity": 0.83, "matched_query_photo": 1,
                   "photo_url": "https://…/medium.jpg", "photo_owner": "…",
                   "photo_withheld": False, "source": "inat", "source_id": "123456789",
                   "record_url": "https://www.inaturalist.org/observations/123456789"}],
    "per_photo": [{"photo": 0, "gate": {"verdict": "fungus", "p_fungus": 0.98},
                   "ranks": {"species": ["…"], "genus": ["…"]},
                   "overall_top": {"species": {"name": "Amanita muscaria", "position": 2,
                                               "confidence": 0.21}},
                   "specimens": ["…"]}],
    "photo_request": None,
    "hints": ["Add a photo of the underside."],
    "timing": {"queue_ms": 0, "fetch_ms": None, "decode_ms": 41, "embed_ms": 3180,
               "score_ms": 2010, "model_ms": 5190, "total_ms": 5260,
               "photos_embedded": 2, "photos_reused": 0},
    "usage": {"plan": "free", "used": 37, "limit": 100, "period": "2026-10",
              "resets_at": "2026-11-01T00:00:00Z"},
}


LIFE_EXAMPLE = {
    "request_id": "r_5tQz…", "photos": 1,
    "summary": "Likely genus Asclepias (milkweeds).",
    "likely_genus": {"name": "Asclepias", "common_name": "milkweeds", "inat_taxon_id": 47906,
                     "sure": True},
    "answer": {"rank": "genus", "name": "Asclepias", "common_name": "milkweeds",
               "inat_taxon_id": 47906, "kind": "plant"},
    "suggestions": [{"name": "Asclepias syriaca", "common_name": "common milkweed",
                     "inat_taxon_id": 47911, "kind": "plant", "recorded_there": True}],
    "message": None, "hint": None, "region": "IN",
    "second_opinion": {"source": "iNaturalist", "status": "ok", "agrees_on": "genus", "names": [
        {"rank": "species", "name": "Asclepias speciosa", "inat_taxon_id": 62292, "score": 82.0,
         "label": "iNaturalist suggests · 82%"}]},
    "model": {"name": "General names of life", "species": 128903,
              "covers": "species recorded in the United States or Canada"},
    "usage": {"plan": "member", "used": 13, "limit": 300, "period": "2026-12",
              "resets_at": "2027-01-01T00:00:00Z"},
    "timing": {"total_ms": 2400},
}


def _json(value) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False)


# The `model` option (Steve, 2026-11-29: "lets make the option live on the site").
MODEL_NOTE = "Which model answers: `v2` (MycoMap Vision v2, the default) or `v1`. Leave it out for the default. `GET /models` lists the models your token may name; a model not listed there is refused (400 `model_not_offered`). Every answer's `model.label` says which model gave it."


def outline(enabled: dict[str, bool]) -> dict:
    """The outline, with each endpoint `available` when `enabled` says its part is on
    here, else `planned`. Parts: identify, life, sessions, by_observation, taxon_counts, usage,
    models."""
    def status(part: str) -> str:
        return "available" if enabled.get(part) else "planned"

    photo_fields = [
        ["photos", "file, 1–10", "yes", "Photos of ONE find, several angles. JPEG preferred; PNG and WebP work."],
        ["latitude, longitude", "number", "no", "Decimal degrees, sent together. Used to weigh the names and for each name's place cue, never stored."],
        ["observed_on", "YYYY-MM-DD", "no", "The day it was found, used like the place. Read from the photo's EXIF date when not sent."],
        ["top_k", "1–10", "no", "Candidates per rank (default 5)."],
        ["model", "`v2` or `v1`", "no", MODEL_NOTE],
        ["client_ref", "string ≤ 64", "no", "Your id for the find. The same find identified again within a day (or after its session) isn't counted twice."],
        ["include", "photo indices", "no", "Photos to count even though their photo type would leave them out (0-based, comma-separated, such as `1,3`); see `photo_types`. Ignored while photo types are off."],
    ]
    return {
        "title": "MycoMap Vision API",
        "version": "v1",
        "base_url": BASE_URL,
        "page_url": PAGE_URL,
        "summary": ("Identify fungi from photos with MycoMap Vision, which compares them with "
                    "DNA-verified records from MycoMap's community science network."),
        "sections": [
            {"id": "overview", "title": "Overview", "blocks": [
                {"type": "p", "text": "Send photos of a find; get back the most likely species, "
                 "genus and higher groups, the DNA-verified specimens that look most alike, "
                 "and how confident Vision is. Every answer also says, photo by photo, what "
                 "each photo suggests on its own. Send the find's place and date too: Vision "
                 "uses them to weigh the names, and says how near and how in season each "
                 "name's DNA-verified records are."},
                {"type": "p", "text": f"Base URL: `{BASE_URL}`. Everything is JSON over HTTPS. "
                 "The API is opening in stages: endpoints marked **available** answer now; "
                 "**planned** ones are agreed and coming."},
                {"type": "list", "items": [
                    "Vision only knows fungi that someone has DNA-verified, mostly in North "
                    "America. A species with few verified records is hard for it to name.",
                    "A suggestion is not an identification. Never use it to decide whether "
                    "something is safe to eat.",
                ]},
            ]},
            {"id": "access", "title": "Getting access", "blocks": [
                {"type": "p", "text": "Use a **Vision token**: request one on mycomap.org "
                 "([Vision API keys](https://mycomap.org/vision-keys)) with a short note on what "
                 "it is for; it works once a mycomap.org admin approves it. Send it on every "
                 "call:"},
                {"type": "code", "lang": "http", "text": "Authorization: Bearer vision_…"},
                {"type": "p", "text": "`X-API-Key: vision_…` works too. Keep tokens secret; "
                 "revoke one on mycomap.org at any time (Vision stops accepting it within a "
                 "minute). The MycoMap app uses short-lived tokens of its own; you don't need "
                 "those."},
            ]},
            {"id": "identify", "title": "Identify", "blocks": [
                {"type": "endpoint", "method": "POST", "path": "/identify",
                 "status": status("identify"),
                 "summary": "Identify one find from 1–10 photos.",
                 "auth": "Vision token",
                 "fields": photo_fields,
                 "request": ("curl -X POST " + BASE_URL + "/identify \\\n"
                             "  -H 'Authorization: Bearer vision_…' \\\n"
                             "  -F photos=@cap.jpg -F photos=@underside.jpg \\\n"
                             "  -F latitude=40.12 -F longitude=-82.98 -F observed_on=2026-10-11"),
                 "response": _json(ANSWER_EXAMPLE),
                 "notes": ["The answer is described field by field under **The answer**."]},
                {"type": "endpoint", "method": "POST", "path": "/identify/life",
                 "status": status("life"),
                 "summary": "Name a living thing that is not a fungus, from 1–5 photos of it.",
                 "auth": "Vision token",
                 "fields": [
                     ["photos", "file, 1–5", "yes", "Photos of ONE thing. JPEG preferred; PNG and WebP work."],
                     ["region", "two letters", "no", "The US state or Canadian province it was found in, such as `IN` or `ON`. It makes the names noticeably better. Don't send coordinates here."],
                     ["client_ref", "string ≤ 64", "no", "Your id for the find. Send the one you used for `/identify` and the same find isn't counted twice within a day."],
                     ["second_opinion", "true or false", "no", "Whether iNaturalist is asked too (default `true`). It is sent up to three of the photos, and no place, under your own linked iNaturalist account; a developer token has 300 photos a day."],
                     ["chances", "true or false", "no", "`true` adds a `chance` from 0 to 1 to `answer`, `likely_genus` and each of the `suggestions` (default `false`). They are not calibrated and run a little high. A fungus has none: the field is absent, and `/identify` states its own."]],
                 "request": ("curl -X POST " + BASE_URL + "/identify/life \\\n"
                             "  -H 'Authorization: Bearer vision_…' \\\n"
                             "  -F photos=@leaf.jpg -F region=IN"),
                 "response": _json(LIFE_EXAMPLE),
                 "notes": [
                     "**You choose when to call it.** `/identify` never does this by itself. When "
                     "none of its photos show a fungus, its answer carries `other_life` with this "
                     "path.",
                     "This is a general model of living things, not MycoMap's DNA-verified one. It "
                     "compares the photos with the names of about 129,000 species recorded in the "
                     "United States or Canada; elsewhere it can be confidently wrong.",
                     "`likely_genus` is always the likeliest genus; `sure` says whether the photos "
                     "support it. `summary` puts the answer in a sentence, the genus first.",
                     "`answer` is the finest rank the photos support (`species`, `genus`, `family`, "
                     "`order`, `class`, `phylum` or `kingdom`), or `null` with a `message`. Lichens, "
                     "ants, and plants that aren't trees, are named to genus at most; slime molds, "
                     "bees and wasps to family.",
                     "`suggestions` always lists up to five species, likeliest first. "
                     "`recorded_there` says whether iNaturalist has at least 10 records of it in "
                     "the `region`, and is `null` without one.",
                     "`second_opinion.names` holds what iNaturalist suggests for the same photos and "
                     "this answer doesn't give: at most three names, each at 70 or more. `agrees_on` is "
                     "`species` or `genus` when iNaturalist is as sure of the same one, else `null`. "
                     "Neither ever changes `answer`. It is asked "
                     "with the token owner's own linked iNaturalist account. `status` is `ok`, "
                     "`not_connected` (link iNaturalist on mycomap.org) or `unavailable`; the whole "
                     "field is `null` when nobody was asked.",
                     "Our own names carry no percentage: they were measured as too high. The "
                     "`score` in `second_opinion` is iNaturalist's.",
                     "`kind` is `plant`, `moss_or_liverwort`, `lichen`, `fungus`, `slime_mold`, "
                     "`insect`, `spider`, `animal` or `other`. For a `fungus`, `hint` sends you to "
                     "`/identify`.",
                     "A photo of something that isn't alive is still compared with living things, "
                     "so its suggestions mean nothing.",
                     "It counts as one identification, and waits behind fungus identifications."]},
                {"type": "endpoint", "method": "POST", "path": "/identify/inat/{observation_id}",
                 "status": status("by_observation"),
                 "summary": "Identify an iNaturalist observation from its photos.",
                 "auth": "Vision token",
                 "fields": [["use_place", "boolean", "no", "Use the observation's public place (default true). An obscured location is used as iNaturalist publishes it."],
                            ["use_date", "boolean", "no", "Use its date (default true)."],
                            ["top_k", "1–10", "no", "Candidates per rank."],
                            ["client_ref", "string ≤ 64", "no", "Defaults to inat:<id>, so the same observation within a day is counted once."],
                            ["rerun", "boolean", "no", "Run it afresh and replace the kept answer (default false)."],
                            ["model", "`v1` or `v2`", "no", "As for identify. Each model keeps its own answer."],
                            ["include", "list of photo indices", "no", "As for identify (`[1]`). An answer is kept for each set of photos counted, so one kept without a photo is never served for a call that includes it."]],
                 "request": ("curl -X POST " + BASE_URL + "/identify/inat/123456789 \\\n"
                             "  -H 'Authorization: Bearer YOUR_TOKEN' \\\n"
                             "  -H 'Content-Type: application/json' -d '{\"top_k\": 5}'"),
                 "notes": ["Send JSON or no body. Vision reads up to 10 of the observation's "
                           "photos politely, one observation at a time, so expect a few "
                           "seconds more (`timing.fetch_ms`). Photos are kept in memory only.",
                           "The answer is the usual one plus `observation` (the source, its "
                           "link, photos read, whether a place was used, and the source's "
                           "current name for comparison).",
                           "If the observation is itself one of Vision's DNA-verified "
                           "references, it is left out of the comparison, its place and date "
                           "aren't used, nothing is fetched, and `excluded_reference` says so. "
                           "So is every other record of the same find: the one it links to "
                           "under the other source, and its Mushroom Observer <-> iNaturalist "
                           "cross-posts (the same picture), so a cross-post never matches "
                           "itself. `left_out_photos` counts the reference photos left out.",
                           "Answers are kept: the same observation with the same options "
                           "comes back at once, without reading it again (`\"cached\": true`), "
                           "including one someone got on the Identify page, until you send "
                           "`\"rerun\": true`. Nothing is run again on its own, not even for a "
                           "new release. `answered` says when it was run, who asked, and "
                           "whether Vision's reference set is still the same (`current`).",
                           "Refusals: 404 `observation_not_found`, 422 `no_usable_photos`, "
                           "502 `source_unavailable` (try again after `Retry-After`)."]},
                {"type": "endpoint", "method": "POST", "path": "/identify/mo/{observation_id}",
                 "status": status("by_observation"),
                 "summary": "Identify a Mushroom Observer observation from its photos.",
                 "auth": "Vision token",
                 "fields": [["use_place", "boolean", "no", "As above: Mushroom Observer's GPS unless hidden, else a small named place's centre."],
                            ["use_date", "boolean", "no", "As above."],
                            ["top_k", "1–10", "no", "Candidates per rank."],
                            ["client_ref", "string ≤ 64", "no", "Defaults to mo:<id>."],
                            ["model", "`v1` or `v2`", "no", "As for identify."],
                            ["rerun", "boolean", "no", "As above."],
                            ["include", "list of photo indices", "no", "As above."]],
                 "notes": ["Mushroom Observer asks for one request every 5 seconds, photos "
                           "included, so expect about 5 seconds a photo the first time; a kept "
                           "answer comes back at once, as for iNaturalist."]},
                {"type": "endpoint", "method": "GET", "path": "/answers/{inat|mo}/{observation_id}",
                 "status": status("by_observation"),
                 "summary": "The answer Vision already holds for an observation, if any.",
                 "auth": "Vision token",
                 "fields": [["use_place", "boolean", "no", "As for identify (default true)."],
                            ["use_date", "boolean", "no", "As for identify (default true)."],
                            ["top_k", "1–10", "no", "As for identify (default 5)."],
                            ["include", "photo indices", "no", "As for identify (comma-separated): the answer kept with those photos counted."]],
                 "request": ("curl " + BASE_URL + "/answers/inat/123456789 \\\n"
                             "  -H 'Authorization: Bearer YOUR_TOKEN'"),
                 "notes": ["Returns the kept answer, under whichever `model.answers_version` "
                           "it was given (`answered.current` says whether that is still "
                           "today's), from an earlier identify by observation or from "
                           "someone's run on the Identify page, in the same shape (`\"cached\": true`; "
                           "`kept_from` is `api` or `site`). Nothing is read or scored, and "
                           "nothing is counted.",
                           "404 `not_answered` when Vision holds no such answer."]},
            ]},
            {"id": "sessions", "title": "Observation sessions", "blocks": [
                {"type": "p", "text": "For apps that send photos one at a time as they are "
                 "taken. Open a session, add each photo, and every answer is the combined "
                 "answer over all the session's photos, recomputed by Vision. Photos are "
                 "never kept: only what is needed to score them, until the session ends "
                 "(30 minutes after the last call, 2 hours at most)."},
                {"type": "endpoint", "method": "POST", "path": "/sessions",
                 "status": status("sessions"), "summary": "Open a session.",
                 "auth": "Vision token",
                 "fields": [["latitude, longitude", "number", "no", "As for identify."],
                            ["observed_on", "YYYY-MM-DD", "no", "As for identify."],
                            ["client_ref", "string ≤ 64", "no", "Your own id for the find."],
                            ["model", "`v1` or `v2`", "no", "As for identify; every photo in the session is answered by it."]],
                 "response": _json({"session_id": "s_7Yp2…", "expires_at": "2026-10-11T15:42:00Z",
                                    "max_photos": 10,
                                    "model": SHORT_MODEL})},
                {"type": "endpoint", "method": "POST", "path": "/sessions/{session_id}/photos",
                 "status": status("sessions"),
                 "summary": "Add one photo; get its own answer and the updated combined answer.",
                 "auth": "Vision token",
                 "fields": [["photo", "file", "yes", "One photo."],
                            ["photo_ref", "string ≤ 64", "yes", "Your id for the photo. Sending the same one again returns the current answer without counting again."]],
                 "response": _json({"photo": {"photo_ref": "p1", "index": 0, "ranks": "…"},
                                    "combined": "the answer, as for identify",
                                    "photos_scored": 1, "timing": "…", "usage": "…"})},
                {"type": "endpoint", "method": "PATCH", "path": "/sessions/{session_id}",
                 "status": status("sessions"), "summary": "Set or change the place and date.",
                 "auth": "Vision token",
                 "fields": [["latitude, longitude, observed_on", "", "no", "As above."],
                            ["include_photos", "list of photo_ref", "no", "Photos to count even though their photo type would leave them out (see `photo_types`); replaces the list sent before."]]},
                {"type": "endpoint", "method": "GET", "path": "/sessions/{session_id}",
                 "status": status("sessions"), "summary": "The current combined answer.",
                 "auth": "Vision token"},
                {"type": "endpoint", "method": "DELETE",
                 "path": "/sessions/{session_id}/photos/{photo_ref}",
                 "status": status("sessions"), "summary": "Remove a photo; the answer is recomputed.",
                 "auth": "Vision token"},
                {"type": "endpoint", "method": "DELETE", "path": "/sessions/{session_id}",
                 "status": status("sessions"), "summary": "End the session (do this when the find is saved).",
                 "auth": "Vision token"},
            ]},
            {"id": "reference", "title": "Reference data", "blocks": [
                {"type": "endpoint", "method": "GET", "path": "/taxon-counts",
                 "status": status("taxon_counts"),
                 "summary": "How many DNA-verified reference records Vision has for each "
                            "species, genus and family.",
                 "auth": "Vision token",
                 "response": _json({"generated_at": "2026-10-11T12:00:00Z",
                                    "model": SHORT_MODEL,
                                    "species": {"Amanita muscaria": 412},
                                    "genera": {"Amanita": 3120}, "families": {"Amanitaceae": 3300},
                                    "totals": {"records": LIVE_REFERENCE["records"]}}),
                 "notes": ["Cached for an hour; send `If-None-Match` with the last `ETag`."]},
                {"type": "endpoint", "method": "GET", "path": "/models",
                 "status": status("models"), "summary": "The models you may use, the default first, each with its reference set.",
                 "auth": "Vision token",
                 "response": _json({"models": [{**LIVE_MODEL, "id": "v2", "default": True,
                                                "confident_at": CONFIDENT_AT,
                                                "confident_rule": confident_rule(),
                                                "reference": LIVE_REFERENCE},
                                               {**V1_MODEL, "id": "v1", "default": False,
                                                "confident_at": CONFIDENT_AT,
                                                "confident_rule": confident_rule(),
                                                "reference": V1_REFERENCE}],
                                    "limits": {"max_photos": 10, "photos_per_minute": 20}}),
                 "notes": ["Also its data snapshot, calibration date, the ranks answered, "
                           "request limits and which parts of the API are on.",
                           "`answers_version` names what Vision answers from now; a kept "
                           "answer under another one says `answered.current: false`.",
                           "Each model's `id` is what you send as `model` (`v1`, `v2`). Only the "
                           "v1 model carries a `version` and `data` card; v2 shows "
                           "`null` for both.",
                           MODEL_NOTE]},
                {"type": "endpoint", "method": "GET", "path": "/usage",
                 "status": status("usage"), "summary": "Your token's use and limit this month.",
                 "auth": "Vision token",
                 "response": _json({"usage": {"plan": "member", "used": 12, "limit": 300,
                                              "period": "2026-10",
                                              "resets_at": "2026-11-01T00:00:00Z"},
                                    "quotas": "enforce", "pool": "member",
                                    "limit_source": "plan"}),
                 "notes": ["Reading it is never counted. `pool` is `member` when the token "
                           "shares its owner's month, `key` when it has its own limit."]},
            ]},
            {"id": "answer", "title": "The answer", "blocks": [
                {"type": "table", "columns": ["Field", "What it is"], "rows": [
                    ["`answer`", "Vision's answer in one line: the most precise rank it is confident at (`{rank, name, confidence}`), or `null` when it isn't confident even at family."],
                    ["`rating_species`", "`{name, confidence}` or `null`: the species a score or rating may count the find as, on a lower line than `answer` (0.70, or a 0.30 lead with its genus at 0.70). It is not Vision's answer: don't show it as one."],
                    ["`ranks`", "The top candidates at species, genus, family, order, class and phylum, combining all the photos. Order and above have names and scores but no confidence yet."],
                    ["`confidence`", "How likely the name is to be right, from 0 to 1. Calibrated on the validation split of MycoMap's frozen dataset release v1 (DNA-verified records the model did not learn from), and fitted again when a new model or release is built; `model.calibrated_on` gives the date. A species stands only as far as its DNA-verified references carry it (Steve, 2026-11-29): one with a single reference record never reads above 0.49, and each band of reference counts is scaled to what that band actually gets right on held-out records. `null` when it can't be stated (see `gate`)."],
                    ["`confident`", f"`true` for a rank's top name when the photos show a fungus and the name is settled: its confidence is at least {SPECIES_AT:.2f} at species, {GENUS_AT:.2f} at genus and {FAMILY_AT:.2f} at family (Steve, 2026-12-22; before that 0.70 at every rank, and a species also stood on a 0.30 lead over the next one). Never a species whose nearest DNA-verified record is far from the find (its `place.far_from_known`): there the genus or family is the answer. From one photo, a species is `confident` only at a confidence of 0.90 or more. `GET /models` states the rule as `confident_rule`. Confident answers are calibrated on v1's validation split, whose photos are DNA-verified records' own; expect fewer of them with field photos."],
                    ["`reference_records`", "How many DNA-verified records Vision has of that name. Under 5, Vision is rarely right at species."],
                    ["`place`", "On species and genus names, when you send a place or date: distance to the nearest verified record of that name (rounded to 10 km), whether the date is in its known season, and a `note` when the find would be far from known records or out of season."],
                    ["`confused_with`", "On a species name that people often get wrong: what DNA said instead on mycomap.org's DNA-checked iNaturalist finds called that name (up to 3 names with their number of finds), how many finds were called it and how many DNA said were something else, and a one-line `note` to show under the name. Absent otherwise. Rebuilt nightly from [mycomap.org/misid](https://mycomap.org/misid)."],
                    ["`prior`", "`{applied}`: `true` when the place or date you sent moved the scores."],
                    ["`photo_only_top`", "The ranks where place and date changed the top name, with the name the photos alone would have put first (`{}` when they changed none)."],
                    ["`likely`", "A short list per rank that held the right name about the stated share of the time in testing."],
                    ["`specimens`", "The DNA-verified records that look most alike, with a photo when its licence or its photographer allows, and a link to the record."],
                    ["`per_photo`", "What each photo says on its own, so you can see which photo pulled the answer which way."],
                    ["`species_url`", "The top species' page on mycomap.org, or `null`."],
                    ["`confidence_withheld`", "`true` when no photo clearly shows a fungus, so every `confidence` is `null` and nothing is `confident`."],
                    ["`gate`", f"Whether each photo shows a fungus (`fungus`, `unsure`, `not_fungus`), with `p_fungus`; below {GATE_NOT_SURE_BELOW:.2f} a photo is at best `unsure`. A photo that isn't one is left out; when none clearly is, names are given without a confidence."],
                    ["`photo_types`", "What kind of photo each one is, when photo types are on (absent otherwise): `per_photo[i].photo_type` is `{type, p, band, label, left_out, included}`. `type` is `specimen` for an ordinary photo of the fungus, else `micrograph`, `slip` (a label or field slip), `habitat`, `uv`, `chemical`, `spore_print`, `dried`, `people`, `tree`, `drawing` or `not_fungus`; `band` is `high`, `medium` or `low` (how often such a tag was right when checked by eye); `label` is the words to show beside the photo, or `null` for none. A `micrograph` or `slip` photo in the `high` band is left out of the answer (`photo_types.left_out`) unless you send it in `include` (`photo_types.included`); every other type, `habitat` included, is tagged only and still counts. When every photo would be left out, none is (`photo_types.kept_all`): the confidence is still stated, with the hint \"Only non-specimen photos: this answer is less reliable.\" A kept answer says in `answered.photo_tagger` which tagger made it; one kept before photo types is still served, with `answered.current` false."],
                    ["`other_life`", "Where no photo shows a fungus, or one looks like a slime mold: `{path, message}`, the path that names other living things (`/identify/life`). `null` otherwise."],
                    ["`hints`", "Short suggestions, such as which photo would help most."],
                    ["`photo_request`", "`{why, text}` or `null`: ask for more photos before anything else. `why` is `one_photo` (one photo answered and no species at 90% or more) or `habitat_only` (every photo that answered is a habitat photo). Show `text` at the top of your answer; on one photo the right species was named about half the time, on several about two thirds (Steve, 2026-11-29)."],
                    ["`model`", "`{name, version, data, calibrated_on}`. `version` names the DNA-verified data the model learned from: the date it was exported from mycomap.org, then .2, .3 for later builds on it. Store it with a suggestion to know which model made it. `data` gives that snapshot's date and size (records, species, genera)."],
                    ["`context_used`", "The place (rounded to 0.1°) and date that were used, and whether each came from you or the photo."],
                    ["`timing`", "How long the call took on the server; see below."],
                    ["`usage`", "Your plan, use and limit this month."],
                ]},
            ]},
            {"id": "timing", "title": "Timing", "blocks": [
                {"type": "p", "text": "Every answer reports its time on the server, in "
                 "milliseconds (also as a `Server-Timing` header)."},
                {"type": "table", "columns": ["Field", "Meaning"], "rows": [
                    ["`queue_ms`", "Waiting for other identifications ahead of yours."],
                    ["`fetch_ms`", "Fetching photos from iNaturalist or Mushroom Observer (by-observation calls only)."],
                    ["`decode_ms`", "Reading and resizing your photos."],
                    ["`embed_ms`", "The model reading your photos (grows with the number of photos)."],
                    ["`score_ms`", "Comparing with the reference set and building the answer."],
                    ["`model_ms`", "`embed_ms + score_ms`."],
                    ["`total_ms`", "From arrival to answer, everything included."],
                ]},
            ]},
            {"id": "errors", "title": "Errors", "blocks": [
                {"type": "p", "text": "A refusal is JSON `{\"code\", \"detail\"}`. When trying "
                 "again later can work, it has a `Retry-After` header and "
                 "`retry_after_seconds`."},
                {"type": "table", "columns": ["Status", "code", "When"], "rows": [
                    ["400", "`bad_request`, `too_many_photos`", "A field is missing or wrong; more than 10 photos."],
                    ["401", "`invalid_token`, `token_expired`", "No token, or one Vision doesn't accept."],
                    ["403", "`key_inactive`", "The token is pending approval, disabled or revoked."],
                    ["404", "`not_found`, `session_gone`, `observation_not_found`", "No such route (or not open yet), session or observation."],
                    ["413 / 415", "`too_large`, `unsupported_image`", "Over 25 MB a file, 80 MB a call, 210 MP for a JPEG or 60 MP for other formats; not an image."],
                    ["429", "`rate_limited`, `quota_exceeded`", "Too many photos this minute; this month's identifications used up."],
                    ["503", "`busy`, `updating`, `auth_unavailable`", "Vision is busy or updating; try again after `Retry-After` seconds."],
                ]},
            ]},
            {"id": "limits", "title": "Limits", "blocks": [
                {"type": "list", "items": [
                    "Monthly identifications per member, by membership plan (a call, or a "
                    "session from its first photo, counts once; extra photos don't cost more). "
                    "All of a member's tokens share one allowance.",
                    "Up to 20 photos a minute per member, and 10 photos per identification.",
                    "When many people identify at once, calls wait in a queue; one that "
                    "would wait too long is answered 503 `busy` with an honest `Retry-After`.",
                ]},
            ]},
            {"id": "photos", "title": "Photos that work well", "blocks": [
                {"type": "list", "items": [
                    "The model looks at a small image, so a long side of 640–1024 px is plenty "
                    "(JPEG quality 80–85, about 100–250 KB). Bigger files only take longer.",
                    "Keep the photo's EXIF date, or send `observed_on`. Many resizers drop EXIF.",
                    "Location is optional; strip GPS if you'd rather not send it. Nothing is kept.",
                    "Photograph the cap from above, the underside (gills, pores or teeth) and "
                    "the stem with its base. Several angles of one find beat one photo.",
                ]},
            ]},
            {"id": "rules", "title": "Using the results", "blocks": [
                {"type": "list", "items": [
                    "Call it \"MycoMap Vision\" when you show its suggestions.",
                    "Show specimen photos only from the `photo_url` given, with their "
                    "photographer, and link `record_url`. Don't copy or re-host them.",
                    "Vision never reveals where a reference record was found; don't try to "
                    "work it out from the answers.",
                ]},
            ]},
        ],
    }


def endpoints(doc: dict) -> list[dict]:
    return [b for s in doc["sections"] for b in s["blocks"] if b["type"] == "endpoint"]
