# Color the parts: build plan (first version, staff only)

Status: built on `feat/color-the-parts`, 20 Dec 2026. Not merged, not deployed.

A third tab on Human Feedback, beside Photos and Taxonomy, where a person colors the parts of a
mushroom photo (cap, gills, stem, ring, base, ...) to train Vision's part detector. It follows
the design mockup (canvas artifact `8bc44095`, `project/Main.dc.html`) and the reviewer how-to
(Claude Docs `e34675e9`). This first version is for staff only and starts with the gilled set.

## What the tab does

- **The coloring screen.** The photo, with Vision's guess drawn faintly under it: the part
  detector's own answer for each of the photo's 32 x 32 patches, never a hand-drawn shape.
  The person picks a part button, clicks the part, and SAM returns its mask. Dragging along a
  part instead (a thin or see-through stem) colors SAM's small mask at points about 3% of the
  photo apart along the drag, joined, saved as one click with the drag's points sixth (at most
  16). Steve's 60 gold stems, as one click against a drag (mean overlap with his stem 0.56 against
  0.82; at least half overlap on 57% against 90%; a box round the drag or all the points in one
  SAM call did worse). Shift-click (or the Cut out mode) is an exclude point for the part being
  colored; a drag never cuts. Fill - / + step the last
  click's mask through a ladder: SAM's three masks for the click, grown in 6-pixel steps (by a
  round disc, so a thin stem grows into a rounded band, not a square block), kept
  where the area changes by 6% or more, starting at SAM's small mask (the mockup's rule). One
  change from the mockup: only the small mask is also shrunk. A shrunk whole-mushroom mask
  loses its thin stem and leaves a blob of cap, so a stem click stepped up to a bar across the
  cap in the first local run. Undo, Hide all colors, Vision's guess shown / hidden, Skip, "Vision's guess
  is right" and Done.
- **Saving.** Each photo's clicks per person, in the shape of `data/sae-parts*/gold/marks.json`
  (`clicks`, `views`, `done`, `note`, `accepted`, `photo_key`), and each part's mask as a PNG.
- **Check photos.** Steve's 180 marked photos (`sae-parts`, `sae-parts2`, `sae-parts3`
  `gold/marks.json`) are the known answers. About 1 photo in 10 served is a check photo from
  the set being colored; it looks like any other photo. After Done the page shows the
  person's colors beside the expert's and, for each part, Matched, Partly or Missed. The
  check score (matched parts, Partly counting half) is kept per person; at 90% or more their
  colors count fully (weight 1), below that their weight is the score. The weight is stored
  with every saved coloring so a later training run can use it.
- **Which photos.** Only photos cleared for training: the v1 release's `public_trainable = 1`
  on a `train` record, and in `manifest.sqlite` a Creative Commons licence (iNat) or
  `ok_for_export = 1` (MO), whose owner has not declined or withdrawn (checked again each time
  a photo is served). Never a v1 val record (the release's `split = 'val'`) and never a record
  in the v1-test release. The gilled set comes first: the 300 photos of `data/sae-parts` that
  have DINOv3 patch features (`feats32.npz`), 60 of them Steve's check photos.
- **Queues.** "Your own observations" (photos in the set whose iNat or MO owner is one of the
  person's linked accounts, read from mycomap.org as Your collections does), then "Photos
  Vision is least sure about" (lowest mean confidence over the patches it calls fungus).

## Where the guess comes from

The part head `data/sae-parts/head_nogrid_strict-hymenium-stem/model.pt` (the 12/18 retrain,
stem and hymenium strict) on each photo's DINOv3 patch features. `mv color-parts build` runs it
once, on CPU, over `feats32.npz` and writes the set's pool file: photo keys, grids, the head's
label and confidence for every patch, and the model's file and sha256. The server only reads
that file. Running DINOv3 on photos that have no features yet (a contributor's new
observations) is a later step; it belongs on the GPU worker with the other embeddings.

## Where SAM runs

In the Vision API process, **on CPU only**: `facebook/sam-vit-base` through transformers, the
same model and click-to-mask logic as `mark_parts.py`'s `part_mask` (an include click keeps one
of SAM's three masks by size; with exclude points SAM gets every exclude point with each
include point and returns one mask).

- Loaded on the first mask request, never at startup, and never moved to the GPU (the device
  is fixed to `cpu`; a test holds it).
- The first click on a photo computes SAM's image embedding: a few seconds on CPU. The page
  asks for it (`/warm`) as soon as the photo loads, so it is usually ready before the first
  click. Every later click on that photo reuses the cached embedding and takes a fraction of a
  second. Embeddings are kept for the last 8 photos.
- One SAM job at a time (a lock), so coloring cannot crowd out identification.
- Unloaded after 10 minutes without a request (model and embeddings dropped).
- Needs the `parts` extra (`transformers==5.24.1`: the newest that takes the box's
  huggingface_hub 2.0.0 as it is; 4.57.1 would take it back to 0.36.2 under open_clip. Real SAM
  gave the same masks on both over 12 of Steve's gold photos). Without it the
  mask routes answer 503 and the page says SAM is not installed here. `provision.sh` installs
  it and downloads `facebook/sam-vit-base` into the box's `HF_HOME` (the box runs with
  `HF_HUB_OFFLINE=1`, so SAM must be there before the first click).

## How the tab is gated to staff

- The tab and every `/api/color-parts/` route are for mycomap.org Contributors, Lab
  Contributors, Project Leaders and admins: Human Feedback's own role rule
  (`feedback_api.viewer`, `.org`'s staff or admin flag, or `MV_FEEDBACK_ADMINS`). Signed out:
  401. Any other account: 403.
- `/api/feedback/me` says `color_parts: true` only to staff on a server where the tab is on;
  the page shows the tab only then.
- The whole feature is off unless `MV_COLOR_PARTS=1` and a pool file is present. Off, the
  routes answer 404 and the tab is not shown.
- The photo route serves only photos in a pool, to staff, `Cache-Control: private, no-store`.

## New files and tables

Files (under `MV_COLOR_PARTS_DIR`, default `<manifest folder>/color-parts/`):

- `pool-<set>.npz`: the set's photos and Vision's guess (built by `mv color-parts build`).
- `answers.json`: Steve's 180 marked photos, by set, copied from the gold `marks.json` files
  (built by the same command).

Tables, in `color-parts.sqlite` beside `human-feedback.sqlite` (`<release root>/state/` on the
box, so they survive releases; `MV_COLOR_PARTS_STORE` names another file for a local run):

- `colorings (user_id, photo_key, set_code, status, entry, check_photo, weight, missed_parts,
  created_at, updated_at)`: one row per person and photo. `status` is `done`, `accepted` or
  `skipped`; `entry` is the marks.json entry.
- `coloring_masks (user_id, photo_key, part, width, height, png)`: each part's mask.
- `check_results (user_id, photo_key, matched, total, rows, created_at)`: a check photo's
  grade, part by part.
- `answer_masks (photo_key, part, width, height, png)`: the expert's masks, made from Steve's
  clicks by the same SAM logic the first time a check photo is graded, then kept.

`mv color-parts export` writes every person's colorings as marks.json files, one per person,
for the next part-head training run.

## Code

- `src/mycomap_vision/color_parts.py`: sets, parts, click format, the mask ladder, grading,
  the check score, the pool and answers files, and the store.
- `src/mycomap_vision/color_parts_sam.py`: SAM on CPU (lazy load, embedding cache, idle unload).
- `src/mycomap_vision/color_parts_api.py`: the routes, registered by `api.create_app`.
- `web/src/pages/ColorParts.tsx`, `web/src/lib/colorParts.ts`: the tab.
- Tests: `tests/test_color_parts.py` (ladder, grading, score, store, pool filters),
  `tests/test_color_parts_api.py` (routes and the staff gate over the real app, SAM faked),
  `tests/test_color_parts_sam.py` (CPU only, idle unload), `web/src/lib/colorParts.test.ts`.

## Not in this version

Levels, streaks, the round report and retrain-on-fill, two people per photo, part buttons by
group (drafted, not decided), the free-sequencing reward (on hold), a phone layout, and live
guesses for photos without features.
