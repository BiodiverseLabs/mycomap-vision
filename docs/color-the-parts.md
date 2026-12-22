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
- **Photo sets.** Four, picked in the "Photo sets" card: gilled (`sae-parts`), boletes and
  polypores (`sae-parts2`), crusts, teeth and corals (`sae-parts3`), and cups, morels,
  puffballs, jelly and more (`sae-parts4`, Steve's set 4: 300 photos with features, none
  marked yet, so no check photos). A set opens where its pool file exists. Sets 2 and 3
  have 300 photos with features each: Steve's 60, and 240 added on 2026-12-22 (24 per
  species, one per record, never another photo of a record he marked).
- **Queues.** "Your own observations" (photos in the set whose iNat or MO owner is one of the
  person's linked accounts, read from mycomap.org as Your collections does), then "Photos
  Vision is least sure about" (lowest mean confidence over the patches it calls fungus).

## Part buttons by group

From Steve's draft "Mushroom parts by group: draft for Vision's part detector" (Claude Docs
`999f4449`, 2026-12-18), with four buttons added on 2026-12-21 (below); its open questions
are still open (also below).

- **15 groups and General**, each with its own buttons plus Not sure: gilled, boletes,
  polypores and brackets, chanterelles, tooth fungi, puffballs, earthballs, earthstars, bird's
  nest fungi, stinkhorns, cup fungi, morels / false morels / *Helvella*, jelly fungi, coral
  fungi, crusts and parchments. General has the parts in use before groups.
- **A button is the group's word for a part.** It is stored as that part: a chanterelle's
  Ridges, a hedgehog's Teeth and a cup's Inner surface are all `other_hymenium`; a polypore's
  Stalk is `stem`; a cup's Outer surface is `cap`. So every mark made so far keeps its
  meaning, and no group has two buttons for one part. The saved entry also keeps `group`, so
  which word was used can always be read back.
- **Four new parts**, codes 13 to 16 (codes never change), with the draft's parents:
  `ostiole` (Pore at the top) and `endoperidium` (Spore sac) under `peridium` (Outer skin),
  `subgleba` (Sterile base) under `stem`, `peridioles` (Eggs) under `gleba` (Spore mass).
- **The group comes from the record's genus** (`group_for_name`): the draft's genus list, plus
  genera of the four photo sets it did not name (Collybia, Laccaria, Lentinellus to gilled;
  Baorangia to boletes; Trametopsis to polypores; Merulius to crusts) and Phylloporus (a bolete
  with gills, the draft's "Watch for") to gilled. A genus not listed, or a name above genus,
  gets General. *Sparassis* and toothed crusts such as *Irpex* stay General until Steve
  answers which group they go in.
- **The person can switch group** ("Buttons for" on the page). Colors on a part the new group
  has no button for come off, with a note saying so. Save refuses a part the photo's group has
  no button for (400).
- **Vision's guess is read within the group** (`fit_to_group`): a part the group has no place
  for reads as its nearest parent the group has, else as fungus. Gills on a morel show as
  spore surface (which kind unsure); a cap on a puffball as fungus (part unsure). This is the
  page's reading of the head's answer; the head itself is not yet trained to choose only
  among a group's parts.
- **Check results** name parts by the group's buttons, and a tip for a part the group calls by
  its own word is that button's "What to color" (a cup's cap gets "The outside of the cup.",
  not the gilled tip about stopping where the gills begin).

**Buttons added after the draft (Steve, 2026-12-21).** 16 of his check photos in sets 2 and 3
use a part the draft gave their group no button for, so nobody could have matched it:

| Group | Button | Stored as | His marks |
|---|---|---|---|
| Boletes | Cut open | `section` | 1 sliced *Baorangia* |
| Polypores | Maze or teeth | `other_hymenium` | *Daedaleopsis*, *Trichaptum*, *Trametopsis*, *Bjerkandera*, one *Ganoderma* |
| Polypores | Attachment | `base` | *Bjerkandera*, *Trametopsis* |
| Corals | Rooting base | `base` | *Clavulina*, *Ramaria* |

- **Either will do** (`PartGroup.either`). Pores split into teeth (*Trichaptum*) or a maze
  (*Daedaleopsis*), and his marks name such undersides both ways, two photos with both. So on a
  polypore's check photo Pore surface and Maze or teeth are graded as one part, met by either
  button; likewise a coral's Trunk and Rooting base. What the person chose is what is saved.
- **A check photo never asks for a part its own group has no button for** (one *Lentinellus*
  whose gills are marked Other spore surface). The photo's genus decides, not the buttons a
  person switched to. With nothing left to ask, it is saved as an ordinary photo.
- **A photo finished with nothing marked is not a check photo** (two in set 2, "need more
  context").

Open in the draft: whether the spore surfaces and the sterile faces get numbers of their own,
where Sterile base sits, how many marks a group needs before its finer parts train alone,
*Sparassis* and toothed crusts, Ring and Base on every gilled photo or only some genera, and
missing groups (truffles, lichens, slime molds, rusts).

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

## Retrain and round report

Nothing here runs on the server or switches the site's detector by itself.

1. **Copy the colorings to the work PC** (reads the live database, so Steve's OK first):
   `mv color-parts copy-store <data>/color-parts/round-1.sqlite`. Over SSH it opens the live file
   read-only, prints it as SQL and writes nothing there; a cut-short copy is dropped. The copy
   holds people's account ids: it stays under `data/`, never committed.
2. **Retrain and score:** `mv color-parts retrain --data <data> --store <copy> --round 1`. CPU
   only, no SAM (the masks people saved are used), a few minutes. Writes `model.pt` and
   `report.json` to `<data>/color-parts/rounds-work/<set>-<n>/` and refuses to write over either.
   For a later round, `--since` is the last report's `until`. On this Windows laptop don't set
   `CUDA_VISIBLE_DEVICES=-1`: torch then crashes at random; the command never uses the GPU anyway.
3. **Show the report:** copy `report.json` to the server as
   `<MV_COLOR_PARTS_DIR>/rounds/<set>-<n>.json`. The tab reads it without a restart, and the bar
   starts on the next round, counting colorings first saved after the report's `until`.
4. **Use the new detector**, on Steve's yes only: `mv color-parts build --model <new model.pt>`
   for each open set, then copy the pools. The report then says it is in use (same sha256).

**Trained on:** Steve's first 20 marked photos of each set (what the current detector learned
from) and the round's colorings. Never a coloring of a check photo, another photo of a check
observation, a photo not cleared for training when the command runs (`cleared`: never v1 val or
v1-test), or anything from the observations held back.

**Strict parts:** hymenium, stem, peridium and gleba are buttons with finer parts under them, so
each is met in training only by itself. That is what stopped the detector calling stems bases.

**How a person's colors count** (check score over all their check photos): 90% or more, fully;
50 to 90%, the score; under 50%, not at all; under 3 checked parts, half. "Vision's guess is
right" with nothing colored counts half of that, and only if this same detector made the guess.

**A square nobody colored** is background only where Vision said background too. Otherwise it is
left out: a person marking rings may not have colored the cap.

**Two people on one photo**, square by square: a coarser name backs a finer one (spore surface
backs gills). Otherwise the heavier side wins and counts by how much it wins by; an even split is
left out. Not coloring a square is never a vote.

**Scored on** photos neither detector trained on: Steve's other 40 marked photos of the set and 1
observation in 5 of the round (a fixed hash of the observation, so all its photos go together
and it stays held back in later rounds). Only colors a person with full weight made themselves
are scored against. Per part: the share of marked spots (clicks and drag points) named right,
and of the squares Vision calls the part, the share that are; without the second, a detector
calling every stem "base" looks good on bases.

**Too few to tell:** under 8 photos or 15 spots. Otherwise Better or Worse only when the 95%
range of the change, over photos drawn again, stays on one side of zero.

**Five-way check:** about 50 photos leave about 10 held back, too few for rings and bases. So
four more detectors are trained the same way, each without a different fifth, and every usable
photo of the round is scored by the one that never saw it. It tests the recipe, not the exact
file, so it has its own line.

**The report page** ("Round report" on the round bar, `/feedback?tab=parts&report=1`) shows
those figures, held-back round photos before and after (the best change, then the worst; check
photos are never pictured, which would give them away), what the viewer fixed (nobody else's
name or numbers), and the next part to color. With no finished round it says so. `--test` puts
a "Test data" banner on it.

## Code

- `src/mycomap_vision/color_parts.py`: sets, parts, groups and their buttons, click format, the mask ladder, grading,
  the check score, the pool and answers files, and the store.
- `src/mycomap_vision/color_parts_sam.py`: SAM on CPU (lazy load, embedding cache, idle unload).
- `src/mycomap_vision/color_parts_api.py`: the routes, registered by `api.create_app`.
- `src/mycomap_vision/color_parts_round.py`: copying the colorings, the retrain, scoring and the
  round report's file (`tests/test_color_parts_round.py`).
- `web/src/pages/ColorParts.tsx`, `web/src/lib/colorParts.ts`: the tab;
  `web/src/pages/ColorPartsReport.tsx`: the round report.
- Tests: `tests/test_color_parts.py` (ladder, grading, score, store, pool filters),
  `tests/test_color_parts_api.py` (routes and the staff gate over the real app, SAM faked),
  `tests/test_color_parts_sam.py` (CPU only, idle unload), `web/src/lib/colorParts.test.ts`.

## Not in this version

Levels, streaks, a retrain that starts by itself, asking two people for each photo, a part head
trained to choose only among a group's parts, the free-sequencing reward (on hold), a phone
layout, and live guesses for photos without features.
