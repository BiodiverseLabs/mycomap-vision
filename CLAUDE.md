# CLAUDE.md

Instructions for AI coding assistants (Claude Code) working in this repository. Human
contributors: the rules below apply to you too; README.md is the place to start.

MycoMap Vision: a photo identifier for fungi fine-tuned on, and answering from,
DNA-validated MycoMap records (the base model's pretraining is not DNA-checked). See README.md for the pipeline and docs/PLAN.md for the plan.
Deployment-specific notes live in `CLAUDE.local.md` (git-ignored) when present.

## Rules

- **Read-only toward every outside system.** Records are read from a read-only
  SQL route (`MV_ORG_SQL_SSH_HOST`). Never write to mycomap.org, iNat or any
  other outside service from this repo. One exception (Steve, 2026-10-18): a Human
  Feedback decision about a whole name opens a Name Update request on mycomap.org
  (`feedback_org.py`), which changes nothing outside .org until a person with Name
  Update rights there presses Fix; renames come back through .org's name-change log
  into the nightly layer only (`name_changes.py`), never a frozen release.
  A second exception (Steve, 2026-10-25): for a signed-in member with a linked iNat
  account, vision.mycomap.org forwards their photos server to server to mycomap.org's
  `POST /api/vision/inat-suggestions/photos` for iNat's suggestions (`inat_suggest.py`,
  off unless `MV_INAT_SUGGESTIONS`), a website find's place only rounded to 0.1 degree;
  nothing else is written to mycomap.org or iNat.
  A third (Steve, 2026-11-29): a run's page asks mycomap.org's
  `POST /api/vision/find-context` for its context panel (`find_context.py`, off unless
  `MV_FIND_CONTEXT`), sending only the run's place at 0.1 degree, its top two species
  names, the photo count and Vision's own top names, plus the owner's mycomap.org id only
  when the owner is the one looking. It reads; nothing is written.
- **Respect iNat's limits.** API: 1 request/s at most (iNat asks for ≤60/min).
  Media: CC photos from the AWS Open Data bucket; all-rights-reserved photos from
  `static.inaturalist.org` under 5 GB/hour and 24 GB/day (we cap at 4 and 20).
  Only the project owner may change the day cap for a run (`--static-day-gb`);
  the 4 GB hourly cap is never raised.
  Always send `config.USER_AGENT`. Never put a user's email in a header or URL.
- **Keep provenance.** Every photo keeps owner, license, license history and
  hash. All-rights-reserved photos are for training only while permission is
  sought; never publish or redistribute them. Identify results show a photo only
  if it is Creative Commons licensed or its owner granted permission on
  mycomap.org, and leave out the photos of anyone who declined or withdrew
  (`identify.pick_shown` + `permissions.py`; the rule for use is in
  `evaluate.load_records`). New code that shows or uses photos must go through them.
  One narrow exception (Steve, 2026-10-18): Human Feedback reviewers (by the
  mycomap.org site role since 2026-11-20: Contributors, Lab Contributors, Project
  Leaders and admins; any other signed-in account tags only the photos anyone may see)
  may see all-rights-reserved photos on the signed-in Human Feedback review pages, and
  nowhere else. They are served only by the authenticated
  `/api/feedback/photo/` endpoint, which checks the reviewer's access to a queued record
  of the photo, from Vision's own copy or fetched from the photo's source (iNat, MO;
  paced and budgeted, `photo_review.SourceFetcher`), with
  `Cache-Control: private, no-store` and no public URL; never to anonymous visitors,
  API callers, or anyone without access to the item; and never a photo whose owner
  declined or withdrew (or an MO photo marked not for export). The rule lives in
  `photo_review.ReviewPhotos`; it does not extend to public pages, Identify or the API.
- **Keep the data private.** `data/` (photos, manifest, embeddings, contributor
  lists) and the S3 bucket are never committed, published or made public. Trained
  models and embedding indexes count as data until their photo permissions allow
  release.
- **Never expose coordinates.** Records can carry true locations of observations
  that are obscured on iNat (often rare or sensitive species). No API response,
  page, export or model may reveal them.
- **Site runs are kept, under their own link** (Steve, 2026-10-20; `runs.py`). Every
  identification on the site is kept at `/r/<id>`: the answer without anyone's own
  collections, 1024 px photo copies re-encoded without EXIF, the place only to 0.1 degree,
  and who ran it (mycomap.org id and name, never served). Open to anyone with the link,
  never listed or indexed; deleted only by the person who ran it or a mycomap.org admin; no
  expiry. Stored in the bucket's `site-runs/` (the box may Put/Get/Delete there and
  nothing more). API v1 and the app's sessions keep nothing, with one exception (Steve,
  2026-11-08): mycomap.org's server key may ask for a kept observation answer's link
  (`run_link=true` on `GET /api/v1/answers`), for its auto-validation comment on
  iNaturalist. New code that keeps or shows
  a run goes through `runs.py`. A run's link-preview card (`linkcards.py`, for Facebook, X,
  iMessage) carries only its answer and its own photos: never the place, the date, the
  observation or who ran it. An iNat/MO run's card uses only the observation's CC0, CC BY
  or public-domain photos, with each photographer's credit printed on the image. It is made
  when the run is kept, off the request (never while a crawler waits): the photos are read
  from the source once and the card is kept beside the run (`site-runs/<id>/card.jpg`).
- **Every answer is logged, insert-only** (Steve, 2026-10-20; `identifylog.py`, docs/api.md
  §11). One row per answer given or served, on every path, in `state/identify-log.sqlite`,
  for the paper's truth-independence check: when, the path, the observation, fresh or kept,
  versions, who asked, the run link; no photo or answer. Never UPDATE or DELETE it (the
  table refuses); write only through `log_answer` in `api.py`, which queues and never
  raises. New code that answers an identification logs it there. Kept until the paper
  closes.
- **By-observation answers are frozen, insert-only** (Steve, 2026-10-23; `early_answers.py`).
  Every fresh answer about an iNat or MO observation (v1 by-observation, the site's "from a
  link") is kept ten deep in `state/early-answers.sqlite`, never changed or deleted; the first
  per observation and model is scored once the record turns green, only if given before the
  verdict, never on a record validated with Vision's help, and never shown for the sealed test.
  New by-observation paths freeze their answers through `freeze_answer` in `api.py`.
- **Unpublished results stay out of this public repo.** Experiment entries and the paper
  draft live in the private research checkout (`config.RESEARCH_DIR`: `MV_RESEARCH_DIR`, or
  `../mycomap-vision-research`), under `experiments/` and `paper/`; the site shows them to
  signed-in members. `tests/test_public_repo.py` refuses `docs/experiments/` and `docs/paper/`.
- **No secrets in the repo.** Settings come from the environment or the
  git-ignored `.env` (see `.env.example`). No keys, hostnames of private
  services or bucket names in code.
- **Labels are DNA-validated only** ("green in a project" on mycomap.org). No iNat
  or Mushroom Observer community IDs as labels, not even as weak labels, for now.
- **Evaluate honestly.** Test sets are split by time (the newest weeks of green
  records), and results are also reported per observer and per project, because
  weekly batches are lumpy. Never evaluate on a random split.

## Conventions

- Python 3.11+, venv at `.venv`, `pip install -r requirements/dev.txt` then
  `pip install -e . --no-deps`. Web app: `web/`, pnpm.
- Tests next to every change: `.venv/Scripts/python -m pytest -q`. Name tests
  after the rule they protect, and check a new test fails when the guard is broken.
- Windows host: use Git Bash or PowerShell, not WSL.

## Running the tests (notes for agents)

- **The full Python suite is slow:** about 10–15 minutes on a laptop CPU, about 7 minutes
  on CI. Run the files you touched while you work and the full suite once before you
  finish, with a command timeout to match.
- **Run it CPU-only by patching torch, never with `CUDA_VISIBLE_DEVICES=-1`** (that
  segfaults the torch suites, and an empty value doesn't hide the GPU). Use a small
  wrapper, kept outside the repo, that makes torch report no GPU before pytest starts:
  ```python
  # cpu_pytest.py
  import sys, torch
  torch.cuda.is_available = lambda: False
  import pytest
  sys.exit(pytest.main(sys.argv[1:]))
  ```
  Then `PYTHONPATH=src .venv/Scripts/python cpu_pytest.py -q`. CI installs no torch, so
  the torch tests skip there.
- **On Linux, raise the open-file limit first** (`ulimit -n 65536`, as on CI's runners).
  The full suite holds over 2,500 files open at once (SQLite stores the tests leave open),
  so under the common soft limit of 1024 most tests past the first tenth error out.
- **Web tests one file at a time, with a memory cap.** From `web/`:
  `NODE_OPTIONS=--max-old-space-size=4096 node --import tsx --test src/lib/<file>.test.ts`.
  `pnpm test` runs every file in one process; that is fine on CI's own runner, but on a
  shared machine a runaway render test can take all its memory.
- **Tests need no private data and no network.** A test that truly needs a private file
  or service skips with its reason (`pytest.skip(...)`). CI runs on a clean Linux runner
  with `requirements/dev.txt` only, so a test that passes on your laptop because of your
  `data/`, `.env`, torch or the research checkout fails there.
