# Ecology name test: method

How well does stock BioCLIP 2.5 name any kind of life when a photo is compared with a very long
list of names? This note is the method. The headline figures are in [life.md](life.md) ("How
often it is right"); the full tables are not in this repo. The code is `tools/ecology_names/`, its rules are held by
`tests/test_ecology_names.py`, and everything downloaded or made is under
`data/ecology-names/` (git-ignored; `ECOLOGY_NAMES_DIR` moves it).

It is a measurement. Nothing here is served, and no model was trained.

## The list

- Names and vectors: Hugging Face `imageomics/TreeOfLife-200M` at revision `5f2dc493`,
  `embeddings/txt_emb_bioclip-2.5-vith14.{json,npy}`: 794,878 names, (1024, names) float32,
  3.26 GB, CC0 (dataset card). Read with `allow_pickle=False`. The model is MIT.
- The vectors match our copy of the model: 200 names made again agree to cosine 1.00000
  (`check_vectors.py`). The publishers use ONE phrase, "an image of <seven ranks> with common
  name <name>.", not the usual 80 ImageNet phrases; with the 80 the same names agree only to 0.97.
- `map_names.py` puts every name on an iNaturalist taxon (Open Data `taxa.csv.gz`, 27 Nov 2026):
  same name in the same kingdom; an inactive name by iNaturalist's own current synonym; a spelling
  variant when exactly one species of the genus fits. A same name in another kingdom counts only
  when a family, order or class is shared, otherwise it is a homonym. A name iNaturalist lacks
  can't be an answer, but its chance counts for the genus or family it belongs to.
- The published list leaves out every name with a blank rank at its source, which removes nearly
  all reptiles and bony fish. `add_names.py` adds every species iNaturalist has recorded in the
  US and Canada that the list lacks, in the publishers' phrase.

## The photos

- Research-grade, openly licensed iNaturalist photos from the US and Canada, 500 px, one photo
  per observation, at most one per observer per species and 20 per observer (`sample.py`).
- Up to 300 species per group, a third each common (over 2,000 observations), middling (200 to
  2,000) and rare; a group short of one stratum is filled from the others. Six insect orders are
  topped up to 100 species; the extra species count only in the orders' own rows.
- Settings photos were uploaded May to July 2026, reported ones 1 August to 15 December. No
  observer and no observation is in both.
- Training overlap: the model's weights were published on 10 February 2026, so no photo uploaded
  after that can be in its training data. The cut-off doesn't rule out a picture posted elsewhere
  earlier, nor that the model has seen the same species, places and photographers.
- Lichens are the class Lecanoromycetes: iNaturalist has no group for lichens, and a few lichens
  belong elsewhere. "Trees" are the 416 of `tree_list/trees.json`.
- Kept: ids, licence, upload date, state or province. Coordinates were never asked for.

## The answer

1. Names of one species count once, at their best score. Chances are a softmax over the whole
   list and are summed up the tree of names (`rollup.py`).
2. Place, when used: a species loses chance by the log of its records in the state beside the
   most recorded one, down to a floor; none is ruled out. The counts (`place_counts.py`) come from
   the Open Data file of 27 September 2026, without anything observed from 1 April 2026 on, so no
   test photo is in its own evidence.
3. The answer is the finest rank whose chance reaches the bar for the kind of life it names.
4. Temperature, place rule and bars are chosen by `tune.py` on the settings photos alone. A bar is
   the lowest at which those answers were right as often as the target asks with one standard
   error to spare; a rank that can't reach it is switched off for that kind.

`report.py` gives 95% intervals by resampling species. The recommended rank was fixed before any
reported photo was scored: the finest rank that met its target and that at least 20% of the
group's photos reached, there or finer.

## The fungus model beside it

`sample_fungal.py` and `fungal_compare.py` run the served fungus model's local weights and stock
BioCLIP 2.5 on the same lichen and slime mold photos. Left out, with counts: any observation in
the sealed v1-test (matched on record id alone; nothing else of it is read), any record the model
holds or was trained on, cross-posted twins, and any picture within 4 dHash bits of a reference
photo. All were uploaded on or after 15 October 2026, after the sealed ood-v1 set was built.

## Rules for these photos (Vision Coordinator, 2026-12-16)

- The fungus model, the fungus check and the quick check are never run on a main-test photo
  uploaded before 15 October 2026.
- Nothing from this test (photos, vectors, scores, bars) trains, tunes or chooses the fungus
  check or the quick check. An Ecology feature that used the fungus check needs its own test.
- v1-test records were dropped from the main test by id. Overlap with ood-v1 was possible and
  was not checked: the set is sealed, nobody opened it, and only stock BioCLIP 2.5 saw these
  photos, so a chance overlap tells nothing about the fungus check.

## What to keep

`data/ecology-names/`: `tol200m/` (the 3.3 GB download), `photos/` and `fungal/` can be deleted
once nobody needs a re-run; `work/vectors.f16.npy` (1.6 GB) is the whole list with our added
names, ready for use. Everything else is small. `fungal/manifest.sqlite` is a private copy.

## Running it

```
PY=data/ecology-names/venv/Scripts/python     # polars, shapely, pyshp, httpx
$PY frames.py; $PY place_counts.py; $PY map_names.py; $PY sample.py; $PY fetch_photos.py
# with the repo's own venv and PYTHONPATH=src; each waits until the GPU and the laptop are free
python add_names.py; python embed_photos.py bioclip-2.5-336; python tune.py --gpu
python score_all.py; python report.py; python look.py; python sample_fungal.py OUT.json; python fungal_compare.py OUT.json OUTDIR
python time_cpu.py THREADS --tower
```
