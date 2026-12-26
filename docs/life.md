# Names for other living things

`POST /api/v1/identify/life` names anything living from photos: plants, mosses, lichens, slime
moulds, insects, spiders and other animals. It is for the photos API callers have that are not
of fungi. It is off unless `MV_LIFE_DIR` is set.

Like tree identification ([trees.md](trees.md)) there is no model of ours in it and nothing was
trained for it. BioCLIP 2.5 can compare a photo with any written name. The fungus model in use
is a fine-tune of BioCLIP 2.5 that can still give the original model's numbers for a photo, so
no second model is loaded and no fungus answer can change.

## When it runs

Only when it is called. `POST /identify` never runs it. When none of a find's photos show a
fungus, or one looks like a slime mould, that answer carries

```json
"other_life": { "path": "/identify/life", "message": "These photos don't look like a fungus. …" }
```

and the caller decides. The field is `null` for other finds, and absent while the route is off.

- **Who:** the same tokens as the rest of API v1.
- **Counting:** one identification of the monthly allowance, and its photos of the photos a
  minute. The same `client_ref` as a fungus identification within a day is not counted again.
- **Queue:** one photo at a time, behind everyone identifying a fungus. An app token and
  mycomap.org's key rank with treebarkid.com's visitors, a developer's token with the finds
  nobody is waiting on ([capacity.md](capacity.md)).
- **Kept:** nothing but the count. Vision doesn't store or log the photos, state or answer.
  mycomap.org logs iNaturalist's answer, as it does for fungi.

## Request

| Field | |
| --- | --- |
| `photos` | 1 to 5 photos of one thing |
| `region` | optional: two-letter code of a US state or Canadian province. Coordinates are not read |
| `client_ref` | optional: the caller's id for the find, up to 64 characters |
| `second_opinion` | optional: `false` to leave iNaturalist out |
| `chances` | optional: `true` to get each name's `chance` ([below](#percentages-only-when-asked-for)) |

Refusals: 400 `too_many_photos`, 400 `bad_request` (unknown `region`, long `client_ref`), 413,
415, 429 and 503 as on `/identify`, and 503 `not_served` when no served model is on BioCLIP 2.5.

## Answer

- `likely_genus`: the likeliest genus, always given; `sure` says whether the photos support it.
- `summary`: the answer in a sentence, the genus first.
- `answer`: the finest rank the photos support, as `{rank, name, common_name, inat_taxon_id,
  kind}`, or `null` with a `message`.
- `suggestions`: up to five species, likeliest first. `recorded_there` says whether iNaturalist
  has 10 or more records of it in the `region`; `null` without one.
- `hint`: set when it looks like a fungus, and sends the caller to `/identify`.
- `model`: named "General names of life", never MycoMap Vision.

## iNaturalist's second opinion

Up to three of the photos also go to mycomap.org, which asks iNaturalist's computer vision with
the linked account of the member whose token it is (for a developer token, its owner), as under the fungus answers
([api.md](api.md) §3.3; mycomap.org's docs/inat-suggestions.md). `second_opinion.names`
holds only what iNaturalist is confident of and the answer doesn't give, by the fungus answers'
own rules: a species or genus at 70 or more, at most three. It is empty when iNaturalist agrees
or isn't sure; `agrees_on` (`species`, `genus` or `null`) tells those apart. Neither changes
`answer`.

- It runs while Vision reads the photos. A finished answer waits for it 4 seconds at most.
- No place goes with the photos, not the state either.
- `null` when nobody was asked: suggestions off (`MV_INAT_SUGGESTIONS`), `second_opinion=false`,
  an app token that doesn't name its member (`uid`), or mycomap.org's own server key.
- A developer token sends its id, and mycomap.org looks up the owner; Vision never learns who
  that is. The photos go to iNaturalist under that account, so tell the people whose photos you
  send, or send `second_opinion=false`.
- A developer token gets at most 300 photos a day asked (mycomap.org's
  `INAT_SUGGESTIONS_KEY_DAILY_CAP`). Past it the status is `unavailable`, and everything else
  in the answer is the same.
- Each photo is a call of mycomap.org's daily iNaturalist budget (3,000, shared with the
  suggestions for fungi). Past it the status is `unavailable`.

## Percentages only when asked for

No chance is stated unless the request says `chances=true`. Then `answer`, `likely_genus` and each
of the `suggestions` has a `chance` from 0 to 1; a genus's is the sum of its species. They are not
calibrated. With a state they were too high when measured: 75% stated, 69% right.

A fungus has no `chance`, also when asked for: the field is absent from an `answer` or suggestion
whose `kind` is `fungus` and from a `likely_genus` of fungi. `/identify` states its own for them.
Lichens are a kind of their own here and have one.

mycomap.org asks for them so the app's Ecology form can show them (Steve, 2026-12-26).

## How finely it names

Each kind of life has its own bar at each rank, and a finest rank it may be named to. Both were
set so that a species named is right about 9 times in 10 and a higher rank 95 times in 100.

| Kind | Finest rank |
| --- | --- |
| trees (the list in trees.md), mosses and liverworts, most insects, spiders, other animals | species |
| other plants, lichens, ants, fungi | genus |
| slime moulds, bees and wasps | family |
| other life (algae, bacteria …) | order |

## How often it is right

Measured 2026-12-16 on iNaturalist photos from the United States and Canada, with this list
(method: [ecology-names-test.md](ecology-names-test.md); code: `tools/ecology_names`):

| | First name right | Right one in the five | First name right, with the state |
| --- | --- | --- | --- |
| trees | 80% | 93% | 84% |
| other plants | 75% | 92% | 78% |
| mosses and liverworts | 65% | 86% | 73% |
| lichens | 57% | 82% | 65% |
| slime moulds | 62% | 86% | 64% |
| insects | 68% | 86% | 77% |
| spiders | 60% | 83% | 72% |
| other animals | 66% | 86% | 73% |

The likely genus was right for 87 of 100 of 1,500 photos kept for choosing the settings, 89 with
the state; where it was marked `sure`, for 98. Where it was not, for about 70.

What these numbers don't say:

- The list holds only species recorded in the United States or Canada. A photo from elsewhere
  gets the closest name on it, and can be confidently wrong.
- Nothing checks that a photo shows something living. A car is given names too.
- Some of the photos may have been among those the model was trained on.

## The list

128,903 species, with BioCLIP 2.5's own vectors for their names: 268 MB on disk, read as needed.
It is made from the measurement's files and is not in this repo or in a release:

```bash
mv life build OUT --measured data/ecology-names    # --list full: every name, 1.7 GB
mv life show OUT
```

`MV_LIFE_DIR=OUT` then turns the route on at the next restart. The folder holds names and counts
of records by state: no photo, person or place. A folder of another format is refused at
startup, with a line in the log, and the fungus site still starts.

## On the website

With `MV_SITE_LIFE=1` as well (site_life.py; Steve, 2026-12-17), the website's own Identify
answers finds that aren't fungi from the same list. Off, the page is as before. The developer
API is unchanged either way: `POST /api/v1/identify` keeps pointing to `/identify/life`.

- **When:** a find where no photo shows a fungus, or one looks like a slime mould, gets
  `other_life` (`answer`, `likely_genus`, `suggestions`, `summary`, `region`), shown under the
  amber notice as "Not a fungus? Likely genus". Signed-out visitors see it too.
- **Unsure finds (Steve, 2026-12-20):** a find the gate is unsure of gets it too, between the
- **No record-firsts panel on such a find (Steve, 2026-12-21).** Where the general names call an unsure find something other than a fungus, the panel under the answer (which number record the top look-alike would be, the runner-up, the collection recommendation) is left out: every line of it is about a fungus the photos don't show (`findContextShown`).
  "Not sure this is a fungus" notice and MycoMap's look-alikes (still without a chance), unless
  the general names themselves read it as a fungus (`site_life.life_kind`): then the look-alikes
  are the answer. iNaturalist's suggestions on such a find are still compared with MycoMap's
  answer, and the next steps stay "check it's a fungus" ones.
- **Ecology note:** in a fungus find, a photo left out as no fungus, or tagged a habitat photo,
  gets `ecology` when the list is sure of its genus and the genus isn't a fungus ("Photo 3 looks
  like Fagus (beeches), likely American beech"). Notes on what a fungus grows on, read from the
  mushroom photo itself, were measured and set aside (Steve, 2026-12-18).
- **No second model run:** v2's own pass already gives each photo's BioCLIP 2.5 vector, so
  only the comparison with the list is added (`life_ms` in the timing): about 0.1 s a find
  on a PC, run after the model's queue so nobody waits behind it. v1 answers, and shared
  links kept from v1, get nothing.
- **Failure:** any error leaves the fungus answer as it is, with `[site-life] not added` in the
  log.
- **State or province:** names are re-ranked by the place given only if the folder holds
  `places.npz`, a grid of 0.02° cells (~2 km), read once when the service starts (the step is
  read from the file). Since 2026-12-20 it is built from boundary files: each cell takes the
  state or province whose county (US) or census division (Canada) holds the cell's centre, and
  water and edge cells then take their nearest state within 1° (50 cells). Codes outside the
  list's states and provinces (PR, VI, GU, AS, MP) are skipped.

  ```bash
  mv life places OUT --boundaries us_counties_2023.json.gz ca_census_divisions_2021.json.gz
  # writes OUT/places.npz, about 120 KB, in about 10 s
  ```

  The files are GeoJSON-like JSON, gzipped or not, whose features carry a postal `stateCode`
  (at the top or in `properties`) and a Polygon or MultiPolygon in WGS84; a top-level `source`
  line is kept. They are not in this repo: they are the simplified copies mycomap.org's API
  server bundles, made from
  - US Census Bureau cartographic boundary file `cb_2023_us_county_5m` (public domain);
  - Statistics Canada 2021 Census boundary file `lcd_000b21a_e`, census divisions. Contains
    information licensed under the Open Government Licence – Canada.

  Any copy in that shape will do. The grid keeps each file's name, sha256 and source line in
  its `sources`, so a `places.npz` says what it came from; it is derived from them, and anything
  showing or handing it on carries the StatCan attribution above.

  Checks: 24 border cities right (Dover and Bethany Beach DE, Windsor ON / Detroit, Texarkana,
  Bristol VA, Lake Tahoe NV, Point Roberts WA, Ottawa / Gatineau, Ocean City MD, ...), and it
  agrees with 99.83% of 170,987 reference records' stated states (the rest look like record
  errors: DC at Washington State coordinates, NE at Missouri points).

  The older grid, 0.05° cells holding the state most reference records in the cell name, spread
  up to 80 cells, is kept only as a fallback (`mv life places OUT --from-records`). It is wrong
  wherever a state has few records: with 12 Delaware records, New Jersey's records across the
  bay claimed most of Delaware (Dover and Bethany Beach read NJ); 16 of the 24 checks right.
