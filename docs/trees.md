# Tree identification

`POST /api/trees/identify` names a tree from photos of its bark or leaves, for the photo
page of treebarkid.com. It is off unless `MV_TREES=1`.

There is no tree model and nothing was trained for it. BioCLIP 2.5 can compare a photo with
any written name, so a photo is compared with the names on two lists: trees, and everything
else. The fungus model in use is a fine-tune of BioCLIP 2.5 that can still give the original
model's numbers for a photo, so no second model is loaded and no fungus answer can change.

## The lists

Both are in `src/mycomap_vision/tree_list/`.

`trees.json` holds 1,107 trees that grow or are planted in the United States (without Hawaii)
and Canada: the species of Little's *Atlas of United States Trees* that are recorded there
(a few shrubs, cacti and agaves of the atlas are left to the other list), and the planted and
naturalized trees people photograph most.

- `name` and `common` are iNaturalist's accepted name and English common name.
- `known_as` is an older scientific name, for a tree renamed since the model was trained.
- `group` is the oak group (red, white, live), used when two oaks can't be told apart.
- `records` and `planted` count iNaturalist observations of wild and planted trees per state
  and province, as of December 2026. They hold no places within a state and no observers.

`others.tsv` holds 37,170 more species: every plant, fungus and animal with 50 or more
research-grade observations in the two countries, the plants most photographed in gardens, and
the pets, farm animals and zoo animals people photograph most. They are what a photo is called
when it is not of a tree. `records` is their count of observations in both countries together.

`trees.npz` holds the vectors made from the names, the other names' at a quarter of their
dimensions and one byte each (9 MB instead of 75, with the same answers on the test photos).
After editing a list run `mv trees build` (it needs the base model's weights, text half
included, and a GPU: about seven minutes). A list that no longer matches its vectors is
refused at startup; the fungus site still starts.

## The answer

1. **Scores.** Each photo is scored against every name on both lists. Trees come first: what
   is not a tree is marked down, and more so when it is rarely recorded, because whoever asks
   is looking at a tree and bark carries lichens and moss.
2. **What is pictured.** A photo of a person or a thing is left out. So is a photo of a fungus
   or an animal beside a photo of a plant. The scores of the photos that are left are averaged
   into one answer. `photos[].shows` and `photos[].best` are what each photo says by itself.
3. **Place.** If the caller gives a state or province, each tree's records there are set
   against those of the commonest tree there: ten times the records is worth 2.8 times the
   chance, and a planted tree's record counts a fifth of a wild one's. The most it takes off
   is down to 1/55 of the chance, so no tree is ruled out: people plant trees.
4. **How far the photos reach.** For a tree, the species at a chance of 0.6 or more; else its
   oak group or genus when those together reach 0.8; else no name. The five closest trees are
   listed either way.
5. **Not a tree.** When the trees together have less than half the chance, `answer.why` is
   `not_a_tree` and `answer.looks_like` says what it is, as far as the photos reach: a
   species, a genus, a family, or only its kind (`plant`, `fungus`, `animal`, `other`).
   `closest_tree` is the likeliest tree when it still has a chance of 0.05. `nothing_living`
   is for photos of people and things.

## How often it is right

Settings were chosen on photos uploaded before April 2026, then checked on later ones: 1,390
photos of bark and 3,331 of leaves, of 32 common trees, each compared with every name on both
lists. Photos are from iNaturalist, research grade.

| Later photos | First answer right | Right tree in the five | Species named for | Right when it names one |
| --- | --- | --- | --- | --- |
| bark, one photo | 81% | 92% | 78% | 93% |
| bark, with the state | 85% | 94% | 84% | 95% |
| leaf, one photo | 88% | 97% | 87% | 95% |
| leaf, with the state | 92% | 98% | 92% | 96% |
| bark and leaf of one tree, with the state (233 trees) | 94% | 99.6% | 91% | 97% |

2% of the bark photos and 1% of the leaf photos were called "not a tree". Comparing with 416
trees and 1,303 other plants instead was right one or two more times in 100.

What is not a tree was checked on photos not used to choose the settings. Of 894 photos of
animals, plants, mosses, lichens and slime moulds on the list, none was called a tree; a
species was named for 86%, and it was the right one for 96% of those. Of 1,200 photos of
fungi, one was called a tree. A leaf with a gall or a mildew is sometimes answered with the
tree it is on. Some of these photos may have been among those the model was trained on.

What these numbers don't say:

- The 32 trees are common ones. Rarer trees, and close relatives among pines, junipers and
  hickories, will do worse. Red oaks are the hardest of the 32.
- The check of the place rule favours it, because all 32 are well recorded where they grow. A
  tree that is rare in its state, or only planted there, needs a clearer photo to be named.
- A shrub on no list, or an animal from elsewhere, is given the closest name on the list.
- Most photos of pets are only called "not a tree": they look as much like a photo of a home
  or a person as like an animal.

## Limits and privacy

Open to anyone without an account, from the pages of the sites in `MV_TREES_ORIGINS`. Up to
three photos a request; `MV_TREES_RATE` requests per address (20 in 10 minutes);
`MV_TREES_DAILY` a day for everyone together (2,000). One tree photo is read at a time, behind
everyone identifying a fungus and ahead of the finds nobody is waiting on (developers' and
mycomap.org's by observation), and is refused with 503 while people keep the model busy.

Nothing is kept: not the photos, not the state, not the answer. A location stored in a photo
is not used.

`GET /api/trees/regions` lists the states and provinces `region` takes.
