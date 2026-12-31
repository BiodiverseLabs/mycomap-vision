# A GPU outside the server

Turning a photo into a vector takes the server seconds of CPU per model; everything after it takes
well under a second. With this on, a trusted person's computer with a GPU does that one step. The
search, the names, the logs and all the data stay on the server.

**The other checks read the worker's vectors too.** The not-a-fungus check, the photo-type tags
(micrographs, labels) and the names of other life run on the server, but on the vectors. With a
wrong vector they can be wrong as well: a mushroom called "not a fungus", or a photo left out.

Code: `homegpu.py` (the server's side), `homegpu_api.py` (its two calls), `homeworker.py` (the
worker). Tests: `tests/test_homegpu.py`.

## One trip per find

All of a find's photos, with every pass they will need (each model's and the not-a-fungus
check's), go to the worker in one request before the first is read, each different square once, in
lossless WebP. Finds that go a photo at a time so that a person can go in between take one trip a
photo. The worker unpacks each square, makes sure it is exactly the one that was sent, and runs
each photo alone, so a photo gets the same vector whatever it came with. The not-a-fungus pass goes
along even where the quick check (`MV_GATE_SCREEN`) may do without it: it costs the GPU some 20 ms,
a trip of its own far more. More than 4 MB goes as several requests at once. An older worker still
gets one pass at a time, and a newer worker still serves an older site.

## What the other computer sees

Only the square the model looks at, 336 × 336 pixels, and which model to run. Not the file or its
EXIF, the place, the date, the observation, or who asked. It is still somebody's photo, uploaded
to this site, and it is shown to a computer the site doesn't run: decide whether that needs saying
on the site before turning this on. The worker writes no photo to disk.

## When something goes wrong

An identification never waits long for the worker and never fails because of it.

| What happens | What the server does |
| --- | --- |
| no worker connected | computes here at once |
| no answer in 1.5 s + 0.5 s a photo (2 s for one, 4 s for five), or a wrong-shaped one | computes the whole find here, and leaves the worker alone for 60 s |
| the worker's model file differs (sha256) | gives it no work |
| its vector differs from the server's own (cosine under 0.999) | uses its own, and locks the worker's key out |

The first answer for each model and kind of pass, and after that one in `MV_GPU_WORKER_CHECK` on
average, picked at random, is computed on both sides; the server's own is used. The worker isn't
told which. Between checks its answers are trusted, so give the key only to someone you would
trust with the names on the site. Reference vectors (the nightly update) are always computed on
the server.

### Locked out

A worker that fails a check gets no more work, whatever restarts, until a person decides. Its
requests for work already open end there too. Use one
key per computer: the key is what is locked out.

    mv gpu-worker            # is it locked out, why, and how many of its answers were used since
                             # a check last passed
    mv gpu-worker allow      # let it back in, without a restart; its owner starts it again

The record names the session that failed (the worker prints its session when it starts), when a
check of that session last passed, and how many answers were used since any check passed, in all
and for each session. An answer here is one pass over one photo. A worker that fails its first
check has none of its own: the others came from an earlier session with the same key. Whatever
else a failing worker sent for the same find is thrown away.

The answers used before the lockout are the ones with `worker_photos` above 0 since
`last_check_passed`. Changing the key also lets a worker in, with the new key only.

## Which answers used it

`worker_photos` is how many of an answer's photos were read with a worker's vectors, for the
answer itself or for its not-a-fungus check. 0: the server made them all. Empty: not known (from
before this was kept). It is in:

- the identification log (`identify_log`), for new answers and for kept ones served again;
- the early answers (`early_answers`), which are scored against the DNA later;
- the kept observation answers, so that serving one again logs what made it.

It stays with a photo that was sent ahead or added in the app's session, and is never in an answer
anyone is given. A photo whose worker vector was only compared with the server's own counts as the
server's, because the server's own was used.

## When many people ask at once

The queue lets in only what the server alone could finish in time, worker or not, so there is no
pile of work left behind when a worker goes away. A worker makes each answer faster; it does not
make the line longer. `embed_seconds_per_photo` in `/api/health` is therefore the server's own
time, while the daily speed chart shows what the photos really took.

## Turning it on

On the server, make a key and point `MV_GPU_WORKER_KEY_FILE` at it, then restart:

    python3 -c "import secrets; print(secrets.token_urlsafe(32))"

The file must be readable by the site's user only. Give the key to the worker's owner privately.

On the GPU computer: this repository, PyTorch with CUDA, the fine-tuned models' `.pt` and `.json`
in `data/models/`, and their public base models from Hugging Face. Then:

    python -m mycomap_vision.homeworker --url https://vision.mycomap.org --key-file KEY \
        --models <v2's name>,<v1's name>

v2 needs v1 as well: its not-a-fungus check is read from v1's model. The worker opens no port; it
asks the server for work and holds the request open. Stop it with Ctrl-C at any time.

`/api/health`, asked with mycomap.org's server key, has a `gpu_worker` block: how many answers came
from a worker, how many were computed here, checked or failed, whether it is locked out, and the
last error. It also has, and the log says as they happen:

- `checks_passed`: how close each of the last 50 passed checks came (`cosine`, 1 is the same
  vector) and the lowest since the start. A worker drifting toward 0.999 shows here first.
- `answers_used_since_a_check`, for each session.
- `trips`: the last five, and the medians by number of photos. `prepare_ms` and `pack_ms` are the
  server's work before sending, `waiting_ms` until a worker took it, `worker_ms` what the worker
  says it spent, and `internet_ms` the rest of the round trip. What is left of an answer's time is
  the server's: the search, and any spot check.

None of it is in a public answer.

To turn it off, unset the setting and restart. To shut a worker out, change the key and restart.
