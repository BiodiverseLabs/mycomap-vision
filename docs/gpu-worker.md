# A GPU outside the server

Turning a photo into a vector takes the server seconds of CPU per model; everything after it takes
well under a second. With this on, a trusted person's computer with a GPU does that one step. The
search, the not-a-fungus check, the names, the logs and all the data stay on the server.

Code: `homegpu.py` (the server's side), `homegpu_api.py` (its two calls), `homeworker.py` (the
worker). Tests: `tests/test_homegpu.py`.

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
| no answer in 3 s + 0.7 s a photo, or a wrong-shaped one | computes here, and leaves the worker alone for 60 s |
| the worker's model file differs (sha256) | gives it no work |
| its vector differs from the server's own (cosine under 0.999) | uses its own, and gives that worker no more work for that model |

The first answer for each model and kind of pass, and one in `MV_GPU_WORKER_CHECK` after that, is
computed on both sides; the server's own is used. Between two such checks a worker's answers are
trusted, so give the key only to someone you would trust with the names on the site. Reference
vectors (the nightly update) are always computed on the server.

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
from a worker, how many were computed here, checked or failed, and the last error.

To turn it off, unset the setting and restart. To shut a worker out, change the key and restart.
