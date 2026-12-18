"""Paths, groups and the iNaturalist client shared by the ecology name test."""
import json, os, time
from pathlib import Path

# Beside the repo's other data unless told otherwise (a worktree has no data folder of its own).
ROOT = Path(os.environ.get("ECOLOGY_NAMES_DIR")
            or Path(__file__).resolve().parents[2] / "data" / "ecology-names")
WORK = ROOT / "work"
OPEN_DATA = ROOT.parent / "occurrence" / "inat-open-data-2026-09-27"
TREE_LIST = Path(__file__).resolve().parents[2] / "src/mycomap_vision/tree_list/trees.json"

API = "https://api.inaturalist.org"
AGENT = "ecology-name-test/1.0"     # generic on purpose: no person, project or address
US_CA = "1,6712"
LICENCES = "cc0,cc-by,cc-by-nc,cc-by-sa,cc-by-nd,cc-by-nc-sa,cc-by-nc-nd"

# The stock model's weights were published 2026-02-10: no photo uploaded after that is in them.
SETTINGS = ("2026-05-01", "2026-07-31")
REPORTED = ("2026-08-01", "2026-12-15")

PLANTS, ANIMALS, FUNGI, PROTOZOA = 47126, 1, 47170, 47686
TRACHEOPHYTA, BRYOPHYTA, MARCHANTIOPHYTA, HORNWORTS = 211194, 311249, 64615, 56327
INSECTS, SPIDERS, SLIME, LECANOROMYCETES = 47158, 47118, 47685, 54743
ORDERS = {"beetles": 47208, "flies": 47822, "ants": 47336, "bees and wasps": 47201,
          "butterflies and moths": 47157, "true bugs": 47744}


def regions():
    return json.loads(TREE_LIST.read_text(encoding="utf-8"))["regions"]


class INat:
    """One request at a time, at most one every 3 s, every answer kept on disk. A 429 is taken
    at its word: five minutes without a request. (At 1.1 s it began refusing after ~3,500.)"""

    def __init__(self, cache="inat", kept_only=False):
        self.kept_only = kept_only
        import httpx
        self.http = httpx.Client(headers={"User-Agent": AGENT}, timeout=60)
        self.dir = WORK / cache
        self.dir.mkdir(parents=True, exist_ok=True)
        self.last, self.asked = 0.0, 0

    def get(self, path, **params):
        import hashlib
        key = hashlib.sha1(json.dumps([path, params], sort_keys=True).encode()).hexdigest()
        f = self.dir / f"{key}.json"
        if f.exists():
            return json.loads(f.read_text(encoding="utf-8"))
        if self.kept_only:
            raise LookupError("not asked yet")
        for attempt in range(8):
            time.sleep(max(0.0, self.last + 3.0 - time.monotonic()))
            self.last = time.monotonic()
            self.asked += 1
            try:
                r = self.http.get(API + path, params=params)
                if r.status_code == 200:
                    f.write_text(r.text, encoding="utf-8")
                    return r.json()
                if r.status_code not in (429, 500, 502, 503, 504):
                    r.raise_for_status()
                print("  iNaturalist answered", r.status_code, r.headers.get("retry-after"), flush=True)
                if r.status_code == 429:
                    time.sleep(300)
            except (OSError, __import__("httpx").TransportError) as e:
                print("  no answer:", type(e).__name__, flush=True)
            time.sleep(20 * (attempt + 1))
        raise RuntimeError(f"iNaturalist did not answer {path}")
