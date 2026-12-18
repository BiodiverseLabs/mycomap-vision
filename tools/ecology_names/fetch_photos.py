"""The test photos, 500 px, from iNaturalist's Open Data bucket (no API requests)."""
import collections, json
from concurrent.futures import ThreadPoolExecutor
import httpx
from common import AGENT, ROOT, WORK
from sample_fungal import held

OUT = ROOT / "photos"


def main():
    OUT.mkdir(exist_ok=True)
    picked = json.loads((WORK / "photos.json").read_text())
    sealed = held()["sealed v1-test"]          # record ids alone; see sample_fungal.py
    photos = [p for p in picked if p["observation"] not in sealed]
    lost = collections.Counter((p["part"], p["group"]) for p in picked if p["observation"] in sealed)
    print("picked", len(picked), "in the sealed v1-test and dropped", sum(lost.values()), dict(lost))
    (WORK / "photos.json").write_text(json.dumps(photos))
    with httpx.Client(headers={"User-Agent": AGENT}, timeout=60) as http:
        def one(p):
            f = OUT / f"{p['photo']}.jpg"
            if f.exists():
                return 0
            for _ in range(4):
                try:
                    r = http.get(p["url"].replace("/square.", "/medium."))
                    if r.status_code in (403, 404):
                        return -1
                    r.raise_for_status()
                    f.write_bytes(r.content)
                    return len(r.content)
                except httpx.HTTPError:
                    continue
            return -1
        with ThreadPoolExecutor(8) as pool:
            got = list(pool.map(one, photos))
    print("photos", len(photos), "lost", sum(g < 0 for g in got), "MB", sum(g for g in got if g > 0) / 1e6)


if __name__ == "__main__":
    main()
