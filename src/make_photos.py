"""Copy the catalogue's product photos into web/img/ and record each garment's colour.

Reads the article ids in web/photo_ids.txt (written by the export section of
analysis.ipynb). Each photo is saved as WebP at 600 px wide for the clothes rail,
and the average colour of the garment (the photo minus its light grey backdrop)
is written into web/data/catalogue.json, so the mannequin wears the real shade.
Colour options without a photo are dropped, and so are designs left with none.
Progress is kept in artifacts/photo_colours.json, so a run that stops early (for example
with --budget 150, a time limit in seconds) picks up where it left off.

    python src/make_photos.py
"""
import sys
import json
import time
import numpy as np

from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "data" / "hm" / "images"
OUT = ROOT / "web" / "img"
CATALOGUE = ROOT / "web" / "data" / "catalogue.json"


def garment_colour(im):
    """Average colour of the pixels that aren't backdrop, as a hex string."""
    small = np.asarray(im.resize((60, 90))).reshape(-1, 3).astype(float)
    backdrop = np.median(small[:60], axis=0)  # the top rows are always backdrop
    keep = np.abs(small - backdrop).sum(axis=1) > 40
    px = small[keep] if keep.sum() > 50 else small
    return "#%02x%02x%02x" % tuple(int(c) for c in np.median(px, axis=0))


def main():
    budget = float(sys.argv[sys.argv.index("--budget") + 1]) if "--budget" in sys.argv else float("inf")
    start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    cache_path = ROOT / "artifacts" / "photo_colours.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    data = json.loads(CATALOGUE.read_text())

    # Pass 1: write photos and colours not done yet
    todo = [v["id"] for it in data["items"] for v in it["variants"] if str(v["id"]) not in cache]
    for i, vid in enumerate(todo):
        if time.time() - start > budget:
            cache_path.write_text(json.dumps(cache))
            print(f"Stopped for time with {len(todo) - i:,} photos left; run again to continue")
            return
        aid = f"{vid:010d}"
        src = IMAGES / aid[:3] / f"{aid}.jpg"
        if not src.exists():
            cache[str(vid)] = None
            continue
        im = Image.open(src).convert("RGB")
        cache[str(vid)] = garment_colour(im)
        im.thumbnail((600, 900))
        im.save(OUT / f"{vid}.webp", "WEBP", quality=78, method=5)
    cache_path.write_text(json.dumps(cache))

    # Pass 2: attach colours and drop options without a photo
    written = missing = 0
    for item in data["items"]:
        kept = []
        for v in item["variants"]:
            if cache.get(str(v["id"])) is None:
                missing += 1
                continue
            v["hex"] = cache[str(v["id"])]
            kept.append(v)
            written += 1
        item["variants"] = kept
    data["items"] = [it for it in data["items"] if it["variants"]]
    CATALOGUE.write_text(json.dumps(data, separators=(",", ":")))

    print(f"Photos written:      {written:,}")
    print(f"Missing photos:      {missing:,}")
    print(f"Designs kept:        {len(data['items']):,}")


if __name__ == "__main__":
    main()
