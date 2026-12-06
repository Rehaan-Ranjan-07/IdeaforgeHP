"""Add overviews (1/2 ... 1/64 resolution copies) inside each map GeoTIFF, once per machine.

Without them every map read at a coarse m/px pulls the full 0.28 m pixels off disk and averages them down (a 3.6 km
CFOG window = ~13,000 x 13,000 pixels for a ~400 px result); with them GDAL reads the nearest smaller copy. Measured on
a test file: normal reads ~76x faster, boundless reads ~20x. Writes INTO the file (opened r+), so run it on a local
copy (e.g. Colab's unzipped map), never on the only copy you have.

    python -m prep.overviews /content/data/2684532111/BAND.tif,/content/data/2684532121/BAND.tif
"""
from __future__ import annotations

import sys
import time

LEVELS = [2, 4, 8, 16, 32, 64]


def ensure(path):
    import rasterio
    from rasterio.enums import Resampling
    with rasterio.open(path) as s:
        if s.overviews(1):
            print(f"{path}: overviews already there {s.overviews(1)}", flush=True)
            return
    t = time.time()
    with rasterio.Env(GDAL_NUM_THREADS="ALL_CPUS"):
        with rasterio.open(path, "r+") as s:
            s.build_overviews(LEVELS, Resampling.average)
    print(f"{path}: overviews {LEVELS} built in {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    for p in ",".join(sys.argv[1:]).split(","):
        if p.strip():
            ensure(p.strip())
