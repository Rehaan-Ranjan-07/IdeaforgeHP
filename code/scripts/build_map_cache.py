"""Build (or check) the hashed map cache of one or more maps, on the CPU (ppt.maps.cache).

    python scripts/build_map_cache.py --map a.tif,b.tif            # writes <map dir>/map_cache/<stem>.x2/.x4/.x8.tif
                                                                   #   + <stem>.cache.json (SHA-256 of map and copies)
    python scripts/build_map_cache.py --map a.tif,b.tif --verify   # only re-hash and compare (what --map-cache does)

Then run the pipeline with --map-cache (scripts/run_frame.py). A cache built from another map, an older cache version or
an edited copy is refused at start.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")   # CPU only: this script never needs a GPU
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ppt.maps import cache  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--map", required=True, help="map file(s), comma separated")
    ap.add_argument("--levels", default=",".join(map(str, cache.LEVELS)), help="shrink factors (default 2,4,8)")
    ap.add_argument("--verify", action="store_true", help="only check an existing cache")
    ap.add_argument("--force", action="store_true", help="rebuild even if a valid cache exists")
    a = ap.parse_args()
    levels = tuple(int(v) for v in a.levels.split(","))
    for p in a.map.split(","):
        t0 = time.perf_counter()
        if a.verify:
            cache.verify(p)
            continue
        if not a.force and cache.paths_for(p)[1].is_file():
            try:
                cache.verify(p)
                print(f"{p}: valid cache already there (use --force to rebuild)")
                continue
            except cache.CacheError as e:
                print(f"{p}: existing cache is not valid ({e}); rebuilding")
        print(f"building map cache of {p} (levels {levels}) ...", flush=True)
        cache.build(p, levels)
        cache.verify(p)
        print(f"{p}: done in {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
