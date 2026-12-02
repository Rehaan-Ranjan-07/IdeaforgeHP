#!/usr/bin/env python3
"""Fetch the Copernicus GLO-30 elevation tiles that cover the map, into models/dem/.

Run once, at map release (the 24-48 h window), on a machine with network:

    python3 scripts/fetch_dem.py --map map/                 # writes models/dem/*.tif
    python3 scripts/fetch_dem.py --map map/ --dry-run       # only list the tiles

The tiles cover every map file's extent plus --margin-km (default 5: the
true position is within 5 km of the search centre). Existing tiles are
re-checked (fully read) and replaced if damaged. A tile the bucket does not
have (HTTP 404: open sea) is skipped when only the margin touches it and is
fatal when it lies under the map itself. Any other failure (403, timeouts,
a truncated or non-GeoTIFF body) is retried, then fatal: a damaged tile
would break loading the whole DEM at serve start-up.

Why here and not in code/preprocess: preprocessing runs without network,
and the organizers re-run it on their own hardware. models/ may still
change after the map release (SPEC section 4), so the DEM ships there.
The evaluation itself never downloads anything (SPEC section 2).

Needs rasterio (it reads the map bounds), e.g. the test environment
(tests/requirements.txt) or the team image.
"""
from __future__ import annotations

import argparse
import http.client
import os
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))

from geoloc.mapref import map_files  # noqa: E402
from geoloc.terrain import expand_bounds, tile_url, tiles_for_bounds  # noqa: E402


def map_bounds_lonlat(paths):
    """Union of the map files' extents, as (west, south, east, north) in degrees."""
    import rasterio
    from rasterio.warp import transform_bounds

    boxes = []
    for p in paths:
        with rasterio.open(p) as ds:
            boxes.append(transform_bounds(ds.crs, "EPSG:4326", *ds.bounds, densify_pts=21))
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def download(url, dest, retries=5, timeout=60):
    """Download to dest via a .part file, verified before it gets its final name.

    Returns True, or False when the bucket has no such tile (HTTP 404; checked: the
    public bucket answers 404, not 403, for a missing key). Everything else is retried,
    then raises.
    """
    part = dest + ".part"
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r, open(part, "wb") as f:
                expected = r.headers.get("Content-Length")
                got = 0
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    got += len(chunk)
            if expected is not None and got != int(expected):
                raise OSError(f"truncated: {got} of {expected} bytes")
            check_tile(part)                      # a captive portal page or a cut body fails here
            os.replace(part, dest)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            err = e
        except (urllib.error.URLError, http.client.HTTPException, OSError, RuntimeError) as e:
            err = e
        if os.path.exists(part):
            os.remove(part)
        print(f"  attempt {attempt}/{retries} failed: {err}", file=sys.stderr)
        if attempt < retries:
            time.sleep(min(30, 2 ** attempt))
    raise RuntimeError(f"could not download {url}: {err}")


def check_tile(path):
    """Open the tile AND read its band: a truncated file opens fine and fails only on read."""
    import rasterio

    try:
        with rasterio.open(path) as ds:
            if ds.crs is None or ds.count < 1:
                raise RuntimeError(f"{path} is not an elevation GeoTIFF")
            ds.read(1)
    except rasterio.errors.RasterioError as e:
        raise RuntimeError(f"{path} is not a readable GeoTIFF: {e}") from e


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", required=True, help="folder with the map GeoTIFFs")
    ap.add_argument("--out", default=os.path.join(ROOT, "models", "dem"))
    ap.add_argument("--margin-km", type=float, default=5.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    paths = map_files(args.map)
    if not paths:
        sys.exit(f"no GeoTIFF under {args.map}")
    extent = map_bounds_lonlat(paths)
    box = expand_bounds(*extent, args.margin_km)
    names = tiles_for_bounds(*box)
    required = set(tiles_for_bounds(*extent))      # under the map itself: must exist
    print(f"map: {len(paths)} file(s); lon {box[0]:.4f}..{box[2]:.4f}, lat {box[1]:.4f}..{box[3]:.4f} "
          f"(+{args.margin_km:g} km); {len(names)} tile(s)")
    if args.dry_run:
        for n in names:
            print(f"  {tile_url(n)}")
        return 0

    os.makedirs(args.out, exist_ok=True)
    missing = []
    for n in names:
        dest = os.path.join(args.out, n + ".tif")
        if os.path.exists(dest):
            try:
                check_tile(dest)
                print(f"  have {n}")
                continue
            except RuntimeError as e:
                print(f"  bad  {n}: {e}; fetching again", file=sys.stderr)
                os.remove(dest)
        print(f"  get  {n}")
        if not download(tile_url(n), dest):
            missing.append(n)
            print(f"  none {n} ({'UNDER THE MAP' if n in required else 'margin only: open sea?'})")
    have = sorted(f for f in os.listdir(args.out) if f.endswith(".tif"))
    print(f"{args.out}: {len(have)} tile(s), {sum(os.path.getsize(os.path.join(args.out, f)) for f in have) / 1e6:.0f} MB")
    under = sorted(set(missing) & required)
    if under:
        sys.exit(f"could not fetch {len(under)} tile(s) under the map itself: {under}. "
                 "Check the network and the map georeference; without them serve falls back to the raw altitude.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
