"""Prepare a map once, before the runs.

--base-res (default 0.56 m): a map finer than this (organisers' final map: Cartosat-3 PAN 0.28 m) is averaged down to it
-> ppt_derived/<stem>.base.tif (every tested number used maps at 0.56 m). Coarser maps are used as they are.
No pre-shrunk copies and no overviews are written: the pipeline reads the map at full resolution and shrinks each window
on the fly (ppt.maps.geo.OrthoRaster).

    python scripts/prepare_map.py --map final1.tif,final2.tif
    -> prints the --map value to pass to scripts/run_frame.py

Not here (still in ideaforge_pipeline/scripts/prepare_map.py --region): DEM download, Sentinel-2 map-shift check and
the relief (hill-shift) correction. The Rajasthan maps used by the tested runs (BAND.base.tif, BAND.base.relief.tif)
were prepared with that script.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the ppt package


def base_copy(path, base_res=0.56, strip=1024):
    """A map finer than the tested base resolution (organisers' final map: Cartosat-3 PAN 0.28 m, 11-bit in uint16)
    -> ppt_derived/<stem>.base.tif at k = round(base_res / pixel size) by plain k x k averaging, uint16, deflate,
    512 px tiles, no overviews - the same averaging as scripts/prep/prep_cartosat.py gave the dev Cartosat maps
    (0.28 -> 0.56 m), so the final map looks like the one every dev number was measured on (and is 4x smaller).
    Returns the file to use (the original if it is not finer)."""
    import rasterio
    from rasterio.windows import Window as RWindow
    from ppt.maps.geo import visible_bands
    path = Path(path)
    with rasterio.open(path) as ds:
        res = abs(ds.transform.a)
        k = int(round(base_res / res))
        if k < 2:
            return str(path)
        bands = visible_bands(ds)
        out = path.parent / "ppt_derived" / f"{path.stem}.base.tif"
        out.parent.mkdir(exist_ok=True)
        if out.exists() and out.stat().st_mtime > path.stat().st_mtime:
            print(f"  {out.name} exists (newer than the map) - reused", flush=True)
            return str(out)
        W, H = ds.width // k, ds.height // k
        prof = dict(driver="GTiff", width=W, height=H, count=1, dtype="uint16", crs=ds.crs,
                    transform=ds.transform * ds.transform.scale(k, k), nodata=0, tiled=True, blockxsize=512,
                    blockysize=512, compress="deflate", predictor=2, BIGTIFF="IF_SAFER")
        t = time.perf_counter()
        rows = max(k, (strip // k) * k)
        with rasterio.open(out, "w", **prof) as dst:
            for r0 in range(0, H * k, rows):
                nr = min(rows, H * k - r0)
                data = ds.read(bands, window=RWindow(0, r0, W * k, nr)).astype(np.float32)
                img = (cv2.cvtColor(np.ascontiguousarray(np.moveaxis(data[:3], 0, -1)), cv2.COLOR_RGB2GRAY)
                       if len(bands) >= 3 else data[0])
                small = img.reshape(nr // k, k, W, k).mean(axis=(1, 3))       # area average, as prep_cartosat
                dst.write(np.clip(small, 0, 65535).astype(np.uint16), 1, window=RWindow(0, r0 // k, W, nr // k))
        print(f"  {path.name}: {res:.2f} m -> {out.name} {res * k:.2f} m ({W}x{H} px, "
              f"{out.stat().st_size / 1e6:.0f} MB, {time.perf_counter() - t:.0f} s)", flush=True)
    return str(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True, help="map file(s), comma separated")
    ap.add_argument("--base-res", type=float, default=0.56, help="maps finer than this (m) are first averaged down to it "
                    "(final Cartosat 0.28 m -> 0.56 m, as every test); 0 = keep the original")
    a = ap.parse_args()
    paths = a.map.split(",")
    if a.base_res > 0:
        print(f"base resolution {a.base_res} m:", flush=True)
        paths = [base_copy(p, a.base_res) for p in paths]
    print("run with: --map " + ",".join(paths))


if __name__ == "__main__":
    main()
