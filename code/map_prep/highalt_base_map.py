"""High-altitude map preparation, step 1: the base copy of a map (`base_copy` of the high-altitude package's scripts/prepare_map.py).

A map finer than --base-res (default 0.56 m; the organisers' Cartosat-3 PAN is 0.28 m) is averaged down to it by plain k x k means, because
every number of the validated high-altitude runs used maps at 0.56 m. Coarser maps are used as they are. The copy is written under
<preprocess>/highalt/base/ (the map folder is read-only); the pipeline then reads the copy, not the original.
"""
import os
import time
from pathlib import Path

import cv2
import numpy as np

from common import config
from map_prep.highalt_map_cache import cache_stem


def default_base_dir():
    return Path(config.PREPROCESS) / "highalt" / "base"


def base_copy(path, base_res=0.56, strip=1024, out_dir=None):
    """A map finer than the tested base resolution (organisers' final map: Cartosat-3 PAN 0.28 m, 11-bit in uint16)
    -> <preprocess>/highalt/base/<stem>.base.tif at k = round(base_res / pixel size) by plain k x k averaging, uint16, deflate,
    512 px tiles, no overviews - the same averaging as scripts/prep/prep_cartosat.py gave the dev Cartosat maps
    (0.28 -> 0.56 m), so the final map looks like the one every dev number was measured on (and is 4x smaller).
    Returns the file to use (the original if it is not finer)."""
    import rasterio
    from rasterio.windows import Window as RWindow
    from map_prep.highalt_bands import visible_bands
    path = Path(path)
    with rasterio.open(path) as ds:
        res = abs(ds.transform.a)
        k = int(round(base_res / res))
        if k < 2:
            return str(path)
        bands = visible_bands(ds)
        out = Path(out_dir or default_base_dir()) / f"{cache_stem(path)}.base.tif"
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists() and out.stat().st_mtime > path.stat().st_mtime:
            print(f"  {out.name} exists (newer than the map) - reused", flush=True)
            return str(out)
        W, H = ds.width // k, ds.height // k
        prof = dict(driver="GTiff", width=W, height=H, count=1, dtype="uint16", crs=ds.crs,
                    transform=ds.transform * ds.transform.scale(k, k), nodata=0, tiled=True, blockxsize=512,
                    blockysize=512, compress="deflate", predictor=2, BIGTIFF="IF_SAFER")
        t = time.perf_counter()
        rows = max(k, (strip // k) * k)
        part = out.with_name(out.name + ".part")      # written under a temporary name: a file called .base.tif is always complete
        with rasterio.open(part, "w", **prof) as dst:
            for r0 in range(0, H * k, rows):
                nr = min(rows, H * k - r0)
                data = ds.read(bands, window=RWindow(0, r0, W * k, nr)).astype(np.float32)
                img = (cv2.cvtColor(np.ascontiguousarray(np.moveaxis(data[:3], 0, -1)), cv2.COLOR_RGB2GRAY)
                       if len(bands) >= 3 else data[0])
                small = img.reshape(nr // k, k, W, k).mean(axis=(1, 3))       # area average, as prep_cartosat
                dst.write(np.clip(small, 0, 65535).astype(np.uint16), 1, window=RWindow(0, r0 // k, W, nr // k))
        os.replace(part, out)
        print(f"  {path.name}: {res:.2f} m -> {out.name} {res * k:.2f} m ({W}x{H} px, "
              f"{out.stat().st_size / 1e6:.0f} MB, {time.perf_counter() - t:.0f} s)", flush=True)
    return str(out)
