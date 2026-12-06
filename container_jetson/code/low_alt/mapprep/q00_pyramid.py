"""Write shrunk copies (x2 or x4 up to x64, common.PYRAMID_FACTORS) of every map scene for cheap wide CFOG reads.

The 0.28 m/px map GeoTIFF has no overviews: a ~5 km window took ~1.5 s to read, ~75 s per frame. The copies are
uint16 GeoTIFFs (no-data value 0, same CRS) in PYRAMID_DIR: each pixel is the mean of the non-zero pixels
under it, and each level is built from the previous one. A `.done` marker makes reruns skip
finished levels.

    python q00_pyramid.py
"""
import os
import time

import numpy as np
import rasterio
from rasterio.windows import Window

from common import MAPS, PYRAMID_DIR, PYRAMID_FACTORS, pyramid_path

STRIP_OUT_ROWS = 256      # Output rows per strip; bounds memory use.
# 1.2.0: GEOLOC_PYR_COMPRESS = deflate (default) | none (uncompressed: same pixels, no deflate decode on read, ~1.5-2x disk).
COMPRESS = os.environ.get("GEOLOC_PYR_COMPRESS", "deflate").strip().lower()


def shrink(src_path, dst_path, step):
    """Write dst as src averaged over step x step blocks, ignoring zero (no-data) pixels."""
    with rasterio.open(src_path) as src:
        nod = src.nodata if src.nodata is not None else 0
        W, H = src.width // step, src.height // step
        prof = dict(driver="GTiff", dtype="uint16", count=1, width=W, height=H, crs=src.crs,
                    transform=src.transform * src.transform.scale(step), nodata=0,
                    tiled=True, blockxsize=256, blockysize=256, BIGTIFF="IF_SAFER")
        if COMPRESS != "none":                         # 1.2.0: GEOLOC_PYR_COMPRESS (speed.json pyramid_compress)
            prof.update(compress=COMPRESS, predictor=2)
        tmp = dst_path + ".part"
        with rasterio.open(tmp, "w", **prof) as dst:
            for r0 in range(0, H, STRIP_OUT_ROWS):
                n = min(STRIP_OUT_ROWS, H - r0)
                a = src.read(1, window=Window(0, r0 * step, W * step, n * step)).astype(np.float32)
                ok = a != nod
                a[~ok] = 0
                a = a.reshape(n, step, W, step)
                s = a.sum(axis=(1, 3))
                c = ok.reshape(n, step, W, step).sum(axis=(1, 3))
                out = np.where(c > 0, s / np.maximum(c, 1) + 0.5, 0).clip(0, 65535).astype(np.uint16)
                out[(c > 0) & (out == 0)] = 1          # A real pixel never becomes no-data.
                dst.write(out, 1, window=Window(0, r0, W, n))
    os.replace(tmp, dst_path)


def main():
    """Build every missing pyramid copy of every map scene, each from the previous (finer) copy."""
    os.makedirs(PYRAMID_DIR, exist_ok=True)
    print(f"{len(MAPS)} map files -> {PYRAMID_DIR}", flush=True)
    t_all = time.time()
    for p in MAPS:
        prev, prev_f = p, 1
        for f in PYRAMID_FACTORS:
            q = pyramid_path(p, f)
            if os.path.exists(q) and os.path.exists(q + ".done"):
                print(f"  {os.path.basename(q)}: already there", flush=True)
            else:
                t0 = time.time()
                shrink(prev, q, f // prev_f)
                with open(q + ".done", "w") as fh:
                    fh.write("ok\n")
                print(f"  {os.path.basename(q)}: {os.path.getsize(q) / 2 ** 20:.0f} MB in "
                      f"{time.time() - t0:.0f} s", flush=True)
            prev, prev_f = q, f
    print(f"done in {time.time() - t_all:.0f} s", flush=True)


if __name__ == "__main__":
    main()
