# low_alt 1.0.0 (2026-12-04). Ported from p1_pipeline (aquibvishesh @ 4f7a57d) code/mapprep/q00_pyramid.py; changed: geoloc -> low_alt in comments only.
"""Step 0: shrunk copies of every map scene (a pyramid), so that reading a wide
map window is cheap.

Why: the CFOG rerank reads a map window around each of ~50 candidates per
frame, at the frame's working resolution. For a 2 km-high frame that window
is ~5 km wide. Read from the 0.28 m/px GeoTIFF, which has no overviews, one
such window took 1.5 s (21 Nov 2026, newMap): ~75 s per frame, over the 30 s
limit. From the x16 copy it is a few hundred kB.

For every scene in common.MAPS, writes x4, x8, x16, x32 and x64 copies to
<SAMF_EVAL_OUT>/pyramid/ (compressed GeoTIFF, uint16, nodata 0, same CRS).
Each pixel is the mean of the real (non-zero) pixels under it; a pixel with
none stays 0. x4 is made from the scene, each further level from the one
before (x2 at a time).

common.open_maps() picks the copies up; low_alt.cfog.read_box reads from the
coarsest copy that is still at least as fine as the window it is asked for.
q02_tiles.py uses the x64 copy for its "which scene has data here" check.

A level is finished when its `.done` marker exists; reruns skip finished
levels, so the script is safe to restart.

    python q00_pyramid.py
"""
import os
import time

import numpy as np
import rasterio
from rasterio.windows import Window

from common import MAPS, PYRAMID_DIR, PYRAMID_FACTORS, pyramid_path

STRIP_OUT_ROWS = 256      # output rows per strip: bounds memory at any scene width


def shrink(src_path, dst_path, step):
    """dst = src averaged over step x step blocks, ignoring zeros (no-data)."""
    with rasterio.open(src_path) as src:
        nod = src.nodata if src.nodata is not None else 0
        W, H = src.width // step, src.height // step
        prof = dict(driver="GTiff", dtype="uint16", count=1, width=W, height=H, crs=src.crs,
                    transform=src.transform * src.transform.scale(step), nodata=0,
                    tiled=True, blockxsize=256, blockysize=256, compress="deflate", predictor=2,
                    BIGTIFF="IF_SAFER")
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
                out[(c > 0) & (out == 0)] = 1          # a real pixel never becomes no-data
                dst.write(out, 1, window=Window(0, r0, W, n))
    os.replace(tmp, dst_path)


def main():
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
