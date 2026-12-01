"""Which bands of a map file become the gray map (verbatim `visible_bands` of the high-altitude package's ppt/maps/geo.py).

It sits here, with the map preparation, because both the preparation (base copy) and the pipeline's map reader need it; the reader imports it from here.
"""
from pathlib import Path

import numpy as np


def visible_bands(ds, verbose: bool = True) -> list[int]:
    """Bands of an open rasterio dataset to turn into gray. 1-3 bands: all. 4+ bands (e.g. Airbus Pleiades Neo, 6
    bands): red/green/blue by the file's own colour labels, else bands 1-3 (dev Airbus order: R, G, B, NIR, red edge,
    deep blue). Gray from true colour matched the heat frames far better than near-infrared on the dev set (0.648 vs
    0.449), so the choice is checked on a small central sample: a chosen band that correlates poorly with the other two
    (typical of near-infrared / red edge) gives a loud warning."""
    n = ds.count
    if n < 4:
        return list(range(1, n + 1))
    ci = [c.name for c in ds.colorinterp]
    lab = [ci.index(c) + 1 for c in ("red", "green", "blue") if c in ci]
    bands, src = (lab, "red/green/blue labels") if len(lab) == 3 else ([1, 2, 3], "default order, no colour labels")
    try:
        from rasterio.windows import Window as RWindow
        w = min(1024, ds.width, ds.height)
        a = ds.read(window=RWindow((ds.width - w) // 2, (ds.height - w) // 2, w, w)).reshape(n, -1).astype(np.float64)
        ok = (a > 0).all(0)
        if ok.sum() > 1000:
            c = np.corrcoef(a[:, ok])
            worst = min(c[i - 1, j - 1] for i in bands for j in bands if i < j)
            if worst < 0.8:
                print(f"WARNING: {Path(ds.name).name}: gray bands {bands} ({src}) correlate only {worst:.2f} - one may "
                      "be near-infrared / red edge. Check the band order (descriptions: "
                      f"{ds.descriptions}) and pass the right bands.", flush=True)
    except Exception:
        pass
    if verbose:
        print(f"map {Path(ds.name).name}: {n} bands -> gray from bands {bands} ({src})", flush=True)
    return bands
