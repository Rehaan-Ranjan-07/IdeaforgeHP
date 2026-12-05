"""Move every frame's start position (lat_sc, lon_sc) by a random offset of up to --offset-m metres, as in the final
test (start up to 5 km off). Uniform over the disc (random direction; distance r = R * sqrt(u)), fixed seed, so it is
repeatable and the same for every pipeline compared. The truth (lat_gtruth, lon_gtruth) is untouched; the original
start is kept as lat_sc0 / lon_sc0. The search circle (radius 5 km) around the moved start always contains the truth.

    python -m pipeline.make_offset --meta meta_sel.csv --offset-m 5000 --seed 0 --out meta_off5000_s0.csv
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--offset-m", type=float, default=5000.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = pd.read_csv(a.meta)
    rng = np.random.default_rng(a.seed)
    r = a.offset_m * np.sqrt(rng.random(len(d)))            # uniform over the disc
    th = rng.random(len(d)) * 2 * math.pi
    dn, de = r * np.cos(th), r * np.sin(th)
    from pyproj import Geod                                  # exact step on the WGS84 ellipsoid
    d["lat_sc0"], d["lon_sc0"] = d.lat_sc, d.lon_sc
    lon, lat, _ = Geod(ellps="WGS84").fwd(d.lon_gtruth.values, d.lat_gtruth.values, np.degrees(th), r)
    d["lat_sc"], d["lon_sc"] = lat, lon                      # start = truth moved by (r, azimuth th)
    d["start_offset_m"] = r
    d.to_csv(a.out, index=False)
    q = np.percentile(r, [5, 50, 95])
    print(f"{len(d)} starts moved: offset 5/50/95 % = {q[0]:.0f} / {q[1]:.0f} / {q[2]:.0f} m, max {r.max():.0f} m "
          f"(seed {a.seed}) -> {a.out}")


if __name__ == "__main__":
    main()
