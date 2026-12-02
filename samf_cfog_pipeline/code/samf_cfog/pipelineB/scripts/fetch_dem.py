"""Download the Copernicus GLO-30 DEM tiles (1 x 1 deg, ~30 m) that cover a map plus a margin, from the public AWS
bucket (no account). Needed for the height above ground (take-off ground vs ground under the drone) and the
terrain-following whole-area search. Run in the preparation window - never at run time (PS: no network during the
evaluation). Licence: Copernicus DEM GLO-30, free (attribution "produced using Copernicus WorldDEM-30 (c) DLR e.V.
2010-2014 and (c) Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA").

    python scripts/fetch_dem.py --map final1.tif,final2.tif --out data/dem_final
"""
from __future__ import annotations

import argparse
import math
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://copernicus-dem-30m.s3.amazonaws.com/{n}/{n}.tif"


def tile_name(lat: int, lon: int) -> str:
    ns, ew = ("N" if lat >= 0 else "S"), ("E" if lon >= 0 else "W")
    return f"Copernicus_DSM_COG_10_{ns}{abs(lat):02d}_00_{ew}{abs(lon):03d}_00_DEM"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True, help="map file(s), comma separated")
    ap.add_argument("--margin-km", type=float, default=6.0, help="5 km start radius + footprint")
    ap.add_argument("--out", default=str(ROOT / "data" / "dem"))
    a = ap.parse_args()
    import rasterio
    from pyproj import Transformer
    lats, lons = [], []
    for p in a.map.split(","):
        with rasterio.open(p) as ds:
            b = ds.bounds
            tf = Transformer.from_crs(ds.crs, "EPSG:4326", always_xy=True)
            x, y = tf.transform([b.left, b.right, b.left, b.right], [b.bottom, b.bottom, b.top, b.top])
            lons += list(x)
            lats += list(y)
    dlat = a.margin_km / 111.0
    dlon = a.margin_km / (111.0 * max(0.1, math.cos(math.radians(sum(lats) / len(lats)))))
    la0, la1 = math.floor(min(lats) - dlat), math.floor(max(lats) + dlat)
    lo0, lo1 = math.floor(min(lons) - dlon), math.floor(max(lons) + dlon)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for lat in range(la0, la1 + 1):
        for lon in range(lo0, lo1 + 1):
            n = tile_name(lat, lon)
            dst = out / f"{n}.tif"
            if dst.exists() and dst.stat().st_size > 0:
                print(f"  have {dst.name}")
                continue
            t = time.time()
            for attempt in range(5):
                try:
                    tmp = dst.with_suffix(".part")
                    urllib.request.urlretrieve(URL.format(n=n), tmp)
                    tmp.replace(dst)
                    print(f"  got {dst.name} ({dst.stat().st_size / 1e6:.0f} MB, {time.time() - t:.0f} s)", flush=True)
                    break
                except urllib.error.HTTPError as e:
                    if e.code in (403, 404):     # no tile = open sea
                        print(f"  no tile {n} (sea)")
                        break
                    time.sleep(3)
                except Exception:
                    time.sleep(3)
            else:
                print(f"  FAILED {n}")


if __name__ == "__main__":
    main()
