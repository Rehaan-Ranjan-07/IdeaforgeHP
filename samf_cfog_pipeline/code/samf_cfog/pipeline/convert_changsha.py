"""Thermal-UAV (SCC-Loc, Changsha) -> the inputs of this pipeline.

  map   ref.tif (RGB, EPSG:32649, 0.3 m/px)  ->  BAND.tif: ONE grey band (the map reader takes band 1 only), tiled + deflate, no pixel 0
        (0 means no data in pipeline.prep.tiles, so real black is lifted to 1)
  meta  test_Thermal.json                    ->  metadata.csv in our column layout, one row per frame (only frames that exist in --frames)
  frames the 1280 x 1024 JPG -> 320 x 256 PNG (--scale 0.25, area average). The pipeline was built for 320 x 256 frames; at 1280 x 1024 (0.15 m/px)
        every stage is 16x heavier (21 s per frame, the 8.5 s check budget was gone after one check). Use the same --scale in `meta`: it scales
        fx, fy, cx, cy and renames the frames to .png.

    python -m pipeline.convert_changsha map  --src ref.tif --dst BAND.tif
    python -m pipeline.convert_changsha frames --src <dir of the .JPG> --dst <dir of the PNG> --scale 0.25
    python -m pipeline.convert_changsha meta --json test_Thermal.json --scale 0.25 --out meta0.csv
    python -m pipeline.make_offset --meta meta0.csv --offset-m 5000 --seed 0 --out meta_moved.csv      # the moved starts (lat_sc, lon_sc)

Conventions (checked on 12 frames of the four test flights against the map, see the notes in the notebook):
  * position: the frame's lat / lon (camera straight down: the ground point under the aircraft) is the truth (lat_gtruth, lon_gtruth)
  * height: rel_height (laser rangefinder, ground distance) is `alt`; no take-off / DEM correction (alt_takeoff_pt_dem empty -> raw altitude)
  * attitude: the camera hangs straight down (gimbal pitch -90). Our prep takes the aircraft's yaw/pitch/roll with a fixed mounting
    (image down = UAV front), so: pitch = 0, roll = 0, yaw = (gimbal yaw + 180) deg. (+yaw +180 scored best of 8 yaw conventions on 9 of 12 frames.)
  * camera: pinhole from the metadata, fx = fy = focal_len_mm / (cam_size_mm / hypot(width, height)) = 2001 px, centre = image centre, no distortion.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def cmd_map(a):
    import rasterio
    from rasterio.windows import Window
    with rasterio.open(a.src) as s:
        h = min(s.height, a.max_rows) if a.max_rows else s.height
        prof = s.profile.copy()
        prof.update(count=1, dtype="uint8", compress="deflate", tiled=True, blockxsize=512, blockysize=512, height=h,
                    BIGTIFF="IF_SAFER", photometric="minisblack")
        prof.pop("nodata", None)
        step = 512
        with rasterio.open(a.dst, "w", **prof) as d:
            for y in range(0, h, step):
                n = min(step, h - y)
                w = Window(0, y, s.width, n)
                rgb = s.read(window=w).astype(np.float32)
                g = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
                d.write(np.clip(np.rint(g), 1, 255).astype(np.uint8), 1, window=w)
                if (y // step) % 8 == 0:
                    print(f"  rows {y + n}/{h}", flush=True)
    print("written", a.dst)


def cmd_frames(a):
    import cv2
    src, dst = Path(a.src), Path(a.dst)
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted(src.iterdir()):
        if f.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        out = dst / (f.stem + ".png")
        if out.exists():
            continue
        im = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        w, h = int(round(im.shape[1] * a.scale)), int(round(im.shape[0] * a.scale))
        cv2.imwrite(str(out), cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA))
        n += 1
    print(f"{n} frames written to {dst} ({w} x {h})")


def cmd_meta(a):
    L = json.load(open(a.json))
    have = None
    if a.frames:
        have = {p.name for p in Path(a.frames).iterdir()}
    rows = []
    for x in L:
        parts = x["name"].split("/")
        fn, flight = parts[-1], parts[-3]
        if have is not None and fn not in have:
            continue
        w, h = float(x["width"]), float(x["height"])
        fx = float(x["focal_len"]) / (float(x["cam_size"]) / math.hypot(w, h))
        sc = a.scale
        fx, w, h = fx * sc, round(w * sc), round(h * sc)               # the intrinsics of the shrunk frame
        if sc != 1.0:
            fn = Path(fn).stem + ".png"
        rows.append(dict(filename=fn, flight=flight, daynight="night" if "night" in flight else "day",
                         lat_sc=x["lat"], lon_sc=x["lon"], lat_gtruth=x["lat"], lon_gtruth=x["lon"],
                         alt=x["rel_height"], alt_takeoff_pt_dem=np.nan,
                         yaw=(float(x["yaw"]) + 180.0) % 360.0, pitch=0.0, roll=0.0,
                         cam_fx=fx, cam_fy=fx, cam_cx=w / 2, cam_cy=h / 2, cam_k1=0.0, cam_k2=0.0, cam_k3=0.0, cam_p1=0.0, cam_p2=0.0,
                         yaw_gimbal=x["yaw"], abs_height=x["abs_height"]))
    d = pd.DataFrame(rows)
    d.to_csv(a.out, index=False)
    print(f"{len(d)} frames -> {a.out}; flights {d.flight.value_counts().to_dict()}; alt {d.alt.min():.0f}-{d.alt.max():.0f} m; fx {d.cam_fx.iloc[0]:.1f} px")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("map")
    m.add_argument("--src", required=True)
    m.add_argument("--dst", required=True)
    m.add_argument("--max-rows", type=int, default=0, help="debug: convert only the first rows")
    t = sp.add_parser("meta")
    t.add_argument("--json", required=True)
    t.add_argument("--frames", default="", help="keep only frames present in this folder")
    t.add_argument("--out", required=True)
    t.add_argument("--scale", type=float, default=1.0, help="frame scale (0.25: 320 x 256 frames, intrinsics scaled, names .png)")
    f = sp.add_parser("frames")
    f.add_argument("--src", required=True)
    f.add_argument("--dst", required=True)
    f.add_argument("--scale", type=float, default=0.25)
    a = ap.parse_args()
    {"map": cmd_map, "meta": cmd_meta, "frames": cmd_frames}[a.cmd](a)


if __name__ == "__main__":
    main()
