#!/usr/bin/env python3
"""Make an evaluation-like dataset from a development set: metadata WITHOUT the ground-truth columns, lat_sc/lon_sc moved by a seeded random
offset of up to 5 km (as the real evaluation does: the true position is within 5 km of (lat_sc, lon_sc), they are NOT equal), and a separate
truth.csv that only the scorer reads.

    python make_eval_like.py --meta <dev metadata.csv> --code <code folder> --out <dir> [--offset-m 5000] [--seed 0]
"""
import argparse
import csv
import hashlib
import math
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--meta", required=True)
ap.add_argument("--code", required=True, help="the code/ folder (for geoloc.camera.offset_to_latlon)")
ap.add_argument("--out", required=True)
ap.add_argument("--offset-m", type=float, default=5000.0)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
sys.path.insert(0, a.code)
from geoloc.camera import offset_to_latlon  # noqa: E402

rows = list(csv.DictReader(open(a.meta, newline="", encoding="utf-8")))
keep = [k for k in rows[0].keys() if k not in ("lat_gtruth", "lon_gtruth")]
os.makedirs(a.out, exist_ok=True)
with open(os.path.join(a.out, "metadata_eval_like.csv"), "w", newline="", encoding="utf-8") as fm, \
     open(os.path.join(a.out, "truth.csv"), "w", newline="", encoding="utf-8") as ft:
    wm = csv.DictWriter(fm, fieldnames=keep)
    wm.writeheader()
    wt = csv.writer(ft)
    wt.writerow(["filename", "lat", "lon"])
    for r in rows:
        h = hashlib.sha256(f"{a.seed}:{r['filename']}".encode()).digest()            # the same seeded draw as the validated dev runs
        u1, u2 = int.from_bytes(h[:8], "big") / 2 ** 64, int.from_bytes(h[8:16], "big") / 2 ** 64
        rad, ang = a.offset_m * math.sqrt(u1), 2 * math.pi * u2
        lat, lon = offset_to_latlon(float(r["lat_sc"]), float(r["lon_sc"]), rad * math.cos(ang), rad * math.sin(ang))
        out = {k: r[k] for k in keep}
        out["lat_sc"], out["lon_sc"] = repr(lat), repr(lon)
        wm.writerow(out)
        wt.writerow([r["filename"], r.get("lat_gtruth", r["lat_sc"]), r.get("lon_gtruth", r["lon_sc"])])
print(f"wrote {len(rows)} rows to {a.out} (metadata without truth columns; lat_sc/lon_sc shifted by up to {a.offset_m:g} m, seed {a.seed})")
