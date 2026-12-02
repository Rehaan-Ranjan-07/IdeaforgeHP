#!/usr/bin/env python3
"""Measure the 5 km search where it can actually run: natively, on the GPU.

Why this is separate from the graded run
----------------------------------------

The graded evidence comes from `kit/harness/evaluate.py --submission`, which
runs the frozen arm64 image. On an x86 development machine that means QEMU,
and an emulated arm64 container reaches **no GPU at all** -- the container
toolkit injects an x86-64 `libcuda.so` that an aarch64 process cannot load.
The 10 km rough search costs ~900 s per frame on an emulated CPU, so the
solution's own pre-flight refuses it and answers from the near path. That is
correct behaviour, and it is why the graded run says nothing about the 5 km
capability.

This script measures that capability the only way this hardware allows: the
same `geoloc` code, same prepared map, same thresholds, run in-process with
CUDA available. It is **supplementary evidence, not graded evidence**, and
every number it prints must be labelled that way. It is not a Jetson
measurement either.

What it measures
----------------

`scripts/dev_eval.py` builds datasets whose search centre sits a known
distance from the truth, because in the development set `lat_sc` *is* the
truth (`kit/interface/metadata.schema.json`) and a search centred on the
answer measures nothing. This script scores those datasets with the official
bands from `geoloc.camera`.

The number that matters is not accuracy. It is **wrong answers**: beyond
8 sigma costs -20 points against 0 for `no_match`, so a method that answers
confidently in the wrong place is worse than one that refuses. Watch the
`wrong` column as the offset grows.

Usage
-----

    python3 scripts/supplementary_5km.py --sets runs/deveval_5624 --limit 100
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code"))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def score_one(fix, row, camera):
    """(points, error_m) for one answer, by the official bands."""
    import math

    if fix is None:
        return 0, None
    lat_t, lon_t = float(row["lat_gtruth"]), float(row["lon_gtruth"])
    dlat = (fix.lat - lat_t) * 111320.0
    dlon = (fix.lon - lon_t) * 111320.0 * math.cos(math.radians(lat_t))
    err = math.hypot(dlat, dlon)
    return camera.points_for_error(err, row), err


def run_set(loc, ds_dir, limit, camera, log):
    with open(os.path.join(ds_dir, "metadata.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    if limit:
        rows = rows[:limit]
    images = os.path.join(ds_dir, "images")
    out = []
    for i, row in enumerate(rows, 1):
        t0 = time.monotonic()
        try:
            fix = loc.localize_one(os.path.join(images, row["filename"]), row)
        except Exception as exc:                      # noqa: BLE001
            log(f"  {row['filename']}: raised {exc!r}")
            fix = None
        dt = time.monotonic() - t0
        pts, err = score_one(fix, row, camera)
        out.append(dict(filename=row["filename"], points=pts, error_m=err,
                        answered=fix is not None, seconds=dt))
        if i % 10 == 0:
            log(f"  {i}/{len(rows)} frames")
    return out


def summarise(res):
    n = len(res)
    answered = [r for r in res if r["answered"]]
    wrong = [r for r in answered if r["points"] < 0]
    errs = [r["error_m"] for r in answered if r["error_m"] is not None]
    sec = sorted(r["seconds"] for r in res)
    pts = sum(r["points"] for r in res)
    return dict(
        frames=n, answered=len(answered), availability=len(answered) / n if n else 0.0,
        wrong=len(wrong), points=pts, accuracy=pts / (10 * n) if n else 0.0,
        median_error_m=statistics.median(errs) if errs else None,
        p90_error_m=sorted(errs)[int(0.9 * len(errs))] if errs else None,
        median_s=statistics.median(sec) if sec else None, max_s=max(sec) if sec else None,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", default=os.path.join(ROOT, "runs", "deveval_5624"),
                    help="folder of offset_*m datasets from scripts/dev_eval.py")
    ap.add_argument("--limit", type=int, default=100, help="frames per offset (0 = all)")
    ap.add_argument("--out", default=None, help="where to write the JSON summary")
    ap.add_argument("--area-radius", type=float, default=5000.0,
                    help="0 forces the near path, for a controlled comparison")
    ap.add_argument("--time-budget", type=float, default=0.0,
                    help="seconds per frame; 0 removes the deadline (this is not the graded run)")
    args = ap.parse_args()

    from geoloc import camera
    from geoloc.dense import device
    from geoloc.locate import Localizer

    def log(m):
        print(m, file=sys.stderr, flush=True)

    dev = device()
    log(f"supplementary_5km: device {dev}")
    if dev != "cuda":
        log("supplementary_5km: WARNING, no CUDA. The 5 km search is not practical on a CPU; "
            "the pre-flight will refuse it and this measures the near path instead.")

    loc = Localizer(map_dir=os.path.join(ROOT, "data", "x", "map"),
                    models_dir=os.path.join(ROOT, "models"),
                    preprocess_dir=os.path.join(ROOT, "preprocess"),
                    dem_dir=os.path.join(ROOT, "models", "dem"),
                    area_radius_m=args.area_radius,
                    time_budget=args.time_budget or None).load()
    if not loc.armed:
        raise SystemExit(f"the localizer is not armed: {loc.degraded}")

    sets = sorted(d for d in os.listdir(args.sets) if d.startswith("offset_"))
    report = {"device": dev, "area_radius_m": args.area_radius,
              "time_budget_s": args.time_budget or None, "limit": args.limit, "sets": {}}
    for name in sets:
        log(f"supplementary_5km: {name}")
        res = run_set(loc, os.path.join(args.sets, name), args.limit, camera, log)
        s = summarise(res)
        report["sets"][name] = s
        log(f"  -> answered {s['answered']}/{s['frames']}  wrong {s['wrong']}  "
            f"accuracy {s['accuracy']:.4f}  median {s['median_s']:.1f}s")

    out = args.out or os.path.join(args.sets, "supplementary_5km.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=1, sort_keys=True)
    log(f"supplementary_5km: wrote {out}")

    print(f"\n{'offset':>10} {'frames':>7} {'answered':>9} {'wrong':>6} {'accuracy':>9} "
          f"{'med err':>8} {'med s':>7} {'max s':>7}")
    for name, s in report["sets"].items():
        me = f"{s['median_error_m']:.1f}" if s["median_error_m"] is not None else "-"
        print(f"{name.replace('offset_','').replace('m',''):>10} {s['frames']:>7} "
              f"{s['answered']:>9} {s['wrong']:>6} {s['accuracy']:>9.4f} {me:>8} "
              f"{s['median_s']:>7.1f} {s['max_s']:>7.1f}")
    print("\nSupplementary: measured in-process with CUDA, NOT through the container, "
          "NOT on a Jetson Orin.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
