#!/usr/bin/env python3
"""Ablate the shipped pipeline: what does each component actually buy?

Why this re-runs instead of rescoring
-------------------------------------

`scripts/analyse_dev_run.py` can rescore a harness `results.csv`, but it
cannot answer "what if the gate were off?" -- a refused frame carries no
position, so the fix the gate rejected is not in the file. The only honest
way to measure a component is to run without it.

Each variant runs the same frames through `geoloc.locate.Localizer` with one
thing changed, and is scored with the official bands from `geoloc.camera`.
Everything else is held fixed: same map, same prepared map, same DEM, same
frames, same order.

Conditions, stated plainly
--------------------------

Frames are scored at the metadata's own search centre, which is what the
graded run used, so the baseline row reproduces the graded run's accuracy
and every other row is directly comparable to it. But in the development
set `lat_sc` **is** the ground truth
(`kit/interface/metadata.schema.json`), so a ~70 m search around it finds
the answer by construction. Read these rows as *differences between
variants*, which is what an ablation is for -- not as absolute capability.

This runs in-process on whatever device is present. It is **not** the
graded run, it does not go through the container, and it is not a Jetson
measurement.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))


def log(m):
    print(m, file=sys.stderr, flush=True)


def error_m(fix, row):
    lat_t, lon_t = float(row["lat_gtruth"]), float(row["lon_gtruth"])
    dlat = (fix.lat - lat_t) * 111320.0
    dlon = (fix.lon - lon_t) * 111320.0 * math.cos(math.radians(lat_t))
    return math.hypot(dlat, dlon)


#: name -> (description, Localizer keyword overrides). The first is the
#: baseline every other row is read against.
VARIANTS = {
    "baseline": ("the pipeline as frozen: gate on, DEM on, refinement above 300 m, "
                 "two-resolution search, headings -12..+12", {}),
    "gate_off": ("accept every frame's best fix, however weak or scattered", {"_gate": "off"}),
    "dem_off": ("height from the altitude column alone, no DEM ground height", {"_dem": None}),
    "refine_off": ("no tilt refinement at any altitude", {"refine_min_h": 1e9}),
    "narrow_headings": ("headings -3..+3 only, the pre-v2 set", {"rotations": (-3.0, -1.5, 0.0, 1.5, 3.0)}),
    "single_resolution": ("no two-resolution near search", {"search_gsd": 0.0}),
}


def run_variant(name, overrides, rows, images, camera, Localizer, gate_mod):
    kw = dict(map_dir=os.path.join(ROOT, "data", "x", "map"),
              models_dir=os.path.join(ROOT, "models"),
              preprocess_dir=os.path.join(ROOT, "preprocess"),
              dem_dir=os.path.join(ROOT, "models", "dem"),
              area_radius_m=0.0,          # the near path, as the graded run took
              time_budget=None)
    gate_off = overrides.pop("_gate", None) == "off"
    if "_dem" in overrides:
        overrides.pop("_dem")
        kw["dem_dir"] = os.path.join(ROOT, "nonexistent-dem")
    kw.update(overrides)

    saved = None
    if gate_off:                      # accept anything the dense stage produced
        saved = gate_mod.SHIPPED
        gate_mod.SHIPPED = gate_mod.GateParams(min_score=-1.0, crop_max_m=float("inf"),
                                               mode="or", sure_score=-1.0)
    try:
        loc = Localizer(**kw).load()
        out = []
        for i, row in enumerate(rows, 1):
            t0 = time.monotonic()
            try:
                fix = loc.localize_one(os.path.join(images, row["filename"]), row)
            except Exception as exc:                 # noqa: BLE001
                log(f"  {row['filename']}: raised {exc!r}")
                fix = None
            dt = time.monotonic() - t0
            if fix is None:
                out.append(dict(answered=False, points=0, err=None, sec=dt))
            else:
                e = error_m(fix, row)
                out.append(dict(answered=True, points=camera.points_for_error(e, row),
                                err=e, sec=dt))
            if i % 100 == 0:
                log(f"    {i}/{len(rows)}")
    finally:
        if saved is not None:
            gate_mod.SHIPPED = saved
    return out


def summarise(res):
    n = len(res)
    ans = [r for r in res if r["answered"]]
    errs = sorted(r["err"] for r in ans)
    sec = sorted(r["sec"] for r in res)
    pts = sum(r["points"] for r in res)
    return dict(frames=n, answered=len(ans), availability=round(len(ans) / n, 4) if n else 0,
                points=pts, accuracy=round(pts / (10 * n), 4) if n else 0,
                final_score_60=round(60 * max(0.0, pts / (10 * n)), 2) if n else 0,
                beyond_8sigma=sum(1 for r in ans if r["points"] < 0),
                median_error_m=round(statistics.median(errs), 2) if errs else None,
                p90_error_m=round(errs[int(0.9 * len(errs))], 2) if errs else None,
                max_error_m=round(max(errs), 2) if errs else None,
                latency_median_s_native=round(statistics.median(sec), 3) if sec else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=os.path.join(ROOT, "data", "x", "images"))
    ap.add_argument("--limit", type=int, default=0, help="frames per variant (0 = all)")
    ap.add_argument("--out", default=os.path.join(ROOT, "evidence", "ablation_study.csv"))
    ap.add_argument("--only", default="", help="comma-separated variant names")
    args = ap.parse_args()

    from geoloc import camera
    from geoloc import gate as gate_mod
    from geoloc.dense import device
    from geoloc.locate import Localizer

    with open(os.path.join(args.dataset, "metadata.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    if args.limit:
        rows = rows[: args.limit]
    images = os.path.join(args.dataset, "images")
    dev = device()
    hw = (f"x86 development PC in-process, geoloc.dense.device()={dev}. NOT the graded run: "
          f"not through the container, not emulated arm64, not a Jetson Orin. The latency "
          f"column here is native-GPU and is NOT comparable to the graded run -- the graded "
          f"run's per-image latency is evidence/runtime_profile.csv (median 13.2 s, emulated "
          f"arm64 CPU). Accuracy columns ARE comparable: the baseline reproduces the graded "
          f"run's conditions.")
    log(f"ablation_v2: {len(rows)} frames, device {dev}")

    want = [v.strip() for v in args.only.split(",") if v.strip()] or list(VARIANTS)
    out_rows, base = [], None

    # Row 0: the submitted run itself, read from its own score.json. It is the
    # only row measured through the container, and the only row whose latency
    # is a graded number. The native rows below cannot reproduce it -- on a GPU
    # the per-image deadline never binds, so frames the graded run declined for
    # running out of time are answered here. That difference is a finding, not
    # an inconsistency, and it is why this row is present.
    import json as _json
    g = _json.load(open(os.path.join(ROOT, "evidence", "score.json")))
    gs = _json.load(open(os.path.join(ROOT, "evidence", "summary.json")))
    out_rows.append(dict(
        component="graded_run", variant="the submitted freeze through evaluate.py --submission",
        frames=g["images"], answered=int(round(g["overall"]["availability"] * g["images"])),
        availability=round(g["overall"]["availability"], 4), accuracy=g["accuracy"],
        final_score_60=round(g["final_score_60"], 2),
        beyond_8sigma=sum(1 for i in g["per_image"] if i["points"] < 0),
        median_error_m=round(g["overall"]["median_error_m"], 2),
        p90_error_m=round(g["overall"]["p90_error_m"], 2),
        max_error_m=round(max(i["error_m"] for i in g["per_image"] if i["points"] > 0), 2),
        latency_median_s_native=None,
        hardware=("frozen arm64 image under QEMU, --cpu, no GPU reachable. THIS IS THE GRADED "
                  "RUN: its latency is evidence/runtime_profile.csv, median 13.2 s, and is the "
                  "only latency figure in this file that means anything for the submission."),
        note=("Reference. The rows below are NOT this run: they are in-process re-runs on a GPU, "
              f"so their latency is unrelated and their baseline answers more frames (the {gs['late']+6} "
              "declines here were checks that ran out of the 22 s budget under emulation, which "
              "never happens at native speed). Compare the native rows with each OTHER.")))
    for name in want:
        desc, ov = VARIANTS[name]
        log(f"ablation_v2: {name}")
        s = summarise(run_variant(name, dict(ov), rows, images, camera, Localizer, gate_mod))
        if name == "baseline":
            base = s
        delta = "" if base is None or name == "baseline" else \
            f"{s['accuracy'] - base['accuracy']:+.4f} accuracy vs baseline"
        out_rows.append(dict(component=name, variant=desc, hardware=hw,
                             note=delta or "reference row for every other row", **s))
        log(f"  -> accuracy {s['accuracy']}  answered {s['answered']}/{s['frames']}  "
            f"beyond_8sigma {s['beyond_8sigma']}  median {s['latency_median_s_native']}s")

    cols = ["component", "variant", "frames", "answered", "availability", "accuracy",
            "final_score_60", "beyond_8sigma", "median_error_m", "p90_error_m",
            "max_error_m", "latency_median_s_native", "hardware", "note"]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in out_rows:
            w.writerow({k: r.get(k) for k in cols})
    log(f"ablation_v2: wrote {args.out}")
    print(json.dumps(out_rows, indent=1)[:400])
    return 0


if __name__ == "__main__":
    sys.exit(main())
