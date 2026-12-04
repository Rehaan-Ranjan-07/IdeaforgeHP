#!/usr/bin/env python3
"""Altitude router: sends each frame to the high-altitude or the low-altitude pipeline.

Version 1.0.0 (2026-12-04)
Target: Jetson Orin NX, JetPack 6.x / L4T R36.4, Ubuntu 22.04, Python 3.10 (image uav-geoloc-base:jp6-arm64).
Dependencies: Python standard library only. No third-party packages, so nothing to pin in requirements.txt.
Checked on Python 3.10.12 in uav-geoloc-base:jp6-arm64 (arm64, qemu) and uav-geoloc-base:x86-twin.

Rule: alt >= ALT_SPLIT_M  -> high pipeline,  alt < ALT_SPLIT_M -> low pipeline.
`alt` is the metadata column "UAV altitude above the take-off point, meters"
(interface/metadata.schema.json). A row whose alt is missing or not a number
goes to FALLBACK (default "high").

Settings (environment variables, so the threshold can be tuned without a code change):
    GEOLOC_ALT_SPLIT_M     threshold in metres            (default 300.0, PLACEHOLDER: tune on the dev set)
    GEOLOC_ALT_FALLBACK    "high" or "low" for a bad alt  (default "high")

Pipelines
---------
Each pipeline is a module with the same two functions as code/run:
    load() -> state
    localize_one(image_path, meta, state) -> (lat, lon, confidence) or None
The router imports `pipeline_high` and `pipeline_low` from this folder. A module
that does not exist yet is a stub that answers None (no_match), so the high
pipeline can be built and scored alone first.

Use in code/run:
    import altitude_router
    def load():                                   return altitude_router.AltitudeRouter()
    def localize_one(image_path, meta, router):   return router.localize_one(image_path, meta)

Offline split of a dev set (to evaluate each pipeline on its own frames):
    python3 altitude_router.py <dataset_dir> <out_dir> [--split 300]
writes <out_dir>/high/ and <out_dir>/low/, each with metadata.csv and images/
(symlinks), in the dataset layout the harness expects.
"""
import csv
import importlib
import os
import sys
import time

__version__ = "1.0.0"

HIGH, LOW = "high", "low"
ALT_SPLIT_M = float(os.environ.get("GEOLOC_ALT_SPLIT_M", "300.0"))
FALLBACK = os.environ.get("GEOLOC_ALT_FALLBACK", HIGH)
if FALLBACK not in (HIGH, LOW):
    sys.exit(f"GEOLOC_ALT_FALLBACK must be '{HIGH}' or '{LOW}', got {FALLBACK!r}")


def log(msg):
    print(f"[altitude_router] {msg}", file=sys.stderr, flush=True)


def route(meta, split_m=ALT_SPLIT_M, fallback=FALLBACK):
    """Return "high" or "low" for one metadata row (dict of strings or numbers)."""
    try:
        alt = float(meta["alt"])
    except (KeyError, TypeError, ValueError):
        return fallback
    if alt != alt:  # NaN
        return fallback
    return HIGH if alt >= split_m else LOW


class _Stub:
    """Stands in for a pipeline that is not written yet: always no_match."""

    def __init__(self, name):
        self.__name__ = name

    def load(self):
        return None

    def localize_one(self, image_path, meta, state):
        return None


def _import_pipeline(module_name):
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as e:
        if e.name != module_name:  # the module exists but one of its imports is missing: a real error
            raise
        log(f"{module_name} not found, its frames answer no_match")
        return _Stub(module_name)


class AltitudeRouter:
    """Loads both pipelines once (before READY) and dispatches each frame by altitude."""

    def __init__(self, high=None, low=None, split_m=ALT_SPLIT_M, fallback=FALLBACK):
        self.split_m = split_m
        self.fallback = fallback
        self.pipelines = {
            HIGH: high if high is not None else _import_pipeline("pipeline_high"),
            LOW: low if low is not None else _import_pipeline("pipeline_low"),
        }
        self.states = {}
        for name, mod in self.pipelines.items():
            t0 = time.time()
            self.states[name] = mod.load()
            log(f"{name}: loaded {getattr(mod, '__name__', mod)} in {time.time() - t0:.1f} s")
        self.counts = {HIGH: 0, LOW: 0}
        log(f"split at alt >= {self.split_m:g} m -> high, else low; bad alt -> {self.fallback}")

    def route(self, meta):
        return route(meta, self.split_m, self.fallback)

    def localize_one(self, image_path, meta):
        which = self.route(meta)
        self.counts[which] += 1
        log(f"{meta.get('filename', image_path)}: alt={meta.get('alt')} -> {which}")
        return self.pipelines[which].localize_one(image_path, meta, self.states[which])


def split_dataset(dataset_dir, out_dir, split_m=ALT_SPLIT_M, fallback=FALLBACK):
    """Write <out_dir>/{high,low}/metadata.csv and images/ symlinks. Returns the row count per side."""
    src_meta = os.path.join(dataset_dir, "metadata.csv")
    src_imgs = os.path.abspath(os.path.join(dataset_dir, "images"))
    with open(src_meta, newline="") as f:
        reader = csv.DictReader(f)
        header, rows = reader.fieldnames, list(reader)
    counts = {}
    for side in (HIGH, LOW):
        side_rows = [r for r in rows if route(r, split_m, fallback) == side]
        counts[side] = len(side_rows)
        img_dir = os.path.join(out_dir, side, "images")
        os.makedirs(img_dir, exist_ok=True)
        with open(os.path.join(out_dir, side, "metadata.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=header)
            w.writeheader()
            w.writerows(side_rows)
        for r in side_rows:
            dst = os.path.join(img_dir, r["filename"])
            if not os.path.lexists(dst):
                os.symlink(os.path.join(src_imgs, r["filename"]), dst)
    return counts


def main(argv):
    import argparse

    ap = argparse.ArgumentParser(description="Split a dataset into high/low-altitude subsets.")
    ap.add_argument("dataset_dir", help="folder with metadata.csv and images/")
    ap.add_argument("out_dir", help="writes out_dir/high and out_dir/low")
    ap.add_argument("--split", type=float, default=ALT_SPLIT_M, help=f"threshold in metres (default {ALT_SPLIT_M:g})")
    ap.add_argument("--fallback", choices=(HIGH, LOW), default=FALLBACK, help="side for a missing or bad alt")
    a = ap.parse_args(argv)
    counts = split_dataset(a.dataset_dir, a.out_dir, a.split, a.fallback)
    print(f"alt >= {a.split:g} m: {counts[HIGH]} high, {counts[LOW]} low -> {a.out_dir}")


if __name__ == "__main__":
    main(sys.argv[1:])
