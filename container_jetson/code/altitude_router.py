#!/usr/bin/env python3
"""Altitude router: sends each frame to the high- or low-altitude pipeline.

Rule: alt >= ALT_SPLIT_M -> high, else low. `alt` is the metadata column "UAV altitude above the take-off point,
meters" (interface/metadata.schema.json); a missing or non-numeric alt goes to FALLBACK.

Env: GEOLOC_ALT_SPLIT_M (default 750.0; was 500.0 up to router 1.0.x: the low-altitude pipeline F'' now answers frames below 750 m, the high-altitude one from 750 m up), GEOLOC_ALT_FALLBACK ("high" or "low").

Each pipeline module (`pipeline_high`, `pipeline_low`) exposes load() -> state and
localize_one(image_path, meta, state) -> (lat, lon, confidence) or None. A missing module becomes a no_match stub.

Offline split of a dev set into <out_dir>/high/ and <out_dir>/low/ (metadata.csv + symlinked images/):
    python3 altitude_router.py <dataset_dir> <out_dir> [--split 300]
"""
import csv
import importlib
import os
import sys
import time

__version__ = "1.2.0"

HIGH, LOW = "high", "low"
ALT_SPLIT_M = float(os.environ.get("GEOLOC_ALT_SPLIT_M", "750.0"))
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
    """Placeholder for a missing pipeline: always no_match."""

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
        if e.name != module_name:  # module exists but one of its imports is missing
            raise
        log(f"{module_name} not found, its frames answer no_match")
        return _Stub(module_name)


class AltitudeRouter:
    """Loads both pipelines once and dispatches each frame by altitude."""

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
    """Write <out_dir>/{high,low}/metadata.csv and image symlinks; return the row count per side."""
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
