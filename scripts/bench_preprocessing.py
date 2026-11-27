#!/usr/bin/env python3
"""Per-frame latency of the preprocessing chain (run on the Jetson, inside the image).

    python3 scripts/bench_preprocessing.py [--images DIR] [--n 50] [--warmup 5] [--half] [--tta]

Uses the 16-bit PNGs in --images if given, else synthetic 320x256 uint16 frames.
Prints model-load time, then mean / median / p95 / max ms per frame for each stage and in total.
The serve limit is 30 s per image (kit/interface/SPEC.md), so this chain must use a small share of it.
Weights are read from $PREP_MODELS (default /data/models/preprocessing).
"""
import argparse
import glob
import os
import statistics as st
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from preprocessing.thermal_prep import ThermalPrep  # noqa: E402


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def frames(folder, n):
    if folder:
        paths = sorted(glob.glob(os.path.join(folder, "*.png")))[:n]
        return [cv2.imread(p, cv2.IMREAD_UNCHANGED) for p in paths]
    rng = np.random.default_rng(0)
    return [(rng.normal(30000, 400, (256, 320))).clip(0, 65535).astype(np.uint16) for _ in range(n)]


def report(name, ms):
    ms = sorted(ms)
    p95 = ms[min(len(ms) - 1, int(0.95 * len(ms)))]
    print(f"{name:<12} mean {st.mean(ms):8.2f}  median {st.median(ms):8.2f}  p95 {p95:8.2f}  max {ms[-1]:8.2f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--tta", action="store_true")
    a = ap.parse_args()
    t = time.perf_counter()
    prep = ThermalPrep(half=a.half, tta=a.tta)
    sync()
    print(f"device {prep.dev}, half={prep.half}, tta={a.tta}, load {time.perf_counter() - t:.2f} s")
    imgs = frames(a.images, a.n + a.warmup)
    for im in imgs[:a.warmup]:
        prep(im)
    cols = {"devignette": [], "destripe": [], "restore": [], "total": []}
    for im in imgs[a.warmup:]:
        x = im.astype(np.float32)
        dn = prep.day_night(x)
        sync(); t0 = time.perf_counter()
        x = prep.devignette(x, dn)
        t1 = time.perf_counter()
        x = prep.destripe(x)
        t2 = time.perf_counter()
        prep.restore(x)
        sync(); t3 = time.perf_counter()
        cols["devignette"].append((t1 - t0) * 1e3)
        cols["destripe"].append((t2 - t1) * 1e3)
        cols["restore"].append((t3 - t2) * 1e3)
        cols["total"].append((t3 - t0) * 1e3)
    for k, v in cols.items():
        report(k, v)


if __name__ == "__main__":
    main()
