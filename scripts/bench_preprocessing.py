#!/usr/bin/env python3
"""Per-frame latency of the whole preprocessing chain, with a live terminal monitor.

    python3 scripts/bench_preprocessing.py [--images DIR] [--meta metadata.csv] [--dem TIF_OR_DIR]
                                           [--n 50] [--warmup 5] [--half] [--tta] [--no-net]
                                           [--no-monitor] [--csv out.csv]

Chain per frame (code/preprocessing):
    thermal_prep   day/night, devignette, destripe, Restormer denoise      (raw sensor grid)
    dem_block      heights + gate, relief, remap tables, one remap          (undistort + resolution
                   matching + DEM terrain ortho are a single remap in DemBlock.process)

Inputs
  --images   folder of 16-bit PNGs (320x256). Default: synthetic frames.
  --meta     metadata.csv; row i is used for image i (cycled). Default: one synthetic nadir row.
  --dem      GeoTIFF tile or folder of tiles. Default: a SYNTHETIC analytic DEM, so the DEM lookup
             cost is not representative; the report says so. Pass the real tiles for real numbers.
  --no-net   skip the Restormer (sensor corrections + DEM block only).

The live monitor redraws on stderr when it is a terminal (progress bar, rate, ETA, per-stage
last/mean/median/p95/max, a sparkline of the total, and the share of the 30 s per-image limit in
kit/interface/SPEC.md). Without a terminal, or with --no-monitor, it prints a line every 10 frames.
The final table goes to stdout. Weights are read from $PREP_MODELS (default /data/models/preprocessing).
"""
import argparse
import csv
import glob
import os
import statistics as st
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from preprocessing.dem_block import DemBlock, DemGate  # noqa: E402
from preprocessing.thermal_prep import ThermalPrep  # noqa: E402

LIMIT_MS = 30_000.0  # serve time limit per image (SPEC.md section 3)
STAGES = ["day_night", "devignette", "destripe", "restore", "dem_block", "total"]
SPARK = "▁▂▃▄▅▆▇█"

SYNTH_META = dict(alt=900.0, lat_sc=19.02, lon_sc=73.01, yaw=30.0, pitch=2.0, roll=0.0,
                  cam_fx=400.0, cam_fy=400.0, cam_cx=160.0, cam_cy=128.0, cam_k1=0.01, cam_k2=0.0,
                  cam_k3=0.0, cam_p1=0.0, cam_p2=0.0, alt_takeoff_pt_dem=500.0)


class SyntheticDEM:
    """Gentle slope plus a ridge, metres. Stand-in when no tiles are given."""

    def height(self, lat, lon):
        return 500 + 40 * (np.asarray(lat, float) - 19.0) * 100 + 15 * np.sin(np.asarray(lon, float) * 800)


def make_block(dem):
    if dem:
        return DemBlock(dem, "dsm"), "real"
    blk = DemBlock.__new__(DemBlock)
    blk.dem, blk.gate, blk.takeoff_latlon = SyntheticDEM(), DemGate(), None
    blk.mo, blk.bore, blk.step, blk._warned = 60.0, (0.0, 0.0, 0.0), 8, set()
    return blk, "synthetic"


def load_frames(folder, n):
    if folder:
        paths = sorted(glob.glob(os.path.join(folder, "*.png")))[:n]
        if not paths:
            sys.exit(f"no PNG files in {folder}")
        return [(os.path.basename(p), cv2.imread(p, cv2.IMREAD_UNCHANGED)) for p in paths]
    rng = np.random.default_rng(0)
    return [(f"synthetic_{i}", rng.normal(30000, 400, (256, 320)).clip(0, 65535).astype(np.uint16))
            for i in range(n)]


def load_meta(path):
    if not path:
        return None
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {r["filename"]: {k: float(v) for k, v in r.items() if k != "filename" and v not in ("", None)}
            for r in rows}, rows


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def process_frame(prep, blk, img16, meta):
    """Run one frame stage by stage; returns {stage: ms}. Mirrors ThermalPrep.__call__."""
    ms = {}
    x = img16.astype(np.float32)
    sync(); t = time.perf_counter()
    dn = prep.day_night(x)
    t1 = time.perf_counter(); ms["day_night"] = (t1 - t) * 1e3
    if prep.do_vig:
        x = prep.devignette(x, dn)
    t2 = time.perf_counter(); ms["devignette"] = (t2 - t1) * 1e3
    if prep.do_str:
        x = prep.destripe(x)
    t3 = time.perf_counter(); ms["destripe"] = (t3 - t2) * 1e3
    if prep.net is not None:
        x = prep.restore(x)
    sync(); t4 = time.perf_counter(); ms["restore"] = (t4 - t3) * 1e3
    x = (x - x.min() + 1.0).astype(np.float32)
    t5 = time.perf_counter()
    out = blk.process(x, meta)
    t6 = time.perf_counter(); ms["dem_block"] = (t6 - t5) * 1e3
    ms["total"] = (t6 - t) * 1e3
    return ms, out["mode"]


def pct(v, p):
    s = sorted(v)
    return s[min(len(s) - 1, int(p * len(s)))]


def fmt_t(s):
    return f"{int(s) // 60}:{int(s) % 60:02d}"


def spark(v, width=48):
    v = v[-width:]
    lo, hi = min(v), max(v)
    return "".join(SPARK[int((x - lo) / (hi - lo) * 7)] if hi > lo else SPARK[0] for x in v)


class Monitor:
    """Live dashboard on stderr (ANSI), or a line every 10 frames when not a terminal."""

    def __init__(self, enabled, title, total, warmup):
        self.live = enabled and sys.stderr.isatty()
        self.title, self.total, self.warmup, self.lines = title, total, warmup, 0
        self.t0 = time.perf_counter()

    def update(self, done, phase, cols, modes):
        if not self.live:
            if done and done % 10 == 0 and cols["total"]:
                print(f"[{phase}] {done}/{self.total}  total mean {st.mean(cols['total']):.1f} ms",
                      file=sys.stderr, flush=True)
            return
        el = time.perf_counter() - self.t0
        frac = done / self.total if self.total else 1.0
        rate = done / el if el > 0 else 0.0
        eta = (self.total - done) / rate if rate > 0 else 0.0
        bar = "█" * int(frac * 30) + "░" * (30 - int(frac * 30))
        out = [f"\033[1m{self.title}\033[0m",
               f"[{bar}] {done}/{self.total} {frac * 100:3.0f}%  {phase}  elapsed {fmt_t(el)}  "
               f"eta {fmt_t(eta)}  {rate:.2f} frames/s",
               f"{'stage':<11}{'last':>9}{'mean':>9}{'median':>9}{'p95':>9}{'max':>9}  (ms)"]
        for k in STAGES:
            v = cols[k]
            if v:
                out.append(f"{k:<11}{v[-1]:9.2f}{st.mean(v):9.2f}{st.median(v):9.2f}{pct(v, .95):9.2f}{max(v):9.2f}")
            else:
                out.append(f"{k:<11}{'-':>9}")
        if cols["total"]:
            share = st.mean(cols["total"]) / LIMIT_MS * 100
            out.append(f"mean total = {share:.2f}% of the 30 s per-image limit; "
                       f"slowest {max(cols['total']):.1f} ms")
            out.append("total ms " + spark(cols["total"]))
            if modes:
                out.append("dem modes " + ", ".join(f"{m}: {modes.count(m)}" for m in sorted(set(modes))))
        w = os.get_terminal_size(sys.stderr.fileno()).columns if sys.stderr.isatty() else 100
        if self.lines:
            sys.stderr.write(f"\033[{self.lines}F")
        for ln in out:
            sys.stderr.write("\033[2K" + ln[: w + 20] + "\n")
        self.lines = len(out)
        sys.stderr.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--images")
    ap.add_argument("--meta")
    ap.add_argument("--dem")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--no-net", action="store_true", help="skip the Restormer")
    ap.add_argument("--no-monitor", action="store_true")
    ap.add_argument("--csv", help="write one row per frame (ms per stage)")
    a = ap.parse_args()

    t = time.perf_counter()
    prep = ThermalPrep(restormer_ckpt=None if a.no_net else os.path.join(
        os.environ.get("PREP_MODELS", "/data/models/preprocessing"), "restormer_thermal_merged.pth"),
        half=a.half, tta=a.tta)
    blk, dem_kind = make_block(a.dem)
    sync()
    load_s = time.perf_counter() - t
    frames = load_frames(a.images, a.n + a.warmup)
    metas = load_meta(a.meta)
    n_total = len(frames)

    def meta_for(i, name):
        if metas is None:
            return SYNTH_META
        by_name, rows = metas
        return by_name.get(name) or {k: float(v) for k, v in rows[i % len(rows)].items()
                                     if k != "filename" and v not in ("", None)}

    title = (f"preprocessing bench | device {prep.dev} | half={prep.half} tta={a.tta} | "
             f"net={'off' if prep.net is None else 'on'} | DEM {dem_kind} | load {load_s:.1f} s")
    print(title, file=sys.stderr, flush=True)
    mon = Monitor(not a.no_monitor, title, n_total, a.warmup)
    cols = {k: [] for k in STAGES}
    modes, rows_out = [], []
    for i, (name, im) in enumerate(frames):
        ms, mode = process_frame(prep, blk, im, meta_for(i, name))
        if i >= a.warmup:
            for k in STAGES:
                cols[k].append(ms[k])
            modes.append(mode)
            rows_out.append(dict(filename=name, mode=mode, **{k: round(ms[k], 3) for k in STAGES}))
        mon.update(i + 1, "warm-up" if i < a.warmup else "timing", cols, modes)

    print(f"\nframes timed: {len(cols['total'])} (after {a.warmup} warm-up) | DEM: {dem_kind}"
          + ("  (synthetic: DEM lookup cost is NOT representative)" if dem_kind == "synthetic" else ""))
    print(f"{'stage':<11}{'mean':>10}{'median':>10}{'p95':>10}{'max':>10}  ms")
    for k in STAGES:
        v = cols[k]
        print(f"{k:<11}{st.mean(v):10.2f}{st.median(v):10.2f}{pct(v, .95):10.2f}{max(v):10.2f}")
    print(f"mean total = {st.mean(cols['total']) / LIMIT_MS * 100:.2f}% of the 30 s per-image limit")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["filename", "mode"] + STAGES)
            w.writeheader()
            w.writerows(rows_out)
        print(f"per-frame timings -> {a.csv}")


if __name__ == "__main__":
    main()
