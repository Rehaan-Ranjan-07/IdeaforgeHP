#!/usr/bin/env python3
"""Local stand-in for the organisers' harness (until the updated kit is published): drive `code/run serve` exactly as the protocol says,
time READY and every answer, enforce the 30 s limit, score with the organisers' points formula, and print latency and accuracy by altitude.

    python run_eval.py --code /data/code --data /data --meta metadata_eval_like.csv --truth truth.csv --images <all frames dir> [--n 100]

For each row: ONE image is copied into <data>/dataset/images (removed afterwards), the row is sent on stdin, the clock runs from the send until
the line `RESULT,<filename>,...` arrives. Late (> 30 s) answers count as no_match, as in the evaluation. The truth is read only here, after the fact.
"""
import argparse
import csv
import math
import os
import queue
import shutil
import subprocess
import sys
import threading
import time

import numpy as np

BANDS = [(100, 250), (250, 500), (500, 1000), (1000, 1500), (1500, 3100)]
LIMIT_S = 30.0


def geodesic_m(lat1, lon1, lat2, lon2):
    try:
        from pyproj import Geod
        return Geod(ellps="WGS84").inv(lon1, lat1, lon2, lat2)[2]
    except Exception:                                                  # noqa: BLE001  (haversine: within ~0.3% of WGS84)
        p1, p2 = math.radians(lat1), math.radians(lat2)
        a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
        return 2 * 6371008.8 * math.asin(math.sqrt(a))


def points(err_m, alt, fx):
    gsd = max(alt, 100.0) / fx
    sig = math.hypot(8.0, 3.0 * gsd)
    s = err_m / sig
    return 10 if s <= 1 else 6 if s <= 2 else 3 if s <= 4 else 0 if s <= 8 else -20


def rss_mb(pid):
    try:
        import psutil
        p = psutil.Process(pid)
        return (p.memory_info().rss + sum(c.memory_info().rss for c in p.children(recursive=True))) / 2 ** 20
    except Exception:                                                  # noqa: BLE001
        return float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", required=True, help="folder holding the `run` file")
    ap.add_argument("--data", required=True, help="the /data root (map, models, preprocess, dataset live here)")
    ap.add_argument("--meta", required=True, help="evaluation-like metadata (no truth columns)")
    ap.add_argument("--truth", default="", help="truth.csv (filename, lat, lon); omit to skip scoring")
    ap.add_argument("--images", required=True, help="folder with all frames")
    ap.add_argument("--n", type=int, default=0, help="send about n rows, spread evenly over the file (0 = all)")
    ap.add_argument("--out", default="results_local.csv")
    ap.add_argument("--ready-timeout", type=float, default=600.0)
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.meta, newline="", encoding="utf-8")))
    header_line = open(a.meta, encoding="utf-8").readline().rstrip("\r\n")
    if a.n and a.n < len(rows):
        step = len(rows) / a.n
        rows = [rows[int(i * step)] for i in range(a.n)]
    truth = {r["filename"]: (float(r["lat"]), float(r["lon"])) for r in csv.DictReader(open(a.truth, newline=""))} if a.truth else {}
    img_dir = os.path.join(a.data, "dataset", "images")
    os.makedirs(img_dir, exist_ok=True)
    for f in os.listdir(img_dir):
        os.remove(os.path.join(img_dir, f))
    env = dict(os.environ, GEOLOC_DATA_ROOT=a.data)
    err_path = os.path.splitext(a.out)[0] + ".serve.stderr.log"
    t_launch = time.time()
    proc = subprocess.Popen([a.python, os.path.join(a.code, "run"), "serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=open(err_path, "w"), text=True, bufsize=1, env=env)
    lines = queue.Queue()

    def reader():
        for l in proc.stdout:
            lines.put(l.rstrip("\r\n"))
        lines.put(None)
    threading.Thread(target=reader, daemon=True).start()

    # ---- READY
    ready_s = None
    while time.time() - t_launch < a.ready_timeout:
        try:
            l = lines.get(timeout=1.0)
        except queue.Empty:
            continue
        if l is None:
            sys.exit(f"serve exited before READY (see {err_path})")
        if l.strip() == "READY":
            ready_s = time.time() - t_launch
            break
    if ready_s is None:
        proc.kill()
        sys.exit(f"no READY within {a.ready_timeout:.0f} s (see {err_path})")
    print(f"READY after {ready_s:.0f} s (limit 600 s)", flush=True)
    proc.stdin.write(header_line + "\n")
    proc.stdin.flush()

    # ---- rows
    recs = []
    for i, r in enumerate(rows):
        name = r["filename"]
        for f in os.listdir(img_dir):
            os.remove(os.path.join(img_dir, f))
        shutil.copy(os.path.join(a.images, name), os.path.join(img_dir, name))
        line = ",".join(r[k] for k in r.keys())
        t0 = time.perf_counter()
        proc.stdin.write(line + "\n")
        proc.stdin.flush()
        res = None
        while True:
            left = LIMIT_S + 30.0 - (time.perf_counter() - t0)         # keep reading a little past the limit to stay in step
            if left <= 0:
                break
            try:
                l = lines.get(timeout=min(1.0, left))
            except queue.Empty:
                if proc.poll() is not None:
                    break
                continue
            if l is None:
                break
            if l.startswith(f"RESULT,{name},"):
                res = l.split(",")
                break
        dt = time.perf_counter() - t0
        late = res is None or dt > LIMIT_S
        status = "no_match" if (res is None or res[2] == "no_match" or late) else "match"
        lat = lon = conf = float("nan")
        if status == "match":
            lat, lon, conf = float(res[3]), float(res[4]), float(res[5])
        alt, fx = float(r["alt"]), float(r["cam_fx"])
        err = geodesic_m(lat, lon, *truth[name]) if (status == "match" and name in truth) else float("nan")
        pts = 0 if status == "no_match" else (points(err, alt, fx) if name in truth else float("nan"))
        recs.append(dict(filename=name, alt=alt, seconds=dt, status=status, late=late, lat=lat, lon=lon, confidence=conf, err_m=err, points=pts,
                         rss_mb=rss_mb(proc.pid)))
        if (i + 1) % 10 == 0 or i + 1 == len(rows):
            print(f"{i + 1}/{len(rows)}  last {dt:.1f} s", flush=True)
    try:
        proc.stdin.close()
        proc.wait(timeout=30)
    except Exception:                                                  # noqa: BLE001
        proc.kill()
    for f in os.listdir(img_dir):
        os.remove(os.path.join(img_dir, f))

    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(recs[0].keys()))
        w.writeheader()
        w.writerows(recs)

    # ---- tables
    def band_rows():
        yield "ALL", recs
        for lo, hi in BANDS:
            yield f"{lo}-{hi}", [r for r in recs if lo <= r["alt"] < hi]
    print(f"\nLATENCY (seconds per image, send -> RESULT), {len(recs)} images")
    print(f"{'band':>10} {'n':>4} {'min':>6} {'median':>7} {'mean':>6} {'p90':>6} {'max':>6}  late(>30s)")
    for lab, rs in band_rows():
        if rs:
            s = np.array([r["seconds"] for r in rs])
            print(f"{lab:>10} {len(rs):4d} {s.min():6.1f} {np.median(s):7.1f} {s.mean():6.1f} {np.percentile(s, 90):6.1f} {s.max():6.1f}  {sum(r['late'] for r in rs)}")
    if truth:
        print("\nACCURACY (organisers' points: +10/+6/+3/0/-20, no_match 0; score = points / (10 x images))")
        print(f"{'band':>10} {'n':>4} {'score':>7} {'answered':>9} {'wrong':>6}")
        for lab, rs in band_rows():
            if rs:
                p = np.array([r["points"] for r in rs], float)
                ans = sum(r["status"] == "match" for r in rs)
                print(f"{lab:>10} {len(rs):4d} {p.sum() / (10 * len(rs)):+7.3f} {ans / len(rs):9.1%} {int((p == -20).sum()):6d}")
    print(f"\nREADY {ready_s:.0f} s | peak process memory {np.nanmax([r['rss_mb'] for r in recs]):.0f} MB (needs psutil) | results -> {a.out}")


if __name__ == "__main__":
    main()
