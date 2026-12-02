#!/usr/bin/env python3
"""Turn per-frame development runs into the mid-term evidence numbers.

    python3 scripts/analyse_dev_run.py --metadata <dev>/metadata.csv \
        --run full=res500.json --run gate_demo=res200.json \
        [--ablation evidence/ablation_study.csv] [--failure]

Every number in `evidence/ablation_study.csv` and `evidence/failure_analysis.md`
comes from this script, so that a reviewer can regenerate them instead of
trusting the text. Standard library only: it runs in the test environment,
in the team image and on a Jetson alike.

Input, one of:
  * a per-frame JSON list from the development driver: each record has
    "f", "match", "reason", "err_m", "sigma_m", "points", "sec" and, when
    the dense stage ran, "score", "spread_m" and "gsd". The driver moves
    the search centre off the ground truth on purpose, because in the
    development set lat_sc IS the truth (CLAUDE.md).
  * a harness results.csv (filename,status,lat,lon,confidence). The errors
    are then recomputed here from the metadata. A results.csv cannot answer
    the "gate off" question: a refused frame carries no position, so the
    fix that the gate rejected is not in the file.

Scoring uses kit/harness/score.py itself -- the organisers' sigma, bands,
altitude bands and the accuracy definition -- never a local copy of them.

The tilt is the angle between the camera's optical axis and straight down.
The mount is nadir (code/geoloc/attitude: R_BC_PS), so that angle is
acos(cos(pitch) * cos(roll)) with pitch and roll normalised from the
metadata's [0, 360) range to +/-180 first.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "kit", "harness"))
import score as S   # noqa: E402  (the organisers' scoring, verbatim)


# ---------------------------------------------------------------- geometry
def norm180(deg) -> float:
    """[0, 360) or any range -> (-180, 180]."""
    x = float(deg) % 360.0
    return x - 360.0 if x > 180.0 else x


def tilt_deg(meta_row) -> float:
    """Off-nadir angle of the optical axis, in degrees."""
    c = (math.cos(math.radians(norm180(meta_row["pitch"])))
         * math.cos(math.radians(norm180(meta_row["roll"]))))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def quantile(values, p: float) -> float:
    v = sorted(values)
    return v[int(p * (len(v) - 1))] if v else float("nan")


# ------------------------------------------------------------------- input
def load_metadata(path):
    with open(path, newline="", encoding="utf-8") as f:
        return {r["filename"]: r for r in csv.DictReader(f)}


def load_run(path, meta):
    """-> [{name, match, err_m, sigma_m, points, sec, reason, score, spread_m, gsd}]."""
    recs = []
    if path.endswith(".json"):
        for r in json.load(open(path, encoding="utf-8")):
            err = r.get("err_m")
            err = float(err) if err is not None else float("nan")
            recs.append({
                "name": r["f"], "match": bool(r["match"]), "err_m": err,
                "points": int(r.get("points", 0)), "sec": float(r.get("sec", float("nan"))),
                "reason": r.get("reason", ""), "score": r.get("score"),
                "spread_m": r.get("spread_m"), "gsd": r.get("gsd"),
            })
    else:
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                name = r["filename"]
                m = meta[name]
                ok = r.get("status") == "match"
                err = float("nan")
                if ok:
                    try:
                        err = S.haversine_m(float(r["lat"]), float(r["lon"]),
                                            float(m["lat_gtruth"]), float(m["lon_gtruth"]))
                    except (TypeError, ValueError):
                        ok = False
                sig = S.sigma_m(float(m["alt"]), float(m["cam_fx"]))
                recs.append({
                    "name": name, "match": ok, "err_m": err,
                    "points": S.points(err, sig) if ok else S.NO_MATCH_POINTS,
                    "sec": float("nan"), "reason": "", "score": None,
                    "spread_m": None, "gsd": None,
                })
    for r in recs:
        m = meta[r["name"]]
        r["sigma_m"] = S.sigma_m(float(m["alt"]), float(m["cam_fx"]))
        r["alt"] = float(m["alt"])
        r["tilt"] = tilt_deg(m)
        r["alt_band"] = S.alt_band(r["alt"])
    return recs


# ----------------------------------------------------------------- metrics
def summarise(recs, gate: str):
    """gate='on': the run as it answered. gate='off': every fix answered."""
    n = len(recs)
    if gate == "on":
        used = [r for r in recs if r["match"]]
        pts = sum(S.points(r["err_m"], r["sigma_m"]) if r["match"] else S.NO_MATCH_POINTS
                  for r in recs)
    else:
        used = [r for r in recs if r["err_m"] == r["err_m"]]
        pts = sum(S.points(r["err_m"], r["sigma_m"]) for r in used)
    errs = sorted(r["err_m"] for r in used)
    acc = pts / (10 * n) if n else 0.0
    secs = [r["sec"] for r in recs if r["sec"] == r["sec"]]
    return {
        "frames": n,
        "answered": len(used),
        "points": pts,
        "accuracy": acc,
        "final_60": 60 * max(0.0, acc),
        "median_error_m": statistics.median(errs) if errs else float("nan"),
        "p90_error_m": quantile(errs, 0.9),
        "max_error_m": errs[-1] if errs else float("nan"),
        "within_1sigma": sum(1 for r in used if r["err_m"] <= r["sigma_m"]),
        "beyond_8sigma": sum(1 for r in used if r["err_m"] > 8 * r["sigma_m"]),
        "latency_median_s": statistics.median(secs) if secs else float("nan"),
        "bands": dict(Counter(S.points(r["err_m"], r["sigma_m"]) for r in used)),
    }


def print_run(name, recs):
    print(f"\n=== {name}: {len(recs)} frames " + "=" * 40)
    for gate in ("on", "off"):
        s = summarise(recs, gate)
        print(f"  gate {gate:<3} answered {s['answered']:>3}/{s['frames']}  "
              f"points {s['points']:>5}  accuracy {s['accuracy']:.4f}  final {s['final_60']:5.2f}/60  "
              f"median {s['median_error_m']:6.2f} m  p90 {s['p90_error_m']:6.2f} m  "
              f"max {s['max_error_m']:7.2f} m  >8sigma {s['beyond_8sigma']}  "
              f"latency median {s['latency_median_s']:.2f} s")
        print(f"            bands {dict(sorted(s['bands'].items()))}")
    refused = [r for r in recs if not r["match"]]
    answered = [r for r in recs if r["match"]]
    if refused:
        print(f"  refusals {len(refused)}  reasons {dict(Counter(r['reason'] for r in refused))}")
        for label, group in (("answered", answered), ("refused", refused)):
            print(f"    {label:<9} tilt  median {statistics.median([r['tilt'] for r in group]):5.1f} deg"
                  f"  p25 {quantile([r['tilt'] for r in group], .25):5.1f}"
                  f"  p75 {quantile([r['tilt'] for r in group], .75):5.1f}"
                  f"  max {max(r['tilt'] for r in group):5.1f}")
            print(f"    {label:<9} alt   median {statistics.median([r['alt'] for r in group]):6.1f} m"
                  f"  min {min(r['alt'] for r in group):6.1f}  max {max(r['alt'] for r in group):6.1f}")
        print("    refusal rate by 50 m altitude band:")
        for lo in range(100, 400, 50):
            sub = [r for r in recs if lo <= r["alt"] < lo + 50]
            if sub:
                nref = sum(1 for r in sub if not r["match"])
                print(f"      {lo:3d}-{lo + 50:3d} m  n={len(sub):3d}  refused {nref:3d}"
                      f"  ({100 * nref / len(sub):5.1f}%)  median tilt "
                      f"{statistics.median([r['tilt'] for r in sub]):4.1f} deg")
        print("    refusal rate by 5 deg tilt band:")
        for lo in range(0, 25, 5):
            sub = [r for r in recs if lo <= r["tilt"] < lo + 5]
            if sub:
                nref = sum(1 for r in sub if not r["match"])
                print(f"      {lo:2d}-{lo + 5:2d} deg  n={len(sub):3d}  refused {nref:3d}"
                      f"  ({100 * nref / len(sub):5.1f}%)")
        caught = [r for r in refused if r["err_m"] == r["err_m"] and r["err_m"] > 8 * r["sigma_m"]]
        print(f"    catastrophic fixes (>8 sigma) the gate refused: {len(caught)}")
    print("  by score.py altitude band:")
    for band in sorted({r["alt_band"] for r in recs}):
        sub = [r for r in recs if r["alt_band"] == band]
        ans = [r for r in sub if r["match"]]
        e = sorted(r["err_m"] for r in ans)
        print(f"    {band:<12} n={len(sub):3d}  availability {100 * len(ans) / len(sub):5.1f}%"
              f"  points {sum(r['points'] for r in sub):5d}"
              f"  median {statistics.median(e) if e else float('nan'):6.2f} m"
              f"  p90 {quantile(e, .9):6.2f} m")
    if any(r["score"] is not None for r in recs):
        a = [r["score"] for r in answered if r["score"] is not None]
        b = [r["score"] for r in refused if r["score"] is not None]
        print(f"  correlation score: answered median {statistics.median(a):.3f}"
              + (f" | refused median {statistics.median(b):.3f}" if b else ""))
        a = [r["spread_m"] for r in answered if r["spread_m"] is not None]
        b = [r["spread_m"] for r in refused if r["spread_m"] is not None]
        if a:
            print(f"  crop spread: answered median {statistics.median(a):.1f} m"
                  + (f" | refused median {statistics.median(b):.1f} m" if b else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata", required=True, help="the development set's metadata.csv")
    ap.add_argument("--run", action="append", default=[], metavar="NAME=PATH",
                    help="a per-frame JSON or a harness results.csv; repeatable")
    ap.add_argument("--ablation", help="also write the gate-on/gate-off rows to this CSV")
    args = ap.parse_args()

    meta = load_metadata(args.metadata)
    runs = {}
    for spec in args.run:
        name, _, path = spec.partition("=")
        runs[name or os.path.basename(path)] = load_run(path, meta)
    if not runs:
        ap.error("give at least one --run NAME=PATH")

    for name, recs in runs.items():
        print_run(name, recs)

    if args.ablation:
        cols = ["run", "gate", "frames", "answered", "points", "accuracy", "final_60",
                "median_error_m", "p90_error_m", "max_error_m", "within_1sigma",
                "beyond_8sigma", "latency_median_s"]
        with open(args.ablation, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, cols)
            w.writeheader()
            for name, recs in runs.items():
                for gate in ("on", "off"):
                    s = summarise(recs, gate)
                    w.writerow({"run": name, "gate": gate,
                                **{k: (round(v, 4) if isinstance(v, float) else v)
                                   for k, v in s.items() if k in cols}})
        print(f"\nwrote {args.ablation}")


if __name__ == "__main__":
    main()
