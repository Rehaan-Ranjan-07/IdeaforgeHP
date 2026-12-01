"""Score results.csv with the method of the problem statement.

    python score.py results.csv metadata.csv [--ground-truth gt.csv] [--json out.json]

The ground truth comes from the lat_gtruth/lon_gtruth columns of
metadata.csv (development sets). It can also come from --ground-truth, a
CSV with filename,lat_gtruth,lon_gtruth (the blind set, for the organizers
only).

    sigma = sqrt(8^2 + (3 * GSD)^2) m,   GSD = max(alt, 100) / cam_fx
    error <= 1 sigma: +10 | <= 2: +6 | <= 4: +3 | <= 8: 0 | > 8: -20
    no match (or missing / malformed row): 0
    accuracy = points / (10 * images)
    final = 60 * max(0, accuracy)

If an error is exactly on a boundary, it gets the better band. The script
prints the availability, the points for each answer and the error
statistics for each altitude band. It also prints a bootstrap 95% interval
for the accuracy. Differences in this interval count as ties.
"""
import argparse
import csv
import json
import math
import random
import statistics
from collections import defaultdict

SIGMA_FLOOR_M = 8.0
GSD_FACTOR = 3.0
MIN_ALT_M = 100.0
BANDS = [(1, 10), (2, 6), (4, 3), (8, 0)]   # (upper bound in sigma, points)
FAR_POINTS = -20
NO_MATCH_POINTS = 0
ALT_BANDS_M = [300, 1000, 2000]             # report groups only
BOOTSTRAP = 2000


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6371008.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def sigma_m(alt, fx):
    gsd = max(alt, MIN_ALT_M) / fx
    return math.hypot(SIGMA_FLOOR_M, GSD_FACTOR * gsd)


def points(err, sigma):
    for k, pts in BANDS:
        if err <= k * sigma:
            return pts
    return FAR_POINTS


def alt_band(alt):
    lo = 0
    for hi in ALT_BANDS_M:
        if alt < hi:
            return f"{lo}-{hi} m"
        lo = hi
    return f">={lo} m"


def _fix(row):
    """(lat, lon) of a well-formed match row, else None (counts as no match)."""
    if not row or row.get("status") != "match":
        return None
    try:
        lat, lon = float(row["lat"]), float(row["lon"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    return lat, lon


def score(results_path, metadata_path, gt_path=None, seed=0):
    with open(metadata_path, newline="", encoding="utf-8") as f:
        meta = {r["filename"]: r for r in csv.DictReader(f)}
    if gt_path:
        with open(gt_path, newline="", encoding="utf-8") as f:
            gt = {r["filename"]: (float(r["lat_gtruth"]), float(r["lon_gtruth"])) for r in csv.DictReader(f)}
    else:
        gt = {n: (float(r["lat_gtruth"]), float(r["lon_gtruth"])) for n, r in meta.items()}
    res = {}
    try:
        with open(results_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                res.setdefault(r.get("filename"), r)   # first row wins
    except FileNotFoundError:
        pass

    per_image = []
    groups = defaultdict(lambda: {"n": 0, "answered": 0, "points": 0, "errors": []})
    for name, (glat, glon) in gt.items():
        m = meta[name]
        alt = float(m["alt"])
        sig = sigma_m(alt, float(m["cam_fx"]))
        g = groups[alt_band(alt)]
        g["n"] += 1
        fix = _fix(res.get(name))
        if fix is None:
            pts, err = NO_MATCH_POINTS, None
        else:
            err = haversine_m(fix[0], fix[1], glat, glon)
            pts = points(err, sig)
            g["answered"] += 1
            g["errors"].append(err)
        g["points"] += pts
        per_image.append({"filename": name, "alt": alt, "sigma_m": sig, "error_m": err, "points": pts})

    n = len(per_image)
    pts_list = [p["points"] for p in per_image]
    accuracy = sum(pts_list) / (10 * n) if n else 0.0
    rng = random.Random(seed)
    boots = sorted(sum(rng.choices(pts_list, k=n)) / (10 * n) for _ in range(BOOTSTRAP)) if n else [0.0]
    ci = (boots[int(0.025 * (len(boots) - 1))], boots[int(0.975 * (len(boots) - 1))])

    def stats(g):
        e = sorted(g["errors"])
        return {
            "images": g["n"],
            "availability": g["answered"] / g["n"] if g["n"] else 0.0,
            "points": g["points"],
            "points_per_answer": g["points"] / g["answered"] if g["answered"] else None,
            "median_error_m": statistics.median(e) if e else None,
            "p90_error_m": e[int(0.9 * (len(e) - 1))] if e else None,
        }

    total = {"n": n, "answered": sum(g["answered"] for g in groups.values()),
             "points": sum(pts_list), "errors": [p["error_m"] for p in per_image if p["error_m"] is not None]}
    return {
        "images": n,
        "total_points": sum(pts_list),
        "accuracy": accuracy,
        "accuracy_ci95": ci,
        "final_score_60": 60 * max(0.0, accuracy),
        "overall": stats(total),
        "by_altitude": {k: stats(g) for k, g in sorted(groups.items())},
        "per_image": per_image,
    }


def print_report(s):
    def f(v, fmt):
        return format(v, fmt) if v is not None else "-"
    print(f"{'altitude':12s} {'n':>5s} {'avail':>7s} {'points':>7s} {'pts/ans':>8s} {'median_m':>9s} {'p90_m':>8s}")
    for name, g in list(s["by_altitude"].items()) + [("ALL", s["overall"])]:
        print(f"{name:12s} {g['images']:5d} {g['availability']:7.1%} {g['points']:7d} "
              f"{f(g['points_per_answer'], '8.2f'):>8s} {f(g['median_error_m'], '9.1f'):>9s} {f(g['p90_error_m'], '8.1f'):>8s}")
    lo, hi = s["accuracy_ci95"]
    print(f"accuracy {s['accuracy']:.4f} (95% CI {lo:.4f}..{hi:.4f}) | final score {s['final_score_60']:.2f} / 60")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("metadata")
    ap.add_argument("--ground-truth")
    ap.add_argument("--json", help="also write the full report, with the points for each image, to this file")
    args = ap.parse_args()
    s = score(args.results, args.metadata, args.ground_truth)
    print_report(s)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(s, f, indent=1)


if __name__ == "__main__":
    main()
