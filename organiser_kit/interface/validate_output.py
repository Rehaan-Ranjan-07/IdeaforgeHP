"""Check a results.csv against interface/SPEC.md.

Usage:
    python validate_output.py results.csv [--metadata metadata.csv]

With --metadata, it also makes sure that each input image has exactly one
row and that there are no extra rows. Exit code 0 means valid. The script
uses only the standard library, so it runs in any image and on the
organizer side.
"""
import argparse
import csv
import math
import sys

HEADER = ["filename", "status", "lat", "lon", "confidence"]


def _float(s):
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def validate(results_path, metadata_path=None):
    errors = []
    with open(results_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header != HEADER:
            return [f"header must be {','.join(HEADER)}, got {header}"]
        seen = set()
        for n, row in enumerate(reader, start=2):
            if len(row) != len(HEADER):
                errors.append(f"line {n}: expected {len(HEADER)} columns, got {len(row)}")
                continue
            name, status, lat, lon, conf = row
            if name in seen:
                errors.append(f"line {n}: duplicate filename {name!r}")
            seen.add(name)
            if status == "match":
                la, lo = _float(lat), _float(lon)
                if la is None or not -90 <= la <= 90:
                    errors.append(f"line {n}: bad lat {lat!r}")
                if lo is None or not -180 <= lo <= 180:
                    errors.append(f"line {n}: bad lon {lon!r}")
            elif status == "no_match":
                if lat or lon:
                    errors.append(f"line {n}: no_match must leave lat/lon empty")
            else:
                errors.append(f"line {n}: status must be match|no_match, got {status!r}")
            if conf:
                c = _float(conf)
                if c is None or not 0 <= c <= 1:
                    errors.append(f"line {n}: confidence must be in [0, 1], got {conf!r}")
    if metadata_path:
        with open(metadata_path, newline="", encoding="utf-8") as f:
            expected = {r["filename"] for r in csv.DictReader(f)}
        for name in sorted(expected - seen):
            errors.append(f"missing row for {name}")
        for name in sorted(seen - expected):
            errors.append(f"row for unknown image {name}")
    return errors


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--metadata")
    args = ap.parse_args()
    errors = validate(args.results, args.metadata)
    for e in errors:
        print("ERROR", e)
    print("VALID" if not errors else f"INVALID ({len(errors)} errors)")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
