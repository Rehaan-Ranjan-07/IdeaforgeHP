#!/usr/bin/env python3
"""Score the development set with the search centre deliberately moved away.

Why this exists
---------------

`kit/interface/metadata.schema.json` says it plainly, about `lat_sc`:

    search center. The true position is within 5 km of it. In the
    development set, it is equal to the ground truth.

It is not approximately equal. In `data/x/images/metadata.csv` the
`lat_sc` / `lon_sc` columns are byte-identical to `lat_gtruth` /
`lon_gtruth` on all 500 rows. So a run of the development set at the
default settings asks the solution a question it already knows the answer
to, and a solution that simply echoed `lat_sc` would score a perfect
1.000. Every score measured that way is an upper bound on nothing in
particular: it says how well we match a frame to the map when we are
already told where the frame is.

The evaluation set will not be like that. There the truth is anywhere
within 5 km. This script builds derived datasets in which the search
centre is moved a known distance away, so a score means something:

    python3 scripts/dev_eval.py --offsets 0,50,500,2000,5000

Each offset gets its own dataset folder (symlinks to the organisers'
images, never copies, and a rewritten `metadata.csv`) and its own harness
run, so the capability curve is visible: where the method still answers,
where it starts refusing, and -- the number that actually matters -- where
it starts answering WRONGLY. A wrong answer beyond 8 sigma costs -20
points against 0 for `no_match`, so the count of wrong answers at a large
offset is the safety measurement, not the accuracy.

What is and is not changed
--------------------------

Only `lat_sc` and `lon_sc` move. `lat_gtruth` / `lon_gtruth` are copied
through untouched -- the harness needs them to score, and strips every
`*_gtruth` column before sending a row to the solution (`evaluate.py`,
`send_cols`), so moving the search centre cannot leak the truth by the
back door. Every other column is copied verbatim.

Determinism: the bearing for a row is derived from
sha256(seed, filename, offset), so the same command always produces the
same dataset and two runs are comparable. The offsets used are recorded
in `offsets.csv` next to each dataset.

This is a development tool. It is not part of the submission, it is never
run inside the container, and its output folders are gitignored. The
organisers' images and map must not be redistributed (guidelines, data
handling), which is why this symlinks them and copies nothing.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: Columns the harness scores with. They are copied through, never moved.
TRUTH = ("lat_gtruth", "lon_gtruth")
#: The columns this script rewrites.
CENTRE = ("lat_sc", "lon_sc")


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def bearing_for(seed: int, filename: str, offset_m: float) -> float:
    """A repeatable bearing in [0, 360) for one row, from the seed and the row itself.

    Not `random`: a global RNG would make a row's offset depend on how many
    rows came before it, so adding one frame would move every later frame.
    """
    key = f"{seed}\x00{filename}\x00{offset_m:.3f}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") / 2 ** 64 * 360.0


def move(lat: float, lon: float, bearing_deg: float, dist_m: float):
    """`dist_m` metres from (lat, lon) along `bearing_deg`, on the WGS84 ellipsoid."""
    from pyproj import Geod

    lon2, lat2, _ = Geod(ellps="WGS84").fwd(lon, lat, bearing_deg, dist_m)
    return lat2, lon2


def read_metadata(dataset_dir: str):
    """(rows, fieldnames, image_dir) for a dataset folder.

    The harness accepts the metadata beside the images or one level above
    them (`evaluate.py` looks in both), and the organisers' development set
    uses the second shape: `images/` holding the PNGs, `metadata.csv` next
    to that folder. A derived dataset must keep whichever shape it found,
    or the harness will not see the frames.
    """
    for meta, images in ((os.path.join(dataset_dir, "metadata.csv"), os.path.join(dataset_dir, "images")),
                         (os.path.join(dataset_dir, "images", "metadata.csv"),
                          os.path.join(dataset_dir, "images"))):
        if not os.path.exists(meta):
            continue
        if not os.path.isdir(images):
            images = os.path.dirname(meta)
        with open(meta, newline="") as f:
            r = csv.DictReader(f)
            return list(r), list(r.fieldnames or []), images
    raise FileNotFoundError(f"no metadata.csv under {dataset_dir}")


#: How the frames were attached to the last dataset built, for the log.
LINK_MODE = None


def link(src: str, dst: str):
    """Point `dst` at `src` as cheaply as the filesystem allows.

    A symlink is what we want: the organisers' imagery is competition-use
    only and copying 500 frames per offset duplicates it for no reason.
    But the repo can live on exFAT or NTFS, where `os.symlink` raises
    PermissionError and a hard link is refused across the directory, so
    fall back rather than fail: symlink, then hard link, then copy. The
    mode is reported once, because a copy means the derived datasets cost
    real disk and the imagery now exists twice.
    """
    global LINK_MODE
    for mode, fn in (("symlink", os.symlink), ("hardlink", os.link)):
        if LINK_MODE in (None, mode):
            try:
                fn(src, dst)
                LINK_MODE = mode
                return
            except (OSError, NotImplementedError):
                if LINK_MODE == mode:        # it worked before and has now failed: a real error
                    raise
    import shutil
    shutil.copy2(src, dst)
    LINK_MODE = "copy"


def build_dataset(rows, fields, image_dir: str, out_dir: str, offset_m: float,
                  seed: int, disc: bool) -> str:
    """Write a dataset whose search centre is `offset_m` from the truth.

    disc=False (the default) puts every frame at exactly that distance -- a
    ring. It makes the capability curve readable: each run answers "does the
    method still find a frame that is D away?". disc=True spreads the frames
    uniformly over the disc of that radius, which is closer to the real rule
    ("within 5 km") but mixes easy and hard frames in one number.
    """
    img_out = os.path.join(out_dir, "images")
    os.makedirs(img_out, exist_ok=True)
    moved = []
    for row in rows:
        name = row["filename"]
        src = os.path.join(image_dir, name)
        dst = os.path.join(img_out, name)
        if not os.path.exists(dst):
            if not os.path.exists(src):
                raise FileNotFoundError(src)
            link(os.path.abspath(src), dst)
        if offset_m <= 0:
            moved.append((name, 0.0, 0.0))
            continue
        b = bearing_for(seed, name, offset_m)
        d = offset_m
        if disc:
            # uniform over the disc: radius proportional to sqrt(u), independent of the bearing
            u = int.from_bytes(hashlib.sha256(f"r{seed}\x00{name}\x00{offset_m}".encode()).digest()[:8],
                               "big") / 2 ** 64
            d = offset_m * u ** 0.5
        lat, lon = move(float(row["lat_gtruth"]), float(row["lon_gtruth"]), b, d)
        row[CENTRE[0]], row[CENTRE[1]] = f"{lat:.8f}", f"{lon:.8f}"
        moved.append((name, d, b))

    with open(os.path.join(out_dir, "metadata.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out_dir, "offsets.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "offset_m", "bearing_deg"])
        w.writerows(sorted(moved))
    return out_dir


def verify(out_dir: str, tol_m: float = 0.5):
    """Re-measure what we wrote: the distance from each new centre to the truth."""
    from pyproj import Geod

    g = Geod(ellps="WGS84")
    with open(os.path.join(out_dir, "metadata.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    with open(os.path.join(out_dir, "offsets.csv"), newline="") as f:
        want = {r["filename"]: float(r["offset_m"]) for r in csv.DictReader(f)}
    worst = 0.0
    for r in rows:
        _, _, d = g.inv(float(r["lon_sc"]), float(r["lat_sc"]),
                        float(r["lon_gtruth"]), float(r["lat_gtruth"]))
        worst = max(worst, abs(d - want[r["filename"]]))
    if worst > tol_m:
        raise AssertionError(f"{out_dir}: a centre is {worst:.2f} m from where it should be")
    return worst


def run_harness(dataset: str, out: str, extra: list) -> int:
    cmd = [sys.executable, os.path.join(REPO, "kit", "harness", "evaluate.py"),
           "--submission", REPO, "--map", os.path.join(REPO, "data", "x", "map"),
           "--dataset", dataset, "--out", out] + extra
    log("  " + " ".join(cmd))
    return subprocess.call(cmd, cwd=REPO)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=os.path.join(REPO, "data", "x", "images"),
                    help="the organisers' dataset folder (default: data/x/images)")
    ap.add_argument("--offsets", default="0,50,500,2000,5000",
                    help="metres between the search centre and the truth, comma separated")
    ap.add_argument("--seed", type=int, default=5624, help="bearing seed; the same seed gives the same datasets")
    ap.add_argument("--disc", action="store_true",
                    help="spread frames over the disc of that radius instead of placing them all on the ring")
    ap.add_argument("--out", default=None, help="where to write (default: runs/deveval_<seed>)")
    ap.add_argument("--build-only", action="store_true", help="write the datasets, do not run the harness")
    ap.add_argument("--limit", type=int, default=None, help="pass --limit to the harness")
    ap.add_argument("harness_args", nargs="*",
                    help="extra arguments for evaluate.py, after --, e.g. -- --platform linux/arm64 --cpu")
    args = ap.parse_args()

    offsets = [float(x) for x in args.offsets.split(",") if x.strip()]
    base = args.out or os.path.join(REPO, "runs", f"deveval_{args.seed}")
    rows, fields, image_dir = read_metadata(args.dataset)
    for c in CENTRE + TRUTH:
        if c not in fields:
            raise SystemExit(f"{args.dataset}: metadata.csv has no {c} column")

    same = sum(1 for r in rows if r["lat_sc"] == r["lat_gtruth"] and r["lon_sc"] == r["lon_gtruth"])
    log(f"dev_eval: {len(rows)} rows; {same} have lat_sc exactly equal to the truth "
        f"({'the documented development-set leak' if same else 'already displaced'})")

    failed = 0
    for off in offsets:
        ds = os.path.join(base, f"offset_{int(off):05d}m")
        # each offset re-reads the rows: build_dataset rewrites them in place
        rows_i, fields_i, _ = read_metadata(args.dataset)
        build_dataset(rows_i, fields_i, image_dir, ds, off, args.seed, args.disc)
        worst = verify(ds)
        log(f"dev_eval: {ds}  offset {off:.0f} m  (worst placement error {worst:.3f} m, "
            f"frames attached by {LINK_MODE})")
        if args.build_only:
            continue
        extra = list(args.harness_args)
        if extra and extra[0] == "--":
            extra = extra[1:]
        if args.limit:
            extra += ["--limit", str(args.limit)]
        rc = run_harness(ds, os.path.join(base, f"run_offset_{int(off):05d}m"), extra)
        if rc != 0:
            failed += 1
            log(f"dev_eval: harness exited {rc} for offset {off:.0f} m")

    log(f"dev_eval: datasets under {base}")
    log("dev_eval: these are development-machine numbers. Nothing here is a Jetson Orin measurement.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
