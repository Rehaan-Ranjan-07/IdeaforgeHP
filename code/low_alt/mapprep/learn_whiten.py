# low_alt 1.0.0 (2026-12-04). Ported from p1_pipeline (aquibvishesh @ 4f7a57d) code/mapprep/learn_whiten.py; changed: code/ (two levels up) on sys.path; geoloc -> low_alt.
"""PCA_ADOPTION_PLAN.md Step 2: learn (mu, W) per model, per tile level, from the existing
tiles/Lxx.npz banks. No re-embedding -- this only reads the tile embeddings already on disk.

    python learn_whiten.py --tiles samf <samf tiles dir> --tiles cfga <cfga tiles dir> --out <whiten dir>

Writes <out>/<prefix>_L<nn>.npz (mu, W) for every level with >= whiten.MIN_TILES_FOR_WHITEN
tiles; levels below that count are skipped (reported, not written) -- q04_vote_cfog.py's
GEOLOC_WHITEN_DIR support falls back to the raw embedding for any level with no file.
"""
import argparse
import hashlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # code/, where the low_alt package lives
from low_alt.whiten import MIN_TILES_FOR_WHITEN, N_DIRECTIONS, fit_whiten, save_whiten


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def level_files(tiles_dir):
    """Sorted list of (level_name, path) for Lxx.npz files in tiles_dir, ascending by name
    (L00, L01, ...) -- the ladder's own ascending-footprint order."""
    names = sorted(f for f in os.listdir(tiles_dir) if f.endswith(".npz"))
    return [(os.path.splitext(f)[0], os.path.join(tiles_dir, f)) for f in names]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tiles", nargs=2, action="append", required=True, metavar=("PREFIX", "DIR"),
                    help="a model's tile bank directory, named by PREFIX (e.g. samf, cfga); repeatable")
    ap.add_argument("--out", required=True, metavar="DIR", help="where to write <prefix>_L<nn>.npz")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    manifest = []
    for prefix, tiles_dir in a.tiles:
        print(f"=== {prefix}  ({tiles_dir}) ===", flush=True)
        for level_name, path in level_files(tiles_dir):
            d = np.load(path)
            emb = d["emb"]
            n, dim = emb.shape
            foot = float(d["footprint_m"]) if "footprint_m" in d.files else float("nan")
            if n < MIN_TILES_FOR_WHITEN:
                print(f"  {level_name}  {n:6d} tiles  dim={dim:5d}  footprint={foot:7.1f} m  "
                      f"-> SKIPPED (< {MIN_TILES_FOR_WHITEN} tiles, stays raw)", flush=True)
                continue
            mu, W = fit_whiten(emb, n_directions=N_DIRECTIONS)
            out_path = os.path.join(a.out, f"{prefix}_{level_name}.npz")
            save_whiten(out_path, mu, W)
            h = sha256_file(out_path)
            manifest.append((os.path.basename(out_path), h))
            print(f"  {level_name}  {n:6d} tiles  dim={dim:5d} -> {W.shape[1]:4d} dirs  "
                  f"footprint={foot:7.1f} m  -> {out_path}  sha256={h[:12]}...", flush=True)

    with open(os.path.join(a.out, "MANIFEST.sha256"), "w") as fh:
        for name, h in manifest:
            fh.write(f"{h}  {name}\n")
    print(f"\n{len(manifest)} whitening files written to {a.out}", flush=True)


if __name__ == "__main__":
    main()
