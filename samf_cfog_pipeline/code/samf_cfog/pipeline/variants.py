"""Run the pipeline (and the variants that were tried on it) on the same frames, one after the other.
One Locator (index, model, maps are loaded once); every variant only changes some PipeConfig fields.

  default            the pipeline as configured
  blocks_wide        the same, logging the evidence of every checked place
  blocks_wide_fit    + the per-block position estimates (pipeline/block_fit.py), answers unchanged
  blocks_wide_pool2  a candidate pool twice as big before the CFOG ordering

    python -m pipeline.variants --images <dir> --meta meta.csv --map A.tif,B.tif --config cfg.json --out-root <dir>
           [--variants default,...] [--n 150] [--alt-max 500]

Results: <out-root>/<variant>/predictions.csv + candidates.jsonl (resumes after a disconnect).
"""
from __future__ import annotations

import argparse
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from .final import run_frames
from .locate import Locator
from .settings import PipeConfig

VARIANTS = {
    "default": {},                                 # the pipeline as configured (settings.py); the config picks the preprocessing and the models
    "blocks_wide": dict(log_all_crops=True),       # the same, and the evidence of every checked place is logged after the decision (not in the time)
    "blocks_wide_fit": dict(log_all_crops=True, block_fit_log=True),
                                                   # + the per-block shifts and the position estimates (whole / median / plane fit / similarity fit) logged for
                                                   # the best place; answers unchanged (tried, not adopted)
    "blocks_wide_pool2": dict(log_all_crops=True, pool_mult=2.0),
                                                   # a candidate pool twice as big BEFORE the CFOG ordering (100 search + 50 vote hits instead of 50 + 25);
                                                   # the 50 places after the ordering, the threshold (N = 50) and everything else unchanged (tried, rejected)
}


def pick_frames(meta, alt_max, n):
    """Frames below alt_max; n of them spread evenly over altitude (n = 0: all)."""
    d = meta[meta.alt < alt_max].sort_values("alt")
    if n and n < len(d):
        d = d.iloc[np.linspace(0, len(d) - 1, n).round().astype(int)]
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--n", type=int, default=0, help="frames, spread over altitude (0 = all below --alt-max)")
    ap.add_argument("--alt-max", type=float, default=500.0)
    a = ap.parse_args()
    names = [v.strip() for v in a.variants.split(",") if v.strip()]
    bad = [v for v in names if v not in VARIANTS]
    if bad:
        raise SystemExit(f"unknown variant(s) {bad}; choose from {list(VARIANTS)}")
    base_pc = PipeConfig.load(a.config)
    d = pick_frames(pd.read_csv(a.meta), a.alt_max, a.n)
    print(f"{len(d)} frames below {a.alt_max:g} m, altitude {d.alt.min():.0f}-{d.alt.max():.0f} m; variants: {names}", flush=True)
    loc = Locator(a.map.split(","), base_pc)
    for v in names:
        t0 = time.time()
        loc.pc = replace(base_pc, **VARIANTS[v])
        loc.index.pc = loc.pc                                 # the index reads smooth / hierarchy settings from its own pc
        print(f"\n=== variant {v}: {VARIANTS[v] or 'v3 as it is'}", flush=True)
        run_frames(loc, d, a.images, f"{a.out_root}/{v}", a.meta, a.map, tag=f"[{v}] ")
        print(f"=== {v} done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
