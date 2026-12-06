"""The full pipeline, one frame at a time: raw UAV frame + its metadata row -> answer (pipeline.locate.Locator).

  preprocessing -> SAMF-D1 search + vote (places) -> order -> B's whole-frame CFOG check of every place
  -> B's 5 km answer rules -> lat/lon or "no match"          (no matcher)

Writes, one frame at a time (open-write-close each frame, so a dead Colab runtime keeps every finished frame;
re-running resumes after the last finished frame):
  <out>/predictions.csv   answer + the winner's numbers + time per step (for pipeline.score)
  <out>/candidates.jsonl  places after each step (for pipeline.score's recall)
Truth is never read here (pipeline.score does that).

    python -m pipeline.final --images <dir> --meta meta_off5000_s0.csv --map A.tif,B.tif,... --config cfg.json --out <dir>
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .locate import Locator
from .settings import PipeConfig

HEADER = ["filename", "status", "lat", "lon", "confidence", "reason", "est_lat", "est_lon", "score", "gap",
          "tol_m", "sigma_m", "heading", "scale", "src", "src_rank", "check_order",
          "n_places", "n_checked", "stop", "size_m", "gsd", "h_agl", "tilt_deg", "valid_frac", "n_crops",
          "off_e", "off_n", "total_s", "t_prep", "t_search", "t_vote", "t_order", "t_check", "t_decide"]


def append(path, text):
    """Open, write, close (+ fsync): a networked or synced filesystem only reliably uploads closed files."""
    with open(path, "a", newline="") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--map", required=True, help="map GeoTIFF(s), comma separated (same order as the index)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", help="PipeConfig JSON")
    ap.add_argument("--n", type=int, default=0, help="only n frames, spread over altitude")
    ap.add_argument("--restart", action="store_true", help="start over instead of resuming")
    a = ap.parse_args()
    import cv2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pc = PipeConfig.load(a.config)
    loc = Locator(a.map.split(","), pc)
    d = pd.read_csv(a.meta)
    if a.n:
        d = d.sort_values("alt").iloc[np.linspace(0, len(d) - 1, a.n).round().astype(int)]
    run_frames(loc, d, a.images, out, a.meta, a.map, restart=a.restart)


def run_frames(loc, d, images, out, meta_name="", maps="", restart=False, tag=""):
    """Run the Locator over the rows of d (one frame at a time), writing predictions.csv / candidates.jsonl into out.
    Resumes after the last finished frame unless restart. Used by main() and by pipeline.variants."""
    import cv2
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dict(pipe=loc.pc.__dict__, prep=loc.cfg.__dict__, meta=str(meta_name),
                                                     maps=maps), indent=1, default=str))
    pf, cf = out / "predictions.csv", out / "candidates.jsonl"
    done = set()
    if restart:
        for f in (pf, cf):
            f.unlink(missing_ok=True)
    elif pf.exists() and pf.stat().st_size > 0:
        done = set(pd.read_csv(pf).filename)
        print(f"{tag}resuming: {len(done)} frames already done", flush=True)
    if not pf.exists() or pf.stat().st_size == 0:
        append(pf, pd.DataFrame(columns=HEADER).to_csv(index=False))
    todo = [r for r in d.to_dict("records") if r["filename"] not in done]
    t_all = time.time()
    for k, r in enumerate(todo):
        fn = r["filename"]
        row = dict(filename=fn)
        t0 = time.perf_counter()
        cands = {}
        try:
            img = cv2.imread(str(Path(images) / fn), cv2.IMREAD_UNCHANGED)
            res = loc(img, r)
            cands = res.pop("cands", {})
            secs = res.pop("seconds", {})
            row.update(res, **{f"t_{k2}": round(v, 3) for k2, v in secs.items()})
        except Exception as e:                                   # one bad frame never stops the run
            row.update(status="no_match", lat=np.nan, lon=np.nan, confidence=0.0,
                       reason=f"error: {type(e).__name__}: {e}")
        row.setdefault("total_s", round(time.perf_counter() - t0, 3))
        append(cf, json.dumps(dict(filename=fn, off_e=row.get("off_e"), off_n=row.get("off_n"),
                                   size_m=row.get("size_m"), **cands)) + "\n")
        append(pf, pd.DataFrame([row]).reindex(columns=HEADER).to_csv(index=False, header=False))
        el = time.time() - t_all
        print(f"{tag}  {len(done) + k + 1}/{len(d)} {row['status']:8s} {str(row.get('reason', '') or ''):12.12s} "
              f"size {row.get('size_m', 0) or 0:5.0f} m  checked {row.get('n_checked', 0)}/{row.get('n_places', 0)} "
              f"({row.get('stop', '')})  score {row.get('score', np.nan):.3f}  {row['total_s']:5.1f} s "
              f"(avg {el / (k + 1):.1f} s/frame)", flush=True)
    print(tag + "wrote", pf)


if __name__ == "__main__":
    main()
