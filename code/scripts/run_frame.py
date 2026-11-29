"""Run the pipeline on a folder of frames + the organisers' metadata CSV -> predictions CSV.

Whole-area mode (start point up to kilometres off; the tested setting, Rajasthan / Changsha / Netherlands):
    python scripts/run_frame.py --images <frames dir> --meta <metadata.csv> --map <map1.tif,map2.tif> --dem <dem dir> \
        --area-radius 5000 --out pred.csv
Near mode (start point within ~70 m): leave out --area-radius.

Each photo is undistorted and flattened to a nadir view from its OWN metadata row only (cam_fx/fy/cx/cy,
cam_k1/k2/k3/p1/p2, yaw/pitch/roll, alt, alt_takeoff_pt_dem) plus the DEM: no camera calibration, nothing learned
from other photos, so a single frame can be processed on its own. Uses lat_sc / lon_sc as the search centre (never the
ground truth). If the metadata has lat_gtruth / lon_gtruth, the end of the run prints the competition score with and
without the refusal rule (scripts/evaluate.py gives the full tables).

Output columns (whole-area mode): filename, status (ok / refused / no_match), lat, lon (empty when refused),
lat_answer, lon_answer (the would-be answer, also for refused frames), reject_rule, reject_stat, reject_thr, refused,
score (fine score of the answer), stage, decided_by (rank1 = coarse rank 1, no re-ranking, every rule since 29 Nov 2026;
coarse_rank1 = --no-fine), crop_m, coarse_gsd, bands_h, n_coarse, n_checked, ms, t_map, t_feat, t_coarse, t_fine, recheck_action,
recheck_score, recheck_dist_m, cands (every coarse peak: [lat, lon, coarse score, fine score, crop m]), relgap_stat
(always logged), height_T / height_f (chosen air temperature and altitude factor; tile rule only, NaN / 1 otherwise or
when nothing matched), height_scores ([T, f, precise score] per temperature), t_height, tile_cons, tile_n, tile_votes ([dn, de, score,
ratio] per tile, m from the answer), t_tile, edge.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ppt.search import reject  # noqa: E402
from ppt.search.locate import Locator  # noqa: E402
from ppt.preprocess import DEFAULT_STEPS, Preprocessor, parse_steps  # noqa: E402
from ppt import fast  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--images", required=True, help="folder with the frames (raw 16-bit, single channel)")
    ap.add_argument("--meta", required=True, help="metadata CSV (organisers' columns, lat_sc / lon_sc = start point)")
    ap.add_argument("--map", required=True, help="map file(s), comma separated (read as one map)")
    ap.add_argument("--dem", default="", help="folder with Copernicus GLO-30 tiles: height above the ground under the "
                    "drone and terrain in the tilt refinement. Leave out for no DEM (metadata altitude, flat ground)")
    ap.add_argument("--out", default="predictions.csv")
    ap.add_argument("--n", type=int, default=0, help="only the first n frames")
    ap.add_argument("--resume", action="store_true", help="keep the frames already in --out and run only the missing ones")
    ap.add_argument("--map-offset", default="", help="known map shift 'N,E' metres (default 0)")
    ap.add_argument("--area-radius", type=float, default=0.0,
                    help="whole-area mode: search the square start +- this (m), e.g. 5000; 0 = near mode")
    ap.add_argument("--topk", type=int, default=4, help="whole-area mode: coarse candidates logged in `cands` (only coarse "
                    "rank 1 gets the precise check)")
    ap.add_argument("--area-pool", type=int, default=2, help="whole-area mode: pooled coarse fingerprint K (2 = tested; "
                    "only active for low frames; 1 = off)")
    ap.add_argument("--edge-ksize", type=int, default=3, choices=(3, 5), help="CFOG derivative kernel: 3 = sobel3 "
                    "(this pipeline, the RAW CFOG kernel), 5 = sobel5 (the 24-27 Nov default, for before/after runs)")
    ap.add_argument("--reject", default=reject.DEFAULT_RULE, choices=reject.RULES,
                    help="refusal rule: tile (default) = answer iff >= 4 of 9 tiles of the photo, each searched +-250 m "
                    "on its own, land within 2 sigma of the answer (ppt.search.tiles); relgap = refuse if the two best "
                    "coarse scores have (s1-s2)/s1 <= 0.227; absgap = s1-s2 <= 0.023; off = answer every frame")
    ap.add_argument("--reject-thr", type=float, default=None, help="threshold of the rule (default 4/9 tile, 0.227 "
                    "relgap, 0.023 absgap)")
    ap.add_argument("--reject-skip-fine", action="store_true", help="gap rules only: skip the precise stage for frames "
                    "the rule refuses (faster; their would-be answer is then not logged)")
    ap.add_argument("--search-m", type=float, default=70.0, help="near mode: how far from the start point the drone may be")
    ap.add_argument("--height-temps", default="10,20,30,40,50", help="whole-area mode, TILE rule only (ignored with "
                    "relgap / absgap / off): air temperatures (deg C) of the height-scale sweep on the single winner: "
                    "altitude x (T + 273.15) / (288.15 - 0.0065 z_takeoff), best precise score wins; 'none' = off")
    ap.add_argument("--coarse-only", action="store_true", help="whole-area DIAGNOSTIC: stop after the coarse search and log the "
                    "--topk coarse peaks in `cands` (no precise check, sweep or refusal; status 'coarse_only'). Used with "
                    "--topk 16 --reject off --height-temps none for recall@K by height (colab/analyze_run.py)")
    ap.add_argument("--no-fine", action="store_true", help="NO precise stage (28 Nov 2026): the answer is the best coarse peak "
                    "(rank 1); no re-check, refinement or height sweep. Refusal: relgap/absgap on the coarse scores, or tile "
                    "consensus around the coarse peak. --topk then only sets how many coarse peaks are logged in `cands`")
    ap.add_argument("--fine-stage", default="auto", choices=("auto", "rank1", "checked"),
                    help="whole-area precise stage (29 Nov 2026): rank1 = winner is the best coarse peak, then +-250 m search + "
                    "tilt/position refinement around it (no score bar / crop test / re-ranking); checked = precise check of "
                    "the top K with score bar + crop test choosing the winner (old pipeline, for comparison runs); "
                    "auto = rank1 for every rule")
    ap.add_argument("--map-cache", action="store_true", help="read map windows from the hashed pre-shrunk copies "
                    "(<map dir>/map_cache/, built by scripts/build_map_cache.py); every map and copy is checked by SHA-256 "
                    "at start and the run stops on any mismatch. Faster map reading; answers differ slightly from the "
                    "full-resolution read")
    ap.add_argument("--preprocess", default=DEFAULT_STEPS, help="NEW pre-processing (29 Nov 2026), comma list of steps in this "
                    "order: restormer (denoise, raw grid), madcow (MaDCoW-rect + Wallis, mapped back to the raw grid), demgate "
                    "(DEM 2 height gate). Default: all three. 'none' = the original pre-processing (raw frame, height = alt - dz)")
    ap.add_argument("--fast", default="all", help="speed optimizations (ideaforge_newprep_fast, ppt/fast.py): 'none' = "
                    "the original pipeline, 'exact' (answers unchanged), 'all', or a comma list of: " + ", ".join(fast.FLAGS)
                    + " (a leading '-' removes one, e.g. all,-sweep_narrow)")
    ap.add_argument("--trace", default="", help="observability: write a JSON line per frame with every stage (coarse peaks "
                    "and bands, precise check, re-check, refinement, height sweep, tile votes, timings, GPU memory) "
                    "to this .jsonl file (appended; resume-safe)")
    a = ap.parse_args()
    fast.set_flags(a.fast)
    temps = () if a.height_temps.strip().lower() in ("", "none", "off") else tuple(float(v) for v in a.height_temps.split(","))

    off = [float(v) for v in a.map_offset.split(",")] if a.map_offset else None
    dem = None
    if a.dem:
        if Path(a.dem).is_dir():
            dem = a.dem
        else:
            sys.exit(f"DEM folder {a.dem} not found (leave out --dem to run without a DEM)")
    loc = Locator(a.map.split(","), dem_dir=dem, area_radius_m=a.area_radius, topk=a.topk, area_pool=a.area_pool,
                  edge_ksize=a.edge_ksize, reject_rule=a.reject, reject_thr=a.reject_thr,
                  skip_fine_if_refused=a.reject_skip_fine, search_m=a.search_m, map_offset_ne=off, height_temps_c=temps, coarse_only=a.coarse_only,
                  no_fine=a.no_fine, fine_stage=None if a.fine_stage == "auto" else a.fine_stage, trace=bool(a.trace), map_cache=a.map_cache,
                  dem_gate="demgate" in parse_steps(a.preprocess))
    steps = parse_steps(a.preprocess)
    pre = Preprocessor(steps) if steps else None
    mode = f"whole-area +-{a.area_radius:g} m, top {a.topk}" if a.area_radius > 0 else f"near +-{a.search_m:g} m"
    rule = ("off" if a.reject == "off" else f"tile consensus >= {reject.threshold(a.reject, a.reject_thr):.3g}" if a.reject == "tile"
            else f"{a.reject} <= {reject.threshold(a.reject, a.reject_thr):g}")
    hsw = (", ".join(f"{t:g}" for t in temps) + " C") if temps and a.area_radius > 0 and not a.no_fine else "off"
    mode += " | NO precise stage (answer = best coarse peak)" if a.no_fine else ""
    print(f"mode: {mode} | CFOG sobel{a.edge_ksize} | fine stage: {loc.fine_stage} | height sweep: "
          f"{hsw if loc.sweep else 'off'} | preprocessing: {','.join(steps) or 'none (original)'} | map cache: {'on (verified)' if loc.map_cache else 'off'} | refusal: {rule if a.area_radius > 0 else 'n/a (near mode)'} | DEM: {dem or 'none'}",
          flush=True)
    import json
    import time

    import torch
    cuda = torch.cuda.is_available()
    print(f"fast flags: {fast.tag()}", flush=True)
    print(f"device: {torch.cuda.get_device_name(0) if cuda else 'CPU only (no CUDA device visible)'}", flush=True)

    meta = pd.read_csv(a.meta)
    if a.n:
        meta = meta.head(a.n)
    rows = []
    if a.resume and Path(a.out).is_file():
        done = pd.read_csv(a.out)
        done = done[done.filename.isin(set(meta.filename))]
        rows = done.to_dict("records")
        print(f"resume: {len(rows)} frames already in {a.out}", flush=True)
    have = {x["filename"] for x in rows}
    todo = [r for r in meta.itertuples(index=False) if r.filename not in have]
    tf = open(a.trace, "a", encoding="utf-8") if a.trace else None
    try:
        def load(r):    # read + pre-process one frame (Restormer -> MaDCoW); returns (image, seconds)
            tl = time.perf_counter()
            im = cv2.imread(str(Path(a.images) / r.filename), cv2.IMREAD_UNCHANGED)  # raw 16-bit, single channel
            if im is None:
                raise FileNotFoundError(f"cannot read {Path(a.images) / r.filename}")
            if pre is not None:
                im = pre(im, r._asdict())
            return im, time.perf_counter() - tl

        ex = None
        nxt = None
        if fast.ON.get("prefetch") and todo:
            from concurrent.futures import ThreadPoolExecutor
            ex = ThreadPoolExecutor(1)       # frame k+1 is read + pre-processed while the GPU matches frame k
            nxt = ex.submit(load, todo[0])
        n0 = len(rows)
        for i, r in enumerate(todo):
            k = n0 + i
            t0 = time.perf_counter()
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            if ex is not None:
                img, t_prep = nxt.result()
                t_wait = time.perf_counter() - t0
                if i + 1 < len(todo):
                    nxt = ex.submit(load, todo[i + 1])
            else:
                img, t_prep = load(r)
                t_wait = t_prep
            o = loc.locate(img, r._asdict())
            o["t_prep"], o["t_prep_wait"] = t_prep, t_wait
            o["wall_s"] = time.perf_counter() - t0
            o["fast"] = fast.tag()
            o["gpu_peak_mb"] = torch.cuda.max_memory_allocated() / 2**20 if cuda else np.nan
            trace = o.pop("trace", None)
            if tf is not None:   # one JSON line per frame: the CSV row + the full stage trace
                rec = dict(filename=r.filename, frame_index=k, time=time.strftime("%Y-%m-%dT%H:%M:%S"),
                           row={kk: (None if isinstance(v, float) and not np.isfinite(v) else
                                     (v.item() if hasattr(v, "item") else v)) for kk, v in o.items()},
                           trace=json.loads(trace) if trace else None)
                tf.write(json.dumps(rec, default=str) + "\n")
                tf.flush()
            rows.append(dict(filename=r.filename, **o))
            name = "tile consensus" if o.get("reject_rule") == "tile" else "rel gap"
            extra = f" ({name} {o['reject_stat']:.3f})" if "reject_stat" in o and np.isfinite(o["reject_stat"]) else ""
            print(f"  {k + 1}/{len(meta)} {r.filename[:6]} alt {getattr(r, 'alt', float('nan')):.0f} m: {o['status']}{extra}, "
                  f"{o['ms'] / 1000:.1f} s", flush=True)
            if (k + 1) % 10 == 0:   # partial save: a long run that gets interrupted keeps what it has done so far
                pd.DataFrame(rows).to_csv(a.out, index=False)
    finally:
        # on a crash too: keep the finished frames (the exception still stops the run; --resume continues from here)
        if rows:
            pd.DataFrame(rows).to_csv(a.out, index=False)
        if tf is not None:
            tf.close()
    d = pd.DataFrame(rows)
    d.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(d)} frames, answered {(d.status == 'ok').sum()}, refused {(d.status == 'refused').sum()}, "
          f"no match {(d.status == 'no_match').sum()}, median {d.ms.median() / 1000:.1f} s/frame")
    if {"lat_gtruth", "lon_gtruth"} <= set(meta.columns) and not a.coarse_only:
        from ppt.scoring import accuracy_score, error_m, ps_points, ps_sigma
        m = meta[["filename", "lat_gtruth", "lon_gtruth", "alt", "cam_fx"]].merge(d, on="filename", suffixes=("_m", ""))
        alt = m["alt_m"] if "alt_m" in m else m["alt"]
        sig = ps_sigma(alt.values, m.cam_fx.values)
        la = m["lat_answer"] if "lat_answer" in m else m["lat"]
        lo = m["lon_answer"] if "lon_answer" in m else m["lon"]
        pts_all = ps_points(error_m(la.values, lo.values, m.lat_gtruth.values, m.lon_gtruth.values), sig)
        pts = ps_points(error_m(m.lat.values, m.lon.values, m.lat_gtruth.values, m.lon_gtruth.values), sig)
        ref = (m.status == "refused").values
        print(f"score answering every frame {accuracy_score(pts_all):.3f} (wrong {(pts_all == -20).sum()}) | "
              f"score as output {accuracy_score(pts):.3f} (wrong {(pts == -20).sum()}, refused {ref.sum()}: "
              f"{(ref & (pts_all == -20)).sum()} wrong, {(ref & (pts_all >= 6)).sum()} within 2 sigma)")


if __name__ == "__main__":
    main()
