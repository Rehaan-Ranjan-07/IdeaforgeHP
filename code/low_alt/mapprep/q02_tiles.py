# low_alt 1.0.0 (2026-12-04). Ported from p1_pipeline (aquibvishesh @ 4f7a57d) code/mapprep/q02_tiles.py; changed: imports geoloc.* -> low_alt.*.
"""Step 2: satellite tiles around the frames -> 256 px -> SAMF embeddings.

Levels: the first N_LEVELS footprints of sat_tiles.footprints() (160 m up,
x1.41 apart; N_LEVELS from common.py, SAMF_EVAL_N_LEVELS). Step 0.4 x
footprint (sat_tiles.STRIDE_FRAC): neighbours overlap 60%. North-up, on each
map's own pixel grid. Each tile goes through sat_tiles.tile_to_samf_px: the
same TAD x2 encoder + area pooling as the queries. Tiles more than half
no-data are dropped.

Area: tiles whose centre lies within the bounding box of every frame's
search circle (RADIUS_M around its search centre, common.priors()). Truth is
not used here.

--needed VARIANT keeps, at each level, only the tiles some frame will
actually search: the frames whose own level it is (q03/q04's search), and the
frames LEVEL_GAP levels up (q04's vote crops search this level). It reads the
footprints and M4 offsets from queries{_VARIANT}.npz, so run q01/q01b first.
On newD1 this cuts ~152k tiles to ~54k. An evaluation shortcut only: the
real submission must tile the whole map, since it cannot know where the test
frames are.

--fine N adds N levels *below* 160 m (113, 80, ...) in a separate folder
tiles_fine/, for q04_vote_cfog.py --fine.

Where scenes overlap, a tile is dropped if any scene earlier in common.MAPS
(newest first) has data at its centre, so each piece of ground is tiled once,
from the newest imagery. The check uses the x64 pyramid copy when
q00_pyramid.py has built it (fast), else a one-pixel read.

Resumable: a level whose .npz exists is skipped.

    python q02_tiles.py
    python q02_tiles.py --needed direct        # only where the direct queries search
    python q02_tiles.py --fine 2               # also 113 m and 80 m, in tiles_fine/
"""
import argparse
import collections
import concurrent.futures
import math
import os
import threading
import time

import numpy as np
import rasterio
from rasterio.windows import Window

from common import MAPS, MODELS, N_LEVELS, OUT, PYRAMID_FACTORS, RADIUS_M, priors, pyramid_path, rows, to_utm
from low_alt import gpu_prep, sat_tiles, uav_query
# from low_alt.samf_embed import SamfEmbedder       # SAMF (kept, not used while the M1 DINOv2+VLAD
                                                     # experiment below is active)
from low_alt.retrieval_model import get_embedder_cls
SamfEmbedder = get_embedder_cls()                   # SAMF by default; GEOLOC_RETRIEVAL_MODEL=dinov2 swaps it

BATCH = 128
LEVEL_GAP = 2           # q04_vote_cfog.py's default: vote crops search two levels below


def search_centres(variant):
    """Per frame: the search centre in map metres (prior + M4 offset when the
    queries file exists) and, if it does, the footprint."""
    p = priors()
    names = [r["filename"] for r in rows()]               # honours SAMF_EVAL_LIMIT
    xy = to_utm([p[n][0] for n in names], [p[n][1] for n in names])
    if variant is None:
        return xy, None
    sfx = f"_{variant}" if variant else ""
    Q = np.load(os.path.join(OUT, f"queries{sfx}.npz"))
    ix = {n: i for i, n in enumerate(names)}
    sel = [ix[n] for n in Q["filename"]]
    off = np.stack([Q["offset_e_m"], Q["offset_n_m"]], axis=1)
    return xy[sel] + off, np.asarray(Q["footprint_m"], float)


_tls = threading.local()


def read_window(fi, c, r, n_x, n_y):
    """One map window, read on a reader thread. rasterio dataset handles must not be shared between threads, so
    each thread opens its own (lazily, once per scene). Returned as read (uint16): the GPU path widens it on the
    GPU, the CPU path takes it exactly as the serial loop always did."""
    ds = getattr(_tls, "ds", None)
    if ds is None:
        ds = _tls.ds = {}
    if fi not in ds:
        ds[fi] = rasterio.open(MAPS[fi])
    return ds[fi].read(1, window=Window(c, r, n_x, n_y))


def prefetched(jobs, fn, pool, depth):
    """Yield (job, fn(*job)) in the order of `jobs`, running fn on `pool` up to `depth` jobs ahead. Order is the
    scan order, so the tiles (and any --reuse bookkeeping) come out exactly as the serial loop produced them."""
    jobs = iter(jobs)
    q = collections.deque()
    for job in jobs:
        q.append((job, pool.submit(fn, *job)))
        if len(q) >= depth:
            break
    while q:
        job, fut = q.popleft()
        yield job, fut.result()
        nxt = next(jobs, None)
        if nxt is not None:
            q.append((nxt, pool.submit(fn, *nxt)))


def aoi(xy, pad):
    return xy[:, 0].min() - pad, xy[:, 0].max() + pad, xy[:, 1].min() - pad, xy[:, 1].max() + pad


def plan_levels(n_fine):
    """[(folder, label, footprint)] in the order they are built: the normal
    ladder first, then any extra levels below its floor."""
    out = [("tiles", f"L{k:02d}", f) for k, f in enumerate(sat_tiles.footprints()[:N_LEVELS])]
    foot = sat_tiles.MIN_FOOTPRINT_M
    for k in range(n_fine):
        foot /= sat_tiles.LEVEL_RATIO
        out.append(("tiles_fine", f"F{k:02d}", round(foot, 3)))
    return out


def needed_discs(ladder, k, xy, foot):
    """(centres, radii) of the ground level k must cover: each frame that
    searches level k directly, and each frame whose vote crops search it."""
    lev = np.array([int(np.argmin(np.abs(np.log(np.array(ladder) / f)))) for f in foot])
    T = ladder[k]
    direct = lev == k
    vote = lev == k + LEVEL_GAP
    c = np.concatenate([xy[direct], xy[vote]])
    # vote crops are centred up to half a footprint from the frame centre
    r = np.concatenate([np.full(direct.sum(), RADIUS_M + T / 2),
                        RADIUS_M + T / 2 + foot[vote] / 2])
    return c, r


class Coverage:
    """'Does scene j have data at (x, y)?', from its x64 pyramid copy when
    there is one (a few MB in memory), else a one-pixel read."""

    def __init__(self, srcs):
        self.srcs = srcs
        self.coarse = []
        for p in MAPS:
            q = pyramid_path(p, PYRAMID_FACTORS[-1])
            if os.path.exists(q) and os.path.exists(q + ".done"):
                with rasterio.open(q) as d:
                    self.coarse.append((d.read(1) != (d.nodata or 0), d.transform, d.height, d.width))
            else:
                self.coarse.append(None)

    def has(self, j, x, y):
        cj = self.coarse[j]
        if cj is not None:
            m, t, h, w = cj
            c, r = ~t * (x, y)
            r, c = int(r), int(c)
            return 0 <= r < h and 0 <= c < w and bool(m[r, c])
        s = self.srcs[j]
        r, c = s.index(x, y)
        if not (0 <= r < s.height and 0 <= c < s.width):
            return False
        return s.read(1, window=Window(c, r, 1, 1))[0, 0] != (s.nodata or 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fine", type=int, default=0, help="extra levels below 160 m, written to tiles_fine/")
    ap.add_argument("--needed", nargs="?", const="", default=None, metavar="VARIANT",
                    help="tile each level only where some frame searches it (needs queries{_VARIANT}.npz)")
    ap.add_argument("--whole-map", action="store_true",
                    help="tile the map's whole extent (needs no frames and no queries): what code/preprocess does at the end-term")
    ap.add_argument("--reuse", metavar="OUT_DIR",
                    help="an earlier run's output folder made with the same map, levels and resize: its tiles "
                         "are copied where still needed and only the missing ones are cut and embedded. Tiles "
                         "sit on each scene's fixed grid, so a reused tile is the one this run would make.")
    ap.add_argument("--gpu-prep", choices=["auto", "on", "off"], default="auto",
                    help="per-tile pixel work (valid mask, percentile stretch, area pooling) on the GPU "
                         "(low_alt/gpu_prep.py, same maths as the CPU path). auto: on when CUDA is there and "
                         "GEOLOC_TAD=off; on: refuse to start if that is not possible; off: the old CPU path")
    ap.add_argument("--read-workers", type=int, default=min(8, os.cpu_count() or 1),
                    help="threads reading map windows ahead of the GPU (each opens its own rasterio handles)")
    ap.add_argument("--prefetch", type=int, default=0,
                    help="windows read ahead at most (default 2 x --read-workers)")
    ap.add_argument("--prefetch-gb", type=float, default=4.0,
                    help="host memory the read-ahead windows may use together; the big levels (a window is "
                         "0.3 GB at 3.6 km) get fewer windows ahead than the small ones")
    ap.add_argument("--batch", type=int, default=BATCH,
                    help="tiles per embedder call (default %(default)s; raise it while GPU memory allows)")
    a = ap.parse_args()
    if a.whole_map:
        # END-TERM: preprocessing knows only the map, never the test frames. Tile its whole extent (tiles more than half no-data are
        # dropped as always), instead of the area around the frames' search circles.
        bs = [rasterio.open(p) for p in MAPS]
        xy = np.array([[b.bounds.left, b.bounds.bottom] for b in bs] + [[b.bounds.right, b.bounds.top] for b in bs], float)
        for b in bs:
            b.close()
        foot, pad = None, 0.0
    else:
        xy, foot = search_centres(a.needed)
        pad = RADIUS_M + 100 + (float(np.max(foot)) if foot is not None else 0.0)
    ladder = sat_tiles.footprints()[:N_LEVELS]
    x0, x1, y0, y1 = aoi(xy, pad)
    print(f"AOI {(x1 - x0) / 1000:.1f} x {(y1 - y0) / 1000:.1f} km, {len(MAPS)} map files, "
          f"{len(ladder)} levels ({ladder[0]:.0f}-{ladder[-1]:.0f} m)"
          + (", only where needed" if foot is not None else ""), flush=True)
    tad = uav_query.load_tad(MODELS)
    samf = SamfEmbedder(MODELS)
    srcs = [rasterio.open(p) for p in MAPS]
    cover = Coverage(srcs)

    # GPU use: tile pixel prep on the GPU, map reads on reader threads, embedder in big batches
    import torch
    device = str(getattr(samf, "device", None) or ("cuda" if torch.cuda.is_available() else "cpu"))
    gpu_ok, why_not = gpu_prep.supported(tad, device)
    if a.gpu_prep == "on" and not gpu_ok:
        raise SystemExit(f"--gpu-prep on, but GPU prep is not possible: {why_not}")
    use_gpu = gpu_ok and a.gpu_prep != "off"
    if use_gpu:
        torch.backends.cudnn.benchmark = True                   # fixed 256 px input: let cuDNN pick kernels once
    workers = max(1, a.read_workers)
    depth = a.prefetch or 2 * workers
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="tile-read")
    print(f"tile prep: {'GPU' if use_gpu else 'CPU (' + (why_not or '--gpu-prep off') + ')'}; "
          f"{workers} reader threads, {depth} windows ahead, embedder batch {a.batch}", flush=True)

    def prep(win, nodata):
        """One window -> (256 px tile or None, valid fraction): GPU when it applies, else the CPU function."""
        if use_gpu and gpu_prep.usable(win.shape):
            return gpu_prep.tile_to_samf_px_gpu(win, nodata, device)
        return sat_tiles.tile_to_samf_px(win, nodata, tad)

    for folder, label, foot_m in plan_levels(a.fine):
        tdir = os.path.join(OUT, folder)
        os.makedirs(tdir, exist_ok=True)
        if os.path.exists(os.path.join(tdir, f"{label}.npz")):
            print(f"{label} {foot_m:.0f} m: already there, skipped", flush=True)
            continue
        discs = None
        if foot is not None and folder == "tiles":
            discs = needed_discs(ladder, ladder.index(foot_m), xy, foot)
            if not len(discs[0]):
                print(f"{label} {foot_m:.0f} m: no frame searches this level, written empty", flush=True)
        t0 = time.time()
        centres, files, embs, pending = [], [], [], []
        old = {}                                       # (round x, round y) -> (scene, embedding) to reuse
        if a.reuse:
            rp = os.path.join(a.reuse, folder, f"{label}.npz")
            if os.path.exists(rp):
                R = np.load(rp)
                if abs(float(R["footprint_m"]) - foot_m) > 1e-3:
                    raise SystemExit(f"{rp}: footprint {float(R['footprint_m'])} != {foot_m}")
                for (x, y), fi_old, e in zip(R["utm"].reshape(-1, 2), R["map_ix"], R["emb"]):
                    old[(round(float(x), 2), round(float(y), 2))] = (int(fi_old), e)
        n_reused = 0
        rows = []                                      # one embedding per kept tile, in centre order

        def flush():
            # pending: (row index, 256 px tile); new tiles are embedded in full batches and slotted
            # back into place, so reused and new tiles can interleave without shrinking the batches
            if pending:
                e = samf.tiles01([q for _, q in pending]).astype(np.float16)
                for (ix, _), v in zip(pending, e):
                    rows[ix] = v
                pending.clear()

        n_seen, n_done, t_heartbeat = 0, 0, time.time()        # progress visibility: this loop can run
                                                                 # for hours on a heavily-overlapping level
                                                                 # with no other output otherwise
        for fi, src in enumerate(srcs):
            if discs is not None and not len(discs[0]):
                break
            mx, my = sat_tiles.metres_per_pixel(src)
            n_x, n_y = round(foot_m / mx), round(foot_m / my)
            sx, sy = round(foot_m * sat_tiles.STRIDE_FRAC / mx), round(foot_m * sat_tiles.STRIDE_FRAC / my)
            t = src.transform
            # origins on the map's grid (multiples of the step) whose centres fall in the AOI
            c_lo = max(0, math.ceil(((x0 - t.c) / mx - n_x / 2) / sx) * sx)
            c_hi = min(src.width - n_x, int(((x1 - t.c) / mx - n_x / 2)))
            r_lo = max(0, math.ceil(((t.f - y1) / my - n_y / 2) / sy) * sy)
            r_hi = min(src.height - n_y, int(((t.f - y0) / my - n_y / 2)))
            # 1. scan: the tiles this scene contributes, in scan order (cheap; no pixels are read yet)
            plan = []                                  # (cx, cy, c, r, embedding to reuse or None)
            for r in range(r_lo, r_hi + 1, sy):
                cy = t.f - (r + n_y / 2) * my
                for c in range(c_lo, c_hi + 1, sx):
                    cx = t.c + (c + n_x / 2) * mx
                    n_seen += 1
                    if time.time() - t_heartbeat >= 30:
                        print(f"  {label}: {n_seen} candidates visited, {len(plan)} planned in this scene "
                              f"(scene {fi + 1}/{len(srcs)}), {time.time() - t0:.0f} s elapsed", flush=True)
                        t_heartbeat = time.time()
                    if discs is not None and not (np.hypot(discs[0][:, 0] - cx, discs[0][:, 1] - cy)
                                                  <= discs[1]).any():
                        continue
                    if any(cover.has(j, cx, cy) for j in range(fi)):
                        continue
                    hit = old.get((round(cx, 2), round(cy, 2)))
                    plan.append((cx, cy, c, r, np.asarray(hit[1], np.float16)
                                 if hit is not None and hit[0] == fi else None))
            # 2. reader threads cut the windows ahead of time; this thread preps and embeds them in scan order,
            #    so the output is identical to the serial loop's (same tiles, same order)
            reads = [(fi, c, r, n_x, n_y) for _, _, c, r, e in plan if e is None]
            # read-ahead bounded by memory: a window is n_x * n_y * 2 bytes (uint16), 0.3 GB at the 3.6 km level
            ahead = max(2, min(depth, int(a.prefetch_gb * 1e9 // max(n_x * n_y * 2, 1))))
            stream = prefetched(reads, read_window, pool, ahead)
            for cx, cy, c, r, e in plan:
                if e is not None:
                    rows.append(e)
                    centres.append((cx, cy))
                    files.append(fi)
                    n_reused += 1
                    continue
                _, win = next(stream)
                q, _ = prep(win, src.nodata)
                n_done += 1
                if time.time() - t_heartbeat >= 30:
                    print(f"  {label}: {n_done} tiles read+prepped, {len(centres)} kept "
                          f"(scene {fi + 1}/{len(srcs)}), {time.time() - t0:.0f} s elapsed", flush=True)
                    t_heartbeat = time.time()
                if q is None:
                    continue
                rows.append(None)
                centres.append((cx, cy))
                files.append(fi)
                pending.append((len(rows) - 1, q))
                if len(pending) >= a.batch:
                    flush()
            flush()
        emb = np.stack(rows) if rows else np.zeros((0, SamfEmbedder.dim), np.float16)
        utm = np.array(centres, np.float64).reshape(-1, 2)
        np.savez(os.path.join(tdir, f"{label}.npz"), emb=emb, utm=utm,
                 map_ix=np.array(files, np.int8), footprint_m=foot_m, stride_m=foot_m * sat_tiles.STRIDE_FRAC)
        print(f"{label} {foot_m:.0f} m: {len(centres)} tiles in {time.time() - t0:.0f} s"
              + (f" ({n_reused} reused, {len(centres) - n_reused} new)" if a.reuse else ""), flush=True)
    pool.shutdown(wait=True)
    for s in srcs:
        s.close()


if __name__ == "__main__":
    main()
