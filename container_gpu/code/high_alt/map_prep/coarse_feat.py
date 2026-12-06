"""Build and load precomputed coarse CFOG features of the whole map (high_alt 7.2.0).

Opt-in: off in serve's settings (coarse_precomputed False) and not built by code/preprocess.

Why
---
The whole-area coarse search (runner/area.py) reads a map window of +-5 km plus the photo footprint at the coarse pixel
size g_c on every frame, then computes its CFOG features (9 edge-direction channels). The window read alone decodes
10-100 Mpx of map. Only the map half of the coarse score depends on the map, so it is computed here once, offline, for
the whole map at a ladder of pixel sizes; a frame then crops and warps the level that matches its g_c instead.

What is built (high_alt.map_prep.prepare.run(build_coarse=True))
-----------------------------------------------------------------
<preprocess>/high_alt/coarse_feat/
    coarse_feat.json                 manifest: FEAT_VERSION, CRS, settings, per level grid + stretch + SHA-256
    g<gsd>.feat.npy                  (H, W, 9) uint8, CFOG x 255, grid of the feature CRS at pixel size gsd
    g<gsd>.valid.npy                 (H, W) uint8, 1 where the map has data
One grid covers the union of all map files (the first file wins where they overlap, like geo.MosaicRaster). Feature
CRS: the map's own CRS when it is projected in metres, else the UTM zone of the map centre. Ladder: LADDER (2.0 ... 22.6 m,
4 steps per octave). Per level: greyscale from the map (visible bands, as geo.OrthoRaster) area-averaged onto the grid
(GDAL warp, average, from the cached copy that still has >= 2 source pixels per grid pixel), then runner.area.cfog_torch
with the same settings as the on-the-fly coarse features (Sobel ksize of the run, 9 orientations, sigma 1.0 / 2.5), tile
by tile with an overlap of the edge-kernel support.

Differences from the on-the-fly features (the coarse scores therefore move a little; validate on the development set
before use):
  - contrast stretch and masked-pixel fill: one 1 / 99 % stretch and median for the whole level, not per window;
  - area average onto the grid (GDAL warp) instead of sample_window's decimated read + bilinear warp;
  - the window is resampled from the grid (bilinear on the features, nearest on the mask) and its orientation channels
    are interpolated by the angle between the grid and true north (UTM grid convergence), see Bound.window();
  - uint8 quantisation (step 1/255 on unit-norm features), re-normalised per pixel after the warp;
  - the coarse pixel size is rounded up to the next ladder value (at most 19 % coarser, so the window never exceeds max_px).
The precise checks, the re-check, the height sweep and the tile votes do not use these features (their windows are small
and follow the photo pixel), so the refusal statistic (tile consensus) is computed exactly as before.

Serve (runner/serve.py, setting coarse_precomputed, False by default): CoarseFeatures.load(dir) (SHA-256 verified,
memory-mapped); then, for each frame, the Locator passes CoarseFeatures.bind(lat_sc, lon_sc) to the coarse search.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np

FEAT_VERSION = 1
SUBDIR = "coarse_feat"
MANIFEST = "coarse_feat.json"
STEPS_PER_OCTAVE = 4
LADDER = tuple(round(2.0 * 2 ** (i / STEPS_PER_OCTAVE), 4) for i in range(15))     # 2.0, 2.378, ..., 22.627 m
N_ORIENT, SIGMA_GRAD, SIGMA_SPACE = 9, 1.0, 2.5                                      # = cfog_torch defaults (coarse search)
TILE = 2048                                                                          # grid pixels per block side
SAMPLE_PX = 4_000_000                                                                # pixels sampled for the stretch


# ----------------------------------------------------------------------------------------------- grid and sources
def feature_crs(paths):
    """Return the feature grid's CRS: the first map's CRS when projected in metres, else the UTM zone of the map centre."""
    import rasterio
    from pyproj import CRS
    from rasterio.warp import transform_bounds
    with rasterio.open(paths[0]) as ds:
        crs = CRS.from_user_input(ds.crs.to_wkt())
        if crs.is_projected and float(crs.axis_info[0].unit_conversion_factor) == 1.0:
            return crs
        left, bottom, right, top = transform_bounds(ds.crs, "EPSG:4326", *ds.bounds)
    from high_alt.map_prep.geo import utm_epsg
    return CRS.from_epsg(utm_epsg((bottom + top) / 2.0, (left + right) / 2.0))


def _union_bounds(paths, crs):
    """Return (left, bottom, right, top) of the union of the map files, in `crs`."""
    import rasterio
    from rasterio.warp import transform_bounds
    b = []
    for p in paths:
        with rasterio.open(p) as ds:
            b.append(transform_bounds(ds.crs, crs.to_wkt(), *ds.bounds, densify_pts=21))
    b = np.array(b, float)
    return float(b[:, 0].min()), float(b[:, 1].min()), float(b[:, 2].max()), float(b[:, 3].max())


def _sources(path):
    """Return [(pixel size m, file)] of one map file: the file itself and its hashed cached copies (where they exist)."""
    import rasterio
    from high_alt.map_prep import cache
    from high_alt.map_prep.geo import pixel_size_m
    with rasterio.open(path) as ds:
        out = [(pixel_size_m(ds), str(path))]
    try:
        _d, _m, copies = cache.paths_for(path)
        for k, q in copies.items():
            if Path(q).is_file():
                out.append((out[0][0] * k, str(q)))
    except cache.CacheError:
        pass
    return sorted(out)


def _pick(sources, g):
    """Return the coarsest source that still has >= 2 source pixels per grid pixel (else the finest)."""
    best = sources[0]
    for r, p in sources:
        if r <= g / 2.0 + 1e-9:
            best = (r, p)
    return best[1]


def _grey_block(datasets, dst_transform, crs_wkt, w, h):
    """Return (grey float32, valid bool): the map's greyscale on an (h, w) grid block, area-averaged; first file wins."""
    import cv2
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import reproject
    out = np.zeros((h, w), np.float32)
    valid = np.zeros((h, w), bool)
    for ds, bands in datasets:
        nod = ds.nodata if ds.nodata is not None else 0
        planes = []
        for b in bands[:3] if len(bands) >= 3 else bands[:1]:
            a = np.zeros((h, w), np.float32)
            reproject(source=rasterio.band(ds, b), destination=a, src_transform=ds.transform,
                      src_crs=ds.crs, src_nodata=nod, dst_transform=dst_transform, dst_crs=crs_wkt, dst_nodata=0,
                      resampling=Resampling.average)
            planes.append(a)
        if len(planes) == 3:
            img = cv2.cvtColor(np.ascontiguousarray(np.stack(planes, -1)), cv2.COLOR_RGB2GRAY)
            v = np.max(np.stack(planes, -1), -1) > 0
        else:
            img = planes[0]
            v = img > 0
        fill = v & ~valid
        out[fill] = img[fill]
        valid |= fill
    return out, valid


def _level_file(g):
    return f"g{g:07.3f}"


def _sha256(path, chunk=1 << 22):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------- build
def build(map_paths, out_dir, log=print, ladder=LADDER, edge_ksize=3, tile=TILE) -> dict:
    """Build the feature levels of the maps `map_paths` (the files serve opens, in their order) into out_dir.

    Uses the hashed cached copies when the cache root is set (prepare.run builds the cache first). Returns the manifest.
    """
    import rasterio
    from rasterio.transform import Affine
    from high_alt.map_prep.geo import visible_bands
    from high_alt.runner.area import cfog_torch
    from high_alt.runner.matching import dense
    t_all = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    man_path = out_dir / MANIFEST
    if man_path.exists():
        man_path.unlink()                                   # a failed build leaves no manifest
    paths = [str(p) for p in map_paths]
    crs = feature_crs(paths)
    crs_wkt = crs.to_wkt()
    left, bottom, right, top = _union_bounds(paths, crs)
    srcs = [_sources(p) for p in paths]
    edge_prev = dict(dense.EDGE)
    dense.set_edge(ksize=edge_ksize)
    pad = max(24, dense.edge_support_px(SIGMA_GRAD, SIGMA_SPACE))
    levels = {}
    try:
        for g in ladder:
            t0 = time.perf_counter()
            x0, y0 = math.floor(left / g) * g, math.ceil(top / g) * g
            W, H = int(math.ceil((right - x0) / g)), int(math.ceil((y0 - bottom) / g))
            tr = Affine(g, 0.0, x0, 0.0, -g, y0)
            opened = []
            for s in srcs:
                ds = rasterio.open(_pick(s, g), OVERVIEW_LEVEL="NONE")
                opened.append((ds, visible_bands(ds, verbose=False) if ds.count >= 4 else list(range(1, ds.count + 1))))
            stem = _level_file(g)
            tmp = out_dir / f"{stem}.gray.tmp.npy"
            gray = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(H, W))
            vals = []
            step = max(1, int(math.sqrt(W * H / SAMPLE_PX)))
            for r0 in range(0, H, tile):                     # pass 1: greyscale on the grid and a sample for the stretch
                for c0 in range(0, W, tile):
                    h, w = min(tile, H - r0), min(tile, W - c0)
                    a, v = _grey_block(opened, tr * Affine.translation(c0, r0), crs_wkt, w, h)
                    a[~v] = 0.0
                    gray[r0:r0 + h, c0:c0 + w] = a
                    s = a[(-r0) % step::step, (-c0) % step::step]
                    vals.append(s[s > 0])
            for ds, _b in opened:
                ds.close()
            v = np.concatenate(vals) if vals else np.zeros(0, np.float32)
            if v.size < 1000:
                log(f"  coarse features {g:.3f} m: map has < 1000 valid grid pixels; level skipped")
                del gray
                tmp.unlink()
                continue
            lo, hi = (float(x) for x in np.percentile(v, [1, 99]))
            fill = float(np.median(np.clip((v.astype(np.float64) - lo) / max(hi - lo, 1e-6), 0, 1)))
            fpath, vpath = out_dir / f"{stem}.feat.npy", out_dir / f"{stem}.valid.npy"
            feat = np.lib.format.open_memmap(fpath, mode="w+", dtype=np.uint8, shape=(H, W, N_ORIENT))
            vmask = np.lib.format.open_memmap(vpath, mode="w+", dtype=np.uint8, shape=(H, W))
            for r0 in range(0, H, tile):                     # pass 2: CFOG tile by tile with an overlap of `pad`
                for c0 in range(0, W, tile):
                    h, w = min(tile, H - r0), min(tile, W - c0)
                    ya, xa, yb, xb = max(0, r0 - pad), max(0, c0 - pad), min(H, r0 + h + pad), min(W, c0 + w + pad)
                    blk = np.asarray(gray[ya:yb, xa:xb])
                    m = blk > 0
                    sl = (slice(r0 - ya, r0 - ya + h), slice(c0 - xa, c0 - xa + w))
                    vmask[r0:r0 + h, c0:c0 + w] = m[sl]
                    if not m[sl].any():
                        feat[r0:r0 + h, c0:c0 + w] = 0
                        continue
                    F = cfog_torch(blk, m, N_ORIENT, SIGMA_GRAD, SIGMA_SPACE, lohi=(lo, hi), fill=fill)
                    feat[r0:r0 + h, c0:c0 + w] = np.clip(np.rint(F[sl] * 255.0), 0, 255).astype(np.uint8)
            feat.flush()
            vmask.flush()
            del feat, vmask, gray
            tmp.unlink()
            levels[f"{g:.4f}"] = dict(gsd=g, feat=fpath.name, valid=vpath.name, width=W, height=H, x0=x0, y0=y0,
                                      lo=lo, hi=hi, fill=fill, bytes=fpath.stat().st_size + vpath.stat().st_size,
                                      feat_sha256=_sha256(fpath), valid_sha256=_sha256(vpath),
                                      seconds=round(time.perf_counter() - t0, 1))
            log(f"  coarse features {g:.3f} m: {W}x{H} px, {levels[f'{g:.4f}']['bytes'] / 2**20:.0f} MB, "
                f"{time.perf_counter() - t0:.0f} s")
    finally:
        dense.EDGE.clear()
        dense.EDGE.update(edge_prev)
    man = dict(feat_version=FEAT_VERSION, created=time.strftime("%Y-%m-%dT%H:%M:%S"), crs=crs_wkt,
               settings=dict(n_orient=N_ORIENT, sigma_grad=SIGMA_GRAD, sigma_space=SIGMA_SPACE, edge_ksize=int(edge_ksize),
                             stretch="1/99 % and median per level", quant="uint8 x 255", tile=tile, pad=pad),
               maps=[Path(p).name for p in paths], levels=levels,
               total_bytes=sum(L["bytes"] for L in levels.values()), seconds=round(time.perf_counter() - t_all, 1))
    tmpm = man_path.with_name(MANIFEST + ".tmp")
    tmpm.write_text(json.dumps(man, indent=1), encoding="utf-8")
    os.replace(tmpm, man_path)
    log(f"  coarse features: {len(levels)} levels, {man['total_bytes'] / 2**30:.2f} GB, {man['seconds']:.0f} s -> {out_dir}")
    return man


# ----------------------------------------------------------------------------------------------- serve
class CoarseFeatures:
    """Hold one preprocessing output's precomputed levels, memory-mapped; bind(lat0, lon0) returns a per-frame accessor."""

    def __init__(self, folder, man, levels):
        from pyproj import CRS
        self.folder, self.man, self.levels = Path(folder), man, levels      # levels: {gsd: (meta, feat mmap, valid mmap)}
        self.crs = CRS.from_wkt(man["crs"])
        self.ladder = tuple(sorted(levels))
        self.edge_ksize = int(man["settings"]["edge_ksize"])

    @classmethod
    def load(cls, folder, verify=True, log=print):
        """Read and check <folder>/coarse_feat.json; verify=True re-hashes every level (SHA-256). Raises RuntimeError."""
        folder = Path(folder)
        mp = folder / MANIFEST
        if not mp.is_file():
            raise RuntimeError(f"no precomputed coarse features at {mp}")
        man = json.loads(mp.read_text(encoding="utf-8"))
        if man.get("feat_version") != FEAT_VERSION:
            raise RuntimeError(f"{mp}: feat_version {man.get('feat_version')} != {FEAT_VERSION}; re-run code/preprocess")
        s = man["settings"]
        if (s["n_orient"], s["sigma_grad"], s["sigma_space"]) != (N_ORIENT, SIGMA_GRAD, SIGMA_SPACE):
            raise RuntimeError(f"{mp}: built with other CFOG settings {s}")
        levels = {}
        for meta in man["levels"].values():
            fp, vp = folder / meta["feat"], folder / meta["valid"]
            if verify and (_sha256(fp) != meta["feat_sha256"] or _sha256(vp) != meta["valid_sha256"]):
                raise RuntimeError(f"{fp}: SHA-256 differs from {mp}; re-run code/preprocess")
            f, v = np.load(fp, mmap_mode="r"), np.load(vp, mmap_mode="r")
            if f.shape != (meta["height"], meta["width"], N_ORIENT) or v.shape != (meta["height"], meta["width"]):
                raise RuntimeError(f"{fp}: shape {f.shape} does not match {mp}")
            levels[float(meta["gsd"])] = (meta, f, v)
        if not levels:
            raise RuntimeError(f"{mp}: no levels")
        out = cls(folder, man, levels)
        log(f"coarse features: {len(levels)} levels {out.ladder[0]:.2f}-{out.ladder[-1]:.2f} m, "
            f"{man['total_bytes'] / 2**30:.2f} GB, sobel{out.edge_ksize}{' (verified)' if verify else ''} [{folder}]")
        return out

    def snap(self, g):
        """Return the smallest ladder pixel size >= g (m) that is at most one ladder step coarser than g.

        One step is 2 ** (1 / STEPS_PER_OCTAVE), +19 %. Returns None when there is none (g outside the ladder); the caller
        then computes the features on the fly.
        """
        for x in self.ladder:
            if x >= g * (1.0 - 1e-9):
                return x if x <= g * 2 ** (1.0 / STEPS_PER_OCTAVE) * (1.0 + 1e-9) else None
        return None

    def bind(self, lat0, lon0):
        """Return a Bound accessor for a local frame centred at (lat0, lon0)."""
        return Bound(self, lat0, lon0)


class Bound:
    """Read the features in one frame's local frame (origin = the search centre, as runner.locate's LocalFrame)."""

    def __init__(self, cf: CoarseFeatures, lat0, lon0):
        from high_alt.map_prep.geo import LocalFrame
        self.cf = cf
        self.frame = LocalFrame(lat0, lon0, cf.crs)

    def snap(self, g):
        return self.cf.snap(g)

    def window(self, win, as_tensor=False):
        """Return (features, valid) of the north-up local window `win` (pixel size = a ladder value).

        Features are (win.height, win.width, 9): a torch tensor on the compute device when as_tensor, else numpy float32.
        """
        import cv2
        import torch
        from high_alt.common.device import device
        lv = self.cf.levels.get(float(win.gsd))
        if lv is None:
            raise ValueError(f"window pixel {win.gsd} m is not a ladder level {self.cf.ladder}")
        meta, feat, valid = lv
        g, x0, y0 = float(meta["gsd"]), float(meta["x0"]), float(meta["y0"])
        W, H = win.width, win.height
        # Window pixel -> (N, E) -> feature-CRS (x, y) -> grid pixel (centre based); affine end to end, as in sample_window.
        xy = self.frame.ne_to_xy(win.px_to_ne(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])))
        c3 = (xy[:, 0] - x0) / g - 0.5
        r3 = (y0 - xy[:, 1]) / g - 0.5
        ca, cx, cy = c3[0], c3[1] - c3[0], c3[2] - c3[0]
        ra, rx, ry = r3[0], r3[1] - r3[0], r3[2] - r3[0]
        kx, ky = np.array([0, W - 1, 0, W - 1], float), np.array([0, 0, H - 1, H - 1], float)
        cc, rr = ca + cx * kx + cy * ky, ra + rx * kx + ry * ky
        c0, c1 = max(0, int(np.floor(cc.min())) - 2), min(feat.shape[1], int(np.ceil(cc.max())) + 3)
        r0, r1 = max(0, int(np.floor(rr.min())) - 2), min(feat.shape[0], int(np.ceil(rr.max())) + 3)
        out = np.zeros((N_ORIENT, H, W), np.uint8)               # channel-first, so the planes below are contiguous
        vm = np.zeros((H, W), np.uint8)
        if c1 > c0 and r1 > r0:
            M = np.array([[cx, cy, ca - c0], [rx, ry, ra - r0]])
            crop = feat[r0:r1, c0:c1]
            flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
            for k in range(0, N_ORIENT, 3):
                wk = cv2.warpAffine(np.ascontiguousarray(crop[..., k:k + 3]), M, (W, H), flags=flags, borderValue=0)
                out[k:k + 3] = wk.transpose(2, 0, 1)
                del wk
            vm = cv2.warpAffine(np.ascontiguousarray(valid[r0:r1, c0:c1]), M, (W, H),
                                flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0)
        rv = vm.astype(bool)
        # Orientation: a direction at angle phi in the window lies at phi + alpha on the grid (alpha = grid angle of the
        # window's x axis), so window channel k = grid channel k + alpha / (pi / 9), interpolated circularly.
        shift = math.atan2(rx, cx) * N_ORIENT / math.pi
        self.last_shift = shift                                   # channel shift, exposed for inspection and tests
        # Memory (CPU and GPU share the Orin's 16 GB): the uint8 crop goes to the device as is (H*W*9 bytes) and the float
        # output is filled one channel at a time, so the peak is ~1.25 x the float32 window (a 5000 px window: ~1.2 GB),
        # below the on-the-fly path (cfog_torch keeps several float32 9-channel copies alive).
        dev = device() if as_tensor else "cpu"
        with torch.no_grad():
            U = torch.from_numpy(out).to(dev)
            del out
            R = torch.empty(U.shape, dtype=torch.float32, device=dev)  # (9, H, W)
            i0 = int(math.floor(shift))
            f = shift - i0
            for k in range(N_ORIENT):
                a, b = (k + i0) % N_ORIENT, (k + i0 + 1) % N_ORIENT
                if abs(shift) > 1e-6:
                    torch.add(U[a].float().mul_((1.0 - f) / 255.0), U[b].float(), alpha=f / 255.0, out=R[k])
                else:
                    torch.div(U[k].float(), 255.0, out=R[k])
            del U
            nrm = torch.zeros(R.shape[1:], dtype=torch.float32, device=dev)
            for k in range(N_ORIENT):                                 # plane by plane (a strided norm is slow on CPU)
                nrm.addcmul_(R[k], R[k])
            nrm.sqrt_().add_(1e-6)
            nrm.reciprocal_().mul_(torch.from_numpy(rv).to(dev))     # 1 / (|R| + 1e-6), 0 outside the map
            R.mul_(nrm[None])
            del nrm
            R = R.permute(1, 2, 0)                                    # (H, W, 9) view, as cfog_torch(as_tensor=True)
        return (R if as_tensor else R.numpy()), rv
