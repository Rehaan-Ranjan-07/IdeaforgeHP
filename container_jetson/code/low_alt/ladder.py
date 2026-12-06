"""Precomputed map ladder for the CFOG rerank: candidate map windows are cropped from levels built once in preprocessing.

The windows are cropped instead of being read from the GeoTIFF pyramid (and, in "cfog" mode, instead of having their CFOG
computed). Motivation: the CFOG step (3.2 s of 16.5 s per frame on the Jetson, 4 Dec 2026) reads up to ~400 map windows
per frame through rasterio (deflate decode + average resampling) and computes their CFOG on the GPU. The windows are at
the rerank's pixel size (2 x the frame's pixel for the main pass, T / 128 for the refine pass), centred on the candidates;
only the pixel size and the centre depend on the frame. The map is therefore resampled once onto a ladder of pixel sizes;
a frame rounds its pixel size up to the next ladder level (at most one step, +19 % at 4 steps per octave) and crops whole
pixels.

What is built (preprocessing, low_alt/preprocess.py -> build(); everything under <preprocess>/low_alt/ladder/):
    manifest.json             levels, grid, stretch, sizes, settings, versions
    g<gsd>.grey.npy           (H, W) uint16: area mean of the map on the grid (cfog.compose_box, the same composition as
                              read_box: first scene with data wins, pyramid copy chosen with the run's `oversample`);
                              0 = no-data (a real 0 becomes 1, as in the pyramid)
    g<gsd>.cfog.npy           (H, W, 9) uint8, "cfog" levels only (pixel >= cfog_min_m): cfog_t of the whole level with
                              one contrast stretch (1 / 99 % of the level) and one normaliser (median of the maxima of
                              192 px windows) instead of one per window; x 255
Sizes per 100 km2 of map (4 steps per octave): grey 1-32 m ~0.7 GB; cfog 2-32 m ~0.8 GB. Settings: low_alt/speed.json "ladder".

Serve (cfog.Reranker; speed.json ladder.use or GEOLOC_LOW_LADDER = off | grey | cfog; memory-mapped, so the
ladder's size on disk does not count against RAM: a frame pages in only the windows it crops):
    grey   crop + the read_box stretch + cfog_t on the GPU, as before: only the map read is replaced. Differences from
           read_box: the pixel size is the ladder level (<= +19 %), the window lies on whole grid pixels (its true
           centre is used for the position, so no position bias), the area mean is taken on the grid.
    cfog   crop of the precomputed features straight into the NCC: no read, no map-side cfog_t. Also differs in the
           stretch / normaliser (whole level instead of per window) and the uint8 quantisation.
Both change the CFOG peak / PSR slightly, and those feed the frozen answer rule: check on the dev set before enabling.
"""
import json
import math
import os
import time

import numpy as np

LADDER_VERSION = 1
SUBDIR = "ladder"
MANIFEST = "manifest.json"
DEFAULTS = dict(use="off", build=["grey", "cfog"], min_m=1.0, max_m=32.0, steps_per_octave=4, cfog_min_m=2.0, tile=2048)
CFOG_KW = dict(sigma=1.5, chan="soft", grad="sobel", osmooth=True)      # = cfog_t defaults, as used by the Reranker.
NORM_WIN = 192                                                          # Normaliser window side (a rerank window).


def speed():
    """Return low_alt/speed.json (1.2.0 speed settings, separate from the frozen constants.json); {} when missing."""
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "speed.json")
    if not os.path.isfile(p):
        return {}
    with open(p) as fh:
        return json.load(fh)


def settings(constants=None):
    """Return the ladder settings: DEFAULTS, updated by speed.json "ladder", then by constants["ladder"] when given (tests)."""
    out = dict(DEFAULTS)
    for src in (speed().get("ladder"), (constants or {}).get("ladder")):
        out.update({k: v for k, v in (src or {}).items() if not k.startswith("_")})
    return out


def levels(cfg):
    """Return the ladder pixel sizes (m): min_m x 2 ** (i / steps_per_octave) up to max_m."""
    n = int(math.floor(math.log2(cfg["max_m"] / cfg["min_m"]) * cfg["steps_per_octave"] + 1e-9)) + 1
    return [round(cfg["min_m"] * 2 ** (i / cfg["steps_per_octave"]), 4) for i in range(n)]


def _name(g):
    """Return the file stem of ladder level g."""
    return f"g{g:08.4f}"


def _union(srcs):
    """Return the union (left, bottom, right, top) of the scenes' bounds."""
    b = np.array([tuple(s.bounds) for s in srcs], float)
    return b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()


# ----------------------------------------------------------------------------------------------- build
def build(srcs, out_dir, log=print, constants=None):
    """Build every ladder level of the map scenes `srcs` (serve_support.open_maps, with their pyramid) into out_dir.
    Returns the manifest dict. Raises on failure (the caller decides whether that is fatal)."""
    import torch
    from . import cfog as C
    from . import versions
    constants = constants or {}
    cfg = settings(constants)
    oversample = float(constants.get("oversample", 2.0))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(out_dir, exist_ok=True)
    man_path = os.path.join(out_dir, MANIFEST)
    if os.path.exists(man_path):
        os.remove(man_path)                                 # A failed build leaves no manifest.
    left, bottom, right, top = _union(srcs)
    tile = int(cfg["tile"])
    pad = int(round(CFOG_KW["sigma"] * 8 + 1)) // 2 + 4    # Gaussian half-width + Sobel + margin (cfog_t's kernel rule).
    t_all = time.time()
    out = {}
    for g in levels(cfg):
        t0 = time.time()
        x0, y0 = math.floor(left / g) * g, math.ceil(top / g) * g
        W, H = int(math.ceil((right - x0) / g)), int(math.ceil((y0 - bottom) / g))
        gp = os.path.join(out_dir, _name(g) + ".grey.npy")
        grey = np.lib.format.open_memmap(gp, mode="w+", dtype=np.uint16, shape=(H, W))
        for r0 in range(0, H, tile):
            for c0 in range(0, W, tile):
                h, w = min(tile, H - r0), min(tile, W - c0)
                e0, n1 = x0 + c0 * g, y0 - r0 * g
                a, cov = C.compose_box(srcs, e0, n1 - h * g, e0 + w * g, n1, w, h, oversample)
                v = np.clip(np.rint(a), 0, 65535).astype(np.uint16)
                v[cov & (v == 0)] = 1                       # A real pixel never becomes no-data.
                v[~cov] = 0
                grey[r0:r0 + h, c0:c0 + w] = v
        grey.flush()
        meta = dict(gsd=g, width=W, height=H, x0=x0, y0=y0, grey=os.path.basename(gp), bytes=os.path.getsize(gp))
        if "cfog" in cfg["build"] and g >= float(cfg["cfog_min_m"]) - 1e-9:
            meta.update(_build_cfog(grey, os.path.join(out_dir, _name(g) + ".cfog.npy"), tile, pad, dev))
            meta["bytes"] += os.path.getsize(os.path.join(out_dir, meta["cfog"]))
        del grey
        meta["seconds"] = round(time.time() - t0, 1)
        out[f"{g:.4f}"] = meta
        log(f"[low_alt ladder] {g:.3f} m: {W}x{H} px{' + cfog' if 'cfog' in meta else ''}, "
            f"{meta['bytes'] / 2**20:.0f} MB, {meta['seconds']:.0f} s")
    man = dict(ladder_version=LADDER_VERSION, finished=time.strftime("%Y-%m-%d %H:%M:%S"), settings=cfg,
               oversample=oversample, cfog_kw=CFOG_KW, norm_win=NORM_WIN, levels=out,
               total_bytes=sum(m["bytes"] for m in out.values()), seconds=round(time.time() - t_all, 1),
               versions=versions())
    tmp = man_path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(man, fh, indent=1)
    os.replace(tmp, man_path)
    log(f"[low_alt ladder] {len(out)} levels, {man['total_bytes'] / 2**30:.2f} GB, {man['seconds'] / 60:.1f} min")
    return man


def _build_cfog(grey, path, tile, pad, dev):
    """Write the CFOG of a whole grey level (one stretch, one normaliser) as uint8 (H, W, 9) to `path`; return its metadata."""
    import torch
    from .cfog import N_ORI, cfog_t
    H, W = grey.shape
    step = max(1, int(math.sqrt(H * W / 4e6)))
    smp = np.asarray(grey[::step, ::step]).ravel()
    smp = smp[smp > 0].astype(np.float64)
    lo, hi = (np.percentile(smp, (1, 99)) if smp.size else (0.0, 1.0))
    d = max(hi - lo, 1e-6)

    def stretched(a):
        g = np.clip((a.astype(np.float32) - lo) / d, 0, 1).astype(np.float32)
        g[a == 0] = 0.0                                     # No-data pixels add no gradients (as in read_box).
        return g

    # Normaliser: cfog_t divides by |F| + 1e-3 x (max of F over the window). One value per level: the median of the
    # maxima of rerank-sized windows spread over the map (windows with < 50 % data are skipped).
    rng = np.random.default_rng(0)
    mx = []
    if H >= NORM_WIN and W >= NORM_WIN:
        for _ in range(256):
            r, c = int(rng.integers(0, H - NORM_WIN + 1)), int(rng.integers(0, W - NORM_WIN + 1))
            a = np.asarray(grey[r:r + NORM_WIN, c:c + NORM_WIN])
            if (a > 0).mean() < 0.5:
                continue
            with torch.no_grad():
                F = cfog_t(torch.from_numpy(stretched(a))[None].to(dev), norm=False, **CFOG_KW)
            mx.append(float(F.max()))
            if len(mx) >= 64:
                break
    mx_ref = float(np.median(mx)) if mx else 1.0
    feat = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(H, W, N_ORI))
    for r0 in range(0, H, tile):
        for c0 in range(0, W, tile):
            h, w = min(tile, H - r0), min(tile, W - c0)
            ya, xa, yb, xb = max(0, r0 - pad), max(0, c0 - pad), min(H, r0 + h + pad), min(W, c0 + w + pad)
            a = np.asarray(grey[ya:yb, xa:xb])
            if not (a > 0).any():
                feat[r0:r0 + h, c0:c0 + w] = 0
                continue
            with torch.no_grad():
                F = cfog_t(torch.from_numpy(stretched(a))[None].to(dev), norm=False, **CFOG_KW)[0]
                F = F / (torch.sqrt((F * F).sum(0, keepdim=True)) + 1e-3 * (mx_ref + 1e-6))
                F = F[:, r0 - ya:r0 - ya + h, c0 - xa:c0 - xa + w]
                q = torch.clamp(torch.round(F * 255.0), 0, 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
            feat[r0:r0 + h, c0:c0 + w] = q
    feat.flush()
    del feat
    return dict(cfog=os.path.basename(path), lo=float(lo), hi=float(hi), mx_ref=mx_ref)


# ----------------------------------------------------------------------------------------------- serve
class Ladder:
    """The built levels, memory-mapped read-only. snap() picks a level; crop() and crop_cfog() cut a candidate window."""

    def __init__(self, folder, man, levels_):
        self.folder, self.man, self.levels = folder, man, levels_       # {gsd: (meta, grey mmap, cfog mmap or None)}.
        self.steps = int(man["settings"]["steps_per_octave"])

    @classmethod
    def load(cls, folder, log=print):
        """Open a built ladder; raise if it is missing or was built with another version or other CFOG settings."""
        p = os.path.join(folder, MANIFEST)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"no map ladder at {p} (run code/preprocess)")
        with open(p) as fh:
            man = json.load(fh)
        if man.get("ladder_version") != LADDER_VERSION:
            raise RuntimeError(f"{p}: ladder_version {man.get('ladder_version')} != {LADDER_VERSION}")
        if man.get("cfog_kw") != CFOG_KW:
            raise RuntimeError(f"{p}: built with other CFOG settings {man.get('cfog_kw')}")
        lv = {}
        for meta in man["levels"].values():
            g = np.load(os.path.join(folder, meta["grey"]), mmap_mode="r")
            f = np.load(os.path.join(folder, meta["cfog"]), mmap_mode="r") if meta.get("cfog") else None
            if g.shape != (meta["height"], meta["width"]):
                raise RuntimeError(f"{meta['grey']}: shape {g.shape} does not match {p}")
            lv[float(meta["gsd"])] = (meta, g, f)
        out = cls(folder, man, lv)
        n_c = sum(1 for v in lv.values() if v[2] is not None)
        log(f"map ladder: {len(lv)} grey levels {min(lv):.2f}-{max(lv):.2f} m, {n_c} cfog levels, "
            f"{man['total_bytes'] / 2**30:.2f} GB [{folder}]")
        return out

    def snap(self, g, mode="grey"):
        """Return the smallest level >= g (m), at most one step coarser, that has `mode` ("grey" | "cfog"); else None."""
        for x in sorted(self.levels):
            if x >= g * (1.0 - 1e-9):
                if x > g * 2 ** (1.0 / self.steps) * (1.0 + 1e-9):
                    return None
                if mode == "cfog" and self.levels[x][2] is None:
                    return None
                return x
        return None

    def _window(self, g, ce, cn, ww, hw):
        """Return the grid origin (r0, c0) of the ww x hw window nearest to centre (ce, cn), and that window's true centre."""
        meta = self.levels[g][0]
        x0, y0 = float(meta["x0"]), float(meta["y0"])
        c0 = int(round((ce - x0) / g - 0.5 - (ww - 1) / 2.0))
        r0 = int(round((y0 - cn) / g - 0.5 - (hw - 1) / 2.0))
        return r0, c0, x0 + (c0 + 0.5 + (ww - 1) / 2.0) * g, y0 - (r0 + 0.5 + (hw - 1) / 2.0) * g

    @staticmethod
    def _cut(a, r0, c0, h, w):
        """Return a[r0:r0+h, c0:c0+w], with zeros outside the array."""
        out = np.zeros((h, w) + a.shape[2:], a.dtype)
        ra, ca, rb, cb = max(0, r0), max(0, c0), min(a.shape[0], r0 + h), min(a.shape[1], c0 + w)
        if rb > ra and cb > ca:
            out[ra - r0:rb - r0, ca - c0:cb - c0] = a[ra:rb, ca:cb]
        return out

    def crop(self, g, ce, cn, ww, hw, min_cov=0.05):
        """Return a grey window in [0, 1] from level g, stretched exactly as read_box would: (grey, cov, centre_e, centre_n);
        grey is None below min_cov coverage."""
        from .cfog import stretch_box
        r0, c0, ec, nc = self._window(g, ce, cn, ww, hw)
        raw = self._cut(self.levels[g][1], r0, c0, hw, ww)
        cov = raw > 0
        win, cov = stretch_box(raw.astype(np.float32), cov, min_cov)
        return win, cov, ec, nc

    def crop_cfog(self, g, ce, cn, ww, hw, min_cov=0.05):
        """Return a precomputed CFOG window (9, hw, ww) float32 from level g: (features, cov, centre_e, centre_n);
        features is None below min_cov coverage."""
        r0, c0, ec, nc = self._window(g, ce, cn, ww, hw)
        cov = self._cut(self.levels[g][1], r0, c0, hw, ww) > 0
        if cov.mean() < min_cov:
            return None, None, ec, nc
        F = self._cut(self.levels[g][2], r0, c0, hw, ww)
        return np.ascontiguousarray(F.transpose(2, 0, 1)).astype(np.float32) / 255.0, cov, ec, nc
