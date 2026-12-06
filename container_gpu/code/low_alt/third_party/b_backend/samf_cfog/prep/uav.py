"""One raw UAV frame + its metadata row -> the square query the embedder sees.

  raw 16-bit frame
   -> (optional, off) flat-field / denoise on the raw frame
   -> pipeline B's camera model: metadata intrinsics, full OpenCV lens (k1 k2 p1 p2 k3)
   -> attitude: raw yaw/pitch/roll + B's fixed mounting (image right = UAV left, image down = UAV front)
      NO learned boresight / compass correction / focal or height factor (they did not carry over to the
      new camera: results/sample150)
   -> height above ground = alt + alt_takeoff_pt_dem - DEM ground at the start position (no x1.0566)
   -> flatten with B's rectify in ONE resample, at the camera's own ground pixel (gsd = h / fx), north-up in
      the MAP's grid north (tiles are cut on the map grid; grid vs true north is ~1 deg away from a UTM zone's
      central meridian), rays > max_off_nadir_deg masked
   -> square crop: the LARGEST tile size whose square around the footprint centre is >= min_valid real ground
   -> 1-99 % stretch over real pixels, no-data = 0 -> resize to out_px x out_px

Returns the query(s), the mask, the tile size and the drone offset (crop centre - drone, map metres), so a
match at map point (x, y) puts the drone at (x - off_e, y - off_n).
"""
from __future__ import annotations

import numpy as np

from .config import PrepConfig, b_import

CAM_COLS = ("cam_fx", "cam_fy", "cam_cx", "cam_cy", "cam_k1", "cam_k2", "cam_p1", "cam_p2", "cam_k3")


class UavPrep:
    def __init__(self, cfg: PrepConfig, map_crs):
        b_import(cfg)
        self.cfg, self.map_crs = cfg, map_crs
        self.dem = None
        if cfg.use_dem:
            from pathlib import Path
            from ppt.dem import DEM
            if Path(cfg.dem_dir).exists() and any(Path(cfg.dem_dir).glob("*.tif")):
                self.dem = DEM.from_folder(Path(cfg.dem_dir))
        self.warnings = set()
        self.chain, self.demblk = None, None
        if cfg.final_prep:                         # finalised preprocessing: its pixel chain and (with dem_path) its DEM block
            from .madcow_chain import FinalChain
            self.chain = FinalChain(cfg)
            self.demblk = self.chain.dem if cfg.dem_path else None
        elif cfg.prep_mode == "madcow":            # Restormer -> MaDCoW (map kept) -> ortho through the inverse map
            from .madcow_chain import MadcowChain
            self.chain = MadcowChain(cfg)
            if cfg.dem_path:                       # DEM block: gated height (+ terrain ortho where the terrain is real)
                from ppt.dem_block import DemBlock
                self.demblk = DemBlock(cfg.dem_path, "dsm", h_off=400.0, h_full=800.0)

    # ------------------------------------------------------------------ geometry
    def camera(self, r, w, h):
        from ppt.camera import Camera
        g = [float(r[k]) for k in CAM_COLS]
        return Camera(w, h, g[0], g[1], g[2], g[3], (g[4], g[5], g[6], g[7], g[8]), "pinhole")

    def height(self, r):
        alt = float(r["alt"])
        to = float(r.get("alt_takeoff_pt_dem", np.nan))
        if self.dem is None or not np.isfinite(to):
            self.warnings.add("height = raw altitude (no DEM folder or no alt_takeoff_pt_dem)")
            return alt, np.nan
        z = float(self.dem.height(float(r["lat_sc"]), float(r["lon_sc"]))[0])
        if not np.isfinite(z):
            self.warnings.add("start position outside the DEM tiles -> height = raw altitude")
            return alt, np.nan
        return alt + to - z, z

    def grid_rotation(self, r):
        """(3x3 rotation true-NED -> grid-NED, convergence deg). True north is gamma clockwise of grid north."""
        if not self.cfg.grid_north:
            return np.eye(3), 0.0
        from ppt.geo import LocalFrame
        g = LocalFrame(float(r["lat_sc"]), float(r["lon_sc"]), self.map_crs).convergence_deg
        c, s = np.cos(np.radians(g)), np.sin(np.radians(g))
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]), g

    # ------------------------------------------------------------------ raw clean-up (placeholders, off)
    def clean(self, img):
        if self.cfg.denoise:
            raise NotImplementedError("denoise is not built yet (config flag must stay off)")
        if self.cfg.vignetting:
            if not hasattr(self, "_vig"):
                from .vignette import Vignette
                if not self.cfg.vignette_file:
                    raise ValueError("vignetting=True needs vignette_file (python -m prep.vignette ...)")
                self._vig = Vignette(self.cfg.vignette_file)
            img, a = self._vig(img)
            img = np.maximum(img, 1.0)          # keep real ground > 0 (0 marks no data after flattening)
            self.last_vignette_amp = a
        return img

    # ------------------------------------------------------------------ main
    def __call__(self, img, r) -> dict:
        import cv2
        from ppt.geometry import R_nc_from_ps, off_nadir_deg
        from ppt.rectify import footprint_window, rectify
        cfg = self.cfg
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        cam = self.camera(r, img.shape[1], img.shape[0])
        st, dem, prep_t = None, None, {}
        if self.chain is not None:                 # new chain: one MaDCoW image + map per frame
            import time
            t0 = time.perf_counter()
            st = self.chain.run(img, r)
            prep_t = dict(st.times)
        else:
            img = self.clean(img)
        h, ground = self.height(r)
        if self.demblk is not None:
            hd = self.demblk.heights(r)
            h, ground = max(float(hd["h"]), 1.0), hd["z_ground"]
            rel = self.demblk.relief(*hd["anchor"], h, cam.fx, img.shape[1], img.shape[0]) if hd["H_amsl"] is not None else None
            terrain = hd["gate"].terrain_ortho(hd["alt"], hd["w"], rel)
            dem = (self.demblk, hd, terrain)
            prep_t.update(dem_w=float(hd["w"]), dem_mode="terrain" if terrain else "flat")
        G, conv = self.grid_rotation(r)
        R0 = R_nc_from_ps(float(r["yaw"]), float(r["pitch"]), float(r["roll"]))
        tilt = off_nadir_deg(R0)
        gsd = h / cam.fx                       # the camera's own ground pixel straight below
        out = dict(h_agl=h, dem_ground=ground, tilt_deg=tilt, convergence_deg=conv, gsd=gsd, queries=[], masks=[])

        # flatten once without extra turn to choose the square (footprint centre + largest tile size that fits)
        R = G @ R0
        win = footprint_window(cam, R, h, gsd, cfg.max_off_nadir_deg)
        def flat(Rm):
            if st is None:
                qq_, mm_ = rectify(img, cam, Rm, h, win, cfg.max_off_nadir_deg)
                return qq_, mm_ & (qq_ > 0)
            return st.ortho(cam, Rm, h, win, cfg.max_off_nadir_deg, dem)
        t1 = __import__("time").perf_counter()
        q, qm = flat(R)
        prep_t["ortho"] = __import__("time").perf_counter() - t1
        if st is not None:
            prep_t.update(st.diag)
        if not qm.any():
            raise ValueError("flattened frame is empty")
        ys, xs = np.nonzero(qm)
        cpx = np.array([xs.mean(), ys.mean()])                  # footprint centre (pixels)
        cpx = np.round(cpx)                                     # integer crop centre; exact NE kept below
        size_m, side, vfrac = None, None, 0.0
        for L in sorted(cfg.tile_sizes_m, reverse=True):
            s = int(round(L / gsd))
            if s < 8 or s > 4 * max(qm.shape):
                continue
            v = _crop(qm.astype(np.uint8), cpx, s).mean()
            if v >= cfg.min_valid:
                size_m, side, vfrac = float(L), s, float(v)
                break
        if size_m is None:   # nothing reaches min_valid: smallest size, flagged
            size_m = float(min(cfg.tile_sizes_m))
            side = int(round(size_m / gsd))
            vfrac = float(_crop(qm.astype(np.uint8), cpx, side).mean())
            self.warnings.add(f"some frames: no tile size reaches min_valid={cfg.min_valid} (smallest used)")
            out["below_min_valid"] = True
        c_ne = win.px_to_ne(cpx[None])[0]                       # crop centre, grid metres from the drone
        out.update(size_m=size_m, crop_px=side, crop_gsd=size_m / cfg.out_px, valid_frac=vfrac,
                   off_n=float(c_ne[0]), off_e=float(c_ne[1]), upsampled=side < cfg.out_px,
                   flat_w=win.width, flat_h=win.height)

        for rot in cfg.rotations_deg:
            if rot == 0.0:
                qq, mm = q, qm
            else:   # extra heading: turn the world about the vertical before flattening (still one resample)
                a = np.radians(rot)
                Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
                qq, mm = flat(Rz @ R)
            cq = _crop(qq.astype(np.float32), cpx, side)
            cm = _crop(mm.astype(np.uint8), cpx, side) > 0
            out["queries"].append(_to_px(cq, cm, cfg.out_px, cfg.stretch_pct))
            out["masks"].append(_mask_px(cm, cfg.out_px))
        out["rotations_deg"] = list(cfg.rotations_deg)
        out["_flat"] = (q, qm, win)            # flattened frame at the native gsd (vote crops, CFOG)
        out["_cpx"] = cpx                      # crop centre in that frame (pixels)
        out["_cam"], out["_R"] = cam, R        # camera and (grid-north) attitude of this frame: the pose refinement needs them
        out["prep_t"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in prep_t.items()}
        return out


# ---------------------------------------------------------------------- helpers (shared with tiles.py)
def _crop(a, cpx, s):
    """s x s window centred on integer pixel cpx, zero-padded outside."""
    x0, y0 = int(cpx[0]) - s // 2, int(cpx[1]) - s // 2
    out = np.zeros((s, s), a.dtype)
    xa, ya = max(x0, 0), max(y0, 0)
    xb, yb = min(x0 + s, a.shape[1]), min(y0 + s, a.shape[0])
    if xb > xa and yb > ya:
        out[ya - y0:yb - y0, xa - x0:xb - x0] = a[ya:yb, xa:xb]
    return out


def stretch(a, m, pct=(1.0, 99.0)):
    a = a.astype(np.float32)
    v = a[m] if m.any() else a.ravel()
    lo, hi = np.percentile(v, pct) if v.size else (0.0, 1.0)
    y = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)
    y[~m] = 0.0
    return y


def _to_px(a, m, n, pct):
    import cv2
    y = stretch(a, m, pct)
    interp = cv2.INTER_AREA if y.shape[0] >= n else cv2.INTER_LINEAR
    w = cv2.resize(m.astype(np.float32), (n, n), interpolation=interp)
    z = cv2.resize(y * m, (n, n), interpolation=interp)
    z = np.where(w > 1e-3, z / np.maximum(w, 1e-3), 0)      # mask-weighted: no dark halo at footprint edges
    z[w < 0.5] = 0
    return z.astype(np.float32)


def _mask_px(m, n):
    import cv2
    interp = cv2.INTER_AREA if m.shape[0] >= n else cv2.INTER_LINEAR
    return cv2.resize(m.astype(np.float32), (n, n), interpolation=interp) >= 0.5
