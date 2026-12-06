"""New preprocessing chain for the UAV frame (replaces the plain raw -> flatten of prep.uav when prep_mode = "madcow"):

    raw 16-bit frame
      1. Restormer: day/night -> de-vignette -> destripe -> Restormer (prep.thermal_preprocess), counts >= 1, no CLAHE
      2. MaDCoW-rect on the robustly normalised (0.1-99.9 %) restored frame; its warp map (map_x, map_y: MaDCoW pixel ->
         sensor pixel) is KEPT (exact, no rebuilding); adaptive Wallis on the result (optional)
      3. ortho through the inverse map (nadir.py's invert_map): for every ground cell the camera model gives the sensor
         pixel, the inverse map gives the MaDCoW pixel, which is sampled. The ground grid, the attitude, the camera and the
         height are exactly those of the old flatten (and of the DEM block when a DEM is given); only pixel values differ.

Per frame:  st = chain.run(raw_gray, meta_row);  q, valid = st.ortho(cam, R, h, window, max_off_nadir, dem=None)
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import nadir as N


class FrameState:
    """One frame's MaDCoW image, its mask and the inverse map (sensor pixel -> MaDCoW pixel)."""

    def __init__(self, proc, mask, ix, iy, iv, times):
        self.proc, self.mask, self.ix, self.iy, self.iv, self.times = proc, mask, ix, iy, iv, times
        self.diag = {}

    def ortho(self, cam, R, h, win, max_off_nadir, dem=None):
        """North-up ortho on `win` (counts-like float32, 0 = no data) and its valid mask. self.diag = how much of the ground
        cells survive each validity condition (f_* fractions, among the cells the camera model says are inside the sensor)."""
        import cv2
        if dem is None:
            from ppt.rectify import rectify_maps
            mu, mv, valid = rectify_maps(cam, R, h, win, max_off_nadir)
        elif hasattr(dem[0], "tables"):                     # (DemBlock, heights dict, terrain flag): flat or terrain-aware
            blk, hd, terrain = dem
            mu, mv, valid = blk.tables(cam, R, win, hd["H_amsl"], h, hd["anchor"], terrain)
        else:                                               # the finalised DemBlock (FinalChain): its terrain tables or its flat tables
            blk, hd, terrain = dem
            if terrain:
                mu, mv, valid = blk.terrain_tables(cam, R, win, hd["H_amsl"], hd["anchor"])
            else:
                mu, mv, valid = self.rectify_maps(cam, R, h, win, max_off_nadir, blk.step)
        v0 = valid                                          # the old flatten's own sensor test (no extra border: keeps the valid area equal to it)
        px, py = N._remap(self.ix, mu, mv), N._remap(self.iy, mu, mv)
        inside = N._remap(self.iv.astype(np.float32), mu, mv, 0.0) > 0.999
        Hs, Ws = self.proc.shape
        inrange = (px >= 0) & (px <= Ws - 1) & (py >= 0) & (py <= Hs - 1)
        q = cv2.remap(self.proc, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        m = cv2.remap(self.mask.astype(np.float32), px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0.99
        valid = v0 & inside & inrange & m
        n0 = max(int(v0.sum()), 1)
        self.diag = dict(f_rect=float(v0.mean()), f_inside=float((v0 & inside).sum() / n0), f_inrange=float((v0 & inrange).sum() / n0),
                         f_mask=float((v0 & m).sum() / n0), f_final=float(valid.mean()), f_iv=float(self.iv.mean()),
                         f_procmask=float(self.mask.mean()))
        return np.where(valid, np.maximum(q, 1.0), 0.0).astype(np.float32), valid


class MadcowChain:
    def __init__(self, cfg):
        from .thermal_preprocess import ThermalPreprocessor
        ck = cfg.restormer_ckpt
        if not ck or not Path(ck).exists():
            raise FileNotFoundError(f"Restormer weights not found: '{ck}' (restormer_ckpt in the config)")
        self.tp = ThermalPreprocessor(ck, tta=False, fp16=bool(cfg.restormer_fp16), devignette=True, destripe=True)
        self.wallis = bool(cfg.wallis)

    def restore(self, img):
        """Steps 1-4 of thermal_preprocess.ThermalPreprocessor (no CLAHE, no measurements): raw counts -> restored counts >= 1."""
        tp = self.tp
        raw = np.asarray(img)
        if raw.ndim == 3:
            raw = raw[..., 0] if raw.shape[2] == 1 else raw[..., :3].mean(-1)
        is8 = raw.dtype == np.uint8
        x = raw.astype(np.float32) * (257.0 if is8 else 1.0)
        dn = tp.day_night(x)
        if tp.do_vig and not is8:
            x = tp.devignette(x, dn)
        if tp.do_str:
            x = tp.destripe(x)
        x = tp.restore(x)
        return np.clip(x, 1.0, 65535.0).astype(np.float32), dn

    def run(self, img, row) -> FrameState:
        from tirpp.enhance import adaptive_wallis, robust_normalize
        from tirpp.geometry import Camera as MCam
        from tirpp.madcow import MaDCoWWarper
        t = [time.perf_counter()]
        restored, dn = self.restore(img)
        t.append(time.perf_counter())
        x, _, _ = robust_normalize(restored, None, 0.1, 99.9)
        W = MaDCoWWarper(MCam.from_metadata_row(row), mode="rect")
        W.prepare(x)
        t.append(time.perf_counter())
        out = W.undistort(x)
        mask = W.mask.copy()
        if self.wallis:
            out, _ = adaptive_wallis(out, W.mask.copy())
        t.append(time.perf_counter())
        h, w = np.asarray(img).shape[:2]
        ix, iy, iv = N.invert_map(W.map_x, W.map_y, w, h, tol=1.0)       # round trip within a pixel is enough for a validity test (gsd >= 0.5 m)
        t.append(time.perf_counter())
        times = dict(restormer=t[1] - t[0], madcow=t[2] - t[1], wallis=t[3] - t[2], invert=t[4] - t[3], day_night=dn)
        return FrameState((np.clip(out, 0, 1) * 65535.0).astype(np.float32), mask, ix, iy, iv, times)


class FinalChain:
    """The finalised preprocessing (cfg.final_prep, main.Preprocessor) as B's UAV chain:
        alt <  500 m: sensor fix -> Restormer -> MaDCoW        alt >= 500 m: sensor fix -> MaDCoW -> Restormer (masked)
        -> Wallis (B's frames are the match frames) ; heights / terrain ortho from its DemBlock (UavPrep, when dem_path is set).
    Same FrameState as MadcowChain, so B's grid, crop and checks are unchanged; the inverse map uses the final block's
    round-trip tolerance (INVERT_TOL_PX)."""

    def __init__(self, cfg):
        import sys
        fp = cfg.final_prep
        if not (Path(fp) / "main.py").exists():
            raise FileNotFoundError(f"final_prep={fp!r}: no main.py there")
        ck = Path(cfg.restormer_ckpt) if cfg.restormer_ckpt else None
        wdir = ck.parent if ck is not None and (ck.parent / "camera_maps.npz").exists() else Path(fp) / "weights"
        sys.path.insert(0, str(fp))
        try:
            from bridge import load                        # the final folder's modules, isolated from B's own ppt / tirpp
        finally:
            sys.path.remove(str(fp))
        self.F = load(weights_dir=wdir, dem=cfg.dem_path or None, wallis=bool(cfg.wallis))
        self.pp, self.dem = self.F.pp, self.F.pp.dem

    def run(self, img, row) -> FrameState:
        t0 = time.perf_counter()
        raw = np.asarray(img)
        if raw.ndim == 3:
            raw = raw[..., 0]
        px = self.pp.pixels(raw, row)
        frame = px["imgs"][-1]                             # Wallis frame when wallis is on (B matches on it), else the plain one
        W, mask = px["W"], px["mask"]
        t1 = time.perf_counter()
        h, w = raw.shape[:2]
        ix, iy, iv = self.F.invert_map(W.map_x, W.map_y, w, h, tol=self.F.INVERT_TOL_PX)
        t2 = time.perf_counter()
        times = {k: float(v) for k, v in px["t"].items()}
        times.update(invert=t2 - t1, day_night=px["dn"], branch=px["branch"], prep_total=t2 - t0)
        st = FrameState((np.clip(frame, 0, 1) * 65535.0).astype(np.float32), mask, ix, iy, iv, times)
        st.rectify_maps = self.F.rectify_maps
        return st
