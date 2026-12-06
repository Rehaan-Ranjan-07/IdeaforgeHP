"""DEM block - step 4 of the Ideaforge_HP preprocessing chain (after denoise -> lens undistortion -> resolution matching).

Sits next to the ppt/ folder (DEM/dem_block.py, DEM/ppt/...). Built on the ppt modules instead of re-implementing them:
    ppt.camera    Camera                          lens model / project()
    ppt.geometry  R_nc_from_ps, boresight         attitude -> R_nc
    ppt.rectify   Window, footprint_window,       output grid, flat-ground remap (also used for the
                  rectify                         flat mode of this block)
    ppt.dem       DEM                             ground height lookup (GeoTIFF tiles)
    ppt.dem_gate  DemGate, footprint_relief       gate rule (e, w, terrain-ortho test) and footprint relief

What it does for one frame
--------------------------
1. Ground height under the drone and at take-off from ONE DEM (metadata take-off value only as a fallback,
   with a warning when it disagrees with the DEM by more than the error budget).
2. Gate (ppt.dem_gate.DemGate): how much of the DEM correction dz = z_ground - z_takeoff to trust:
       altitude soft margin:  w_alt = 0 below h_off (400 m), linear 0 -> 1 up to h_full (800 m), 1 above
       terrain override:      |dz| >= 2e starts, full at 4e (real terrain difference -> applied at ANY altitude)
       w = max(w_alt, w_terrain);  h = alt - w * dz
   e (DEM error budget): dsm 6 m, dtm 3 m, -1.5 m when the take-off height is read from the same DEM.
   h_off / h_full default to 400 / 800 m here. Pass h_off=None, h_full=None to use DemGate's own derived rule
   (h_safe = e / tol, full from 2 h_safe), which gives the same 400 / 800 m for a plain 6 m DSM.
3. Terrain ortho (per-cell DEM heights) only when w = 1 and the relief in the footprint (p95-p5) is at least
   max(k_rel*e_rel, tol*h); otherwise flat ground at the gated height via ppt.rectify.rectify. Same single
   remap as step 2 (lens model folded in), K x K area anti-aliasing when the output grid is coarser than the
   photo pixel (step 3 rule).
4. Optional second pass: process(..., anchor=first_estimate) re-renders with the terrain under the answer.

Usage
-----
    from dem_block import DemBlock
    blk = DemBlock("Copernicus_DSM_COG_10_N19_00_E073_00_DEM.tif", dem_type="dsm")
    out = blk.process(img_denoised, meta_row)                 # raw 320x256 frame; anchor = (lat_sc, lon_sc)
    out = blk.process(madcow_img, meta_row, src_maps=(map_x, map_y))   # warped frame + its saved maps
    out["h"], out["w"], out["mode"], out["ortho"], out["mask"], out["window"]
    out2 = blk.process(img_denoised, meta_row, anchor=(lat_est, lon_est))   # 2nd pass

CLI (decisions for a whole flight, no images needed; run from this folder, DEM/):
    python dem_block.py --dem <tif or folder> --meta metadata.csv --out dem_decisions.csv [--dem-type dtm]
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from ppt.camera import Camera
from ppt.dem import DEM
from ppt.dem_gate import DemGate, footprint_relief
from ppt.geometry import R_nc_from_ps, boresight
from ppt.procmap import compose, invert_map
from ppt.rectify import Window, footprint_window, rectify_maps

R_EARTH = 6378137.0
# invert_map's round-trip acceptance (pixels). procmap's default 0.01 px is below what cv2.remap's fixed-point interpolation
# reaches on OpenCV 4.x (measured on real frames, OpenCV 4.10: 25 % of the sensor passes -> ortho ~1 % valid); 0.05 px
# passes 98 % on both OpenCV 4.10 and 5.x and is ~2.5 cm of ground at 100 m.
INVERT_TOL_PX = 0.05


# ============================================================================= gate
@dataclass
class RampDemGate(DemGate):
    """ppt DemGate with an explicit altitude ramp (h_off -> h_full, metres above take-off).

    Both None -> behaves exactly like DemGate (h_safe = e / tol, full from 2 * h_safe).
    Only h_off given -> full from 2 * h_off.
    """
    h_off: float | None = None
    h_full: float | None = None

    @property
    def h_safe(self) -> float:
        return super().h_safe if self.h_off is None else float(self.h_off)

    def weight(self, alt, dz):
        if self.h_off is None and self.h_full is None:
            return super().weight(alt, dz)
        h_off = self.h_safe
        h_full = float(self.h_full) if self.h_full is not None else 2.0 * h_off
        alt, dz = np.asarray(alt, float), np.asarray(dz, float)
        w_alt = np.clip((alt - h_off) / max(h_full - h_off, 1e-6), 0.0, 1.0)
        lo, hi = self.k_lo * self.e, self.k_hi * self.e
        w_ter = np.clip((np.abs(dz) - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        return np.maximum(w_alt, w_ter)


# ============================================================================= helpers
def ne_to_latlon(lat0, lon0, n, e):
    return (lat0 + np.degrees(np.asarray(n) / R_EARTH),
            lon0 + np.degrees(np.asarray(e) / (R_EARTH * np.cos(np.radians(lat0)))))


def _fine(win: Window, K: int) -> Window:
    return Window(win.gsd / K, win.width * K, win.height * K, (win.col0 + 0.5) * K - 0.5, (win.row0 + 0.5) * K - 0.5)


def _block_mean(img, mask, K):
    if K == 1:
        return img, mask
    H, W = img.shape[0] // K * K, img.shape[1] // K * K
    m = mask[:H, :W].astype(np.float32)
    a = (img[:H, :W] * m).reshape(H // K, K, W // K, K).sum((1, 3))
    b = m.reshape(H // K, K, W // K, K).sum((1, 3))
    return np.where(b > 0, a / np.maximum(b, 1e-6), 0).astype(np.float32), b >= K * K * 0.999


# ============================================================================= block
class _NoDEM:
    """Stand-in when no DEM tile is available: every height is unknown -> heights() falls back to flat ground."""
    def height(self, lat, lon):
        return np.full(np.shape(np.atleast_1d(lat)), np.nan)


class DemBlock:
    def __init__(self, dem_path, dem_type="dsm", e_abs=None, tol=0.015, takeoff_latlon=None,
                 max_off_nadir_deg=60.0, boresight_deg=(0.0, 0.0, 0.0), grid_step=8, h_off=400.0, h_full=800.0,
                 sensor_size=(320, 256)):
        if dem_path is None or (Path(dem_path).is_dir() and not list(Path(dem_path).glob("*.tif"))):
            self.dem = _NoDEM()                       # no tile -> flat ground at the metadata altitude
        else:
            p = Path(dem_path)
            self.dem = DEM.from_folder(p) if p.is_dir() else DEM([str(p)])
        self.gate = RampDemGate(dem_type=dem_type, e_abs=e_abs, tol=tol, h_off=h_off, h_full=h_full)
        self.takeoff_latlon = takeoff_latlon
        self.mo, self.bore, self.step = max_off_nadir_deg, tuple(boresight_deg), grid_step
        self._warned = set()
        self.sensor_size = (int(sensor_size[0]), int(sensor_size[1]))     # (width, height) of the RAW frame

    def _z(self, lat, lon):
        z = self.dem.height(np.atleast_1d(lat), np.atleast_1d(lon))[0]
        return float(z) if np.isfinite(z) else None

    def _warn(self, k, msg):
        if k not in self._warned:
            self._warned.add(k)
            print(msg, flush=True)

    # ---- 1 + 2: heights and gate
    def heights(self, meta, anchor=None):
        g = lambda k, d=np.nan: float(meta[k]) if k in meta and meta[k] == meta[k] else d  # noqa: E731
        alt = g("alt")
        lat, lon = anchor if anchor is not None else (g("lat_sc"), g("lon_sc"))
        gate = replace(self.gate, log=[])          # per-frame copy (same_dem_takeoff is set per frame)
        tl = self.takeoff_latlon or ((g("takeoff_lat"), g("takeoff_lon")) if "takeoff_lat" in meta else None)
        z_to_meta, z_to = g("alt_takeoff_pt_dem"), None
        if tl is not None and np.isfinite(tl[0]):
            z_to = self._z(*tl)
            if z_to is not None:
                gate.same_dem_takeoff = True
                if np.isfinite(z_to_meta) and abs(z_to - z_to_meta) > gate.e:
                    self._warn("datum", f"WARNING: alt_takeoff_pt_dem={z_to_meta:.1f} m, DEM at take-off {z_to:.1f} m "
                                        "-> using the DEM value (datum / surface-model mismatch).")
        if z_to is None:
            z_to = z_to_meta if np.isfinite(z_to_meta) else None
        z_g = self._z(lat, lon)
        if z_to is None or z_g is None:
            self._warn("nodem", "WARNING: no take-off height or position outside the DEM -> raw altitude as height.")
            return dict(alt=alt, h=alt, w=0.0, dz=np.nan, z_ground=z_g, z_takeoff=z_to, H_amsl=None, gate=gate,
                        anchor=(lat, lon))
        dz = z_g - z_to
        w = float(gate.weight(alt, dz))
        return dict(alt=alt, h=alt - w * dz, w=w, dz=dz, z_ground=z_g, z_takeoff=z_to, H_amsl=alt + z_to, gate=gate,
                    anchor=(lat, lon))

    def relief(self, lat, lon, h, fx, width, height, n=9):
        """p95 - p5 of DEM heights over the nadir footprint (ppt.dem_gate.footprint_relief); None outside the DEM."""
        return footprint_relief(self.dem, lat, lon, h, fx, width, height, n)

    # ---- 3: terrain remap tables (ground cell -> distorted sensor pixel). Flat mode uses ppt.rectify instead.
    def terrain_tables(self, cam, R_nc, window, H_amsl, anchor):
        s = max(1, int(self.step))
        gw, gh = (window.width - 1 + s - 1) // s + 1, (window.height - 1 + s - 1) // s + 1
        cols, rows = np.meshgrid(np.arange(gw, dtype=float) * s, np.arange(gh, dtype=float) * s)
        N, E = -(rows - window.row0) * window.gsd, (cols - window.col0) * window.gsd
        la, lo = ne_to_latlon(anchor[0], anchor[1], N, E)
        z = self.dem.height(la.ravel(), lo.ravel()).reshape(N.shape)
        z0 = self._z(*anchor)
        D = H_amsl - np.where(np.isfinite(z), z, z0)          # per-cell height above ground
        uv, ok = cam.project(np.stack([N, E, D], -1) @ R_nc)
        ok &= (D > 1.0) & (np.degrees(np.arctan2(np.hypot(N, E), np.maximum(D, 1e-3))) <= self.mo)
        mx = np.where(ok, uv[..., 0], -1e4).astype(np.float32)
        my = np.where(ok, uv[..., 1], -1e4).astype(np.float32)
        if s > 1:
            okf = cv2.erode(ok.astype(np.uint8), np.ones((3, 3), np.uint8), borderType=cv2.BORDER_REPLICATE)
            fc, fr = np.meshgrid(np.arange(window.width, dtype=np.float32) / s,
                                 np.arange(window.height, dtype=np.float32) / s)
            mx = cv2.remap(mx, fc, fr, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            my = cv2.remap(my, fc, fr, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            ok = cv2.remap(okf, fc, fr, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE) > 0
        valid = ok & (mx >= 0) & (mx <= cam.width - 1) & (my >= 0) & (my <= cam.height - 1)
        return np.where(valid, mx, -10).astype(np.float32), np.where(valid, my, -10).astype(np.float32), valid

    # ---- full block
    def process(self, img, meta, anchor=None, gsd=None, window=None, src_maps=None, src_valid=None):
        """img: the frame to orthorectify.
             * raw sensor grid (320x256, denoised): src_maps=None
             * already warped frame (e.g. MaDCoW output): src_maps=(map_x, map_y), the warp's own maps
               (processed pixel -> raw-sensor pixel, cv2.remap convention). Without them a warped frame is rejected:
               the lens model would be applied a second time and the geometry would be silently wrong.
           src_valid: bool mask of real pixels of img (recommended with src_maps; default: img > 0).
           img may also be a list of same-size images (e.g. without / with Wallis): the geometry is computed once
           and 'ortho' is then a list in the same order.
           gsd: working grid (default photo nadir GSD).
        Returns h, w, mode ('terrain'|'flat'), ortho, mask, window (north-up, metres from the nadir point)."""
        g = lambda k, d=0.0: float(meta[k]) if k in meta and meta[k] == meta[k] else d  # noqa: E731
        many = isinstance(img, (list, tuple))
        imgs = list(img) if many else [img]
        img = imgs[0]
        Hh, Ww = img.shape[:2]
        Ws, Hs = self.sensor_size
        if src_maps is None and (Ww, Hh) != (Ws, Hs):
            raise ValueError(f"DemBlock.process got a {Ww}x{Hh} image but the camera model is for the raw {Ws}x{Hs} "
                             "sensor frame. Pass the raw (denoised) frame, or pass src_maps=(map_x, map_y) saved by "
                             "the warp step (e.g. MaDCoW) so the geometry can be composed exactly.")
        if src_maps is not None and np.asarray(src_maps[0]).shape != (Hh, Ww):
            raise ValueError(f"src_maps shape {np.asarray(src_maps[0]).shape} != image shape {(Hh, Ww)}")
        if g("cam_fx") <= 0 or g("cam_fy") <= 0:
            raise ValueError("metadata needs positive cam_fx / cam_fy")
        cam = Camera(Ws, Hs, g("cam_fx"), g("cam_fy"), g("cam_cx"), g("cam_cy"),
                     (g("cam_k1"), g("cam_k2"), g("cam_p1"), g("cam_p2"), g("cam_k3")), "pinhole")
        R_nc = R_nc_from_ps(g("yaw"), g("pitch"), g("roll"), boresight(*self.bore))
        hd = self.heights(meta, anchor)
        h = max(float(hd["h"]), 1.0)
        rel = self.relief(*hd["anchor"], h, cam.fx, Ws, Hs) if hd["H_amsl"] is not None else None
        terrain = hd["gate"].terrain_ortho(hd["alt"], hd["w"], rel)
        gsd = gsd or h / max(cam.fx, cam.fy)
        win = window or footprint_window(cam, R_nc, h, gsd, self.mo)
        g_src = h / max(cam.fx, cam.fy)
        K = int(min(8, math.ceil(win.gsd / g_src - 0.25))) if win.gsd > 1.25 * g_src else 1
        fw = _fine(win, K) if K > 1 else win
        img32 = img.astype(np.float32)
        if terrain:
            mx, my, v = self.terrain_tables(cam, R_nc, fw, hd["H_amsl"], hd["anchor"])
        else:                                   # same tables ppt.rectify.rectify() uses (flat ground at height h)
            mx, my, v = rectify_maps(cam, R_nc, h, fw, self.mo, self.step)
        if src_maps is not None:                # ground -> sensor -> processed: still ONE resampling of img
            inv = invert_map(np.asarray(src_maps[0]), np.asarray(src_maps[1]), Ws, Hs, tol=INVERT_TOL_PX)
            data = (img32 > 0 if src_valid is None else np.asarray(src_valid, bool)).astype(np.float32)
            ix, iy, iv = inv
            iv = iv & (cv2.remap(data, ix, iy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0.999)
            mx, my, v = compose(mx, my, v, (ix, iy, iv), img32.shape)
        outs = []
        for im in imgs:
            o = cv2.remap(im.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            o[~v] = 0
            outs.append(_block_mean(o, v, K))
        v = outs[0][1]
        out = [o for o, _ in outs] if many else outs[0][0]
        # mask = geometric validity only. (The old `v & (out > 0)` also dropped real pixels whose value is 0.)
        return dict(h=h, w=hd["w"], dz=hd["dz"], relief=rel, mode="terrain" if terrain else "flat", ortho=out,
                    mask=v, window=win, e=hd["gate"].e, K=K, composed=src_maps is not None)


# ============================================================================= CLI: per-flight decisions
def main():
    import pandas as pd
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dem", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", default="dem_decisions.csv")
    ap.add_argument("--dem-type", default="dsm", choices=("dsm", "dtm"))
    ap.add_argument("--e-abs", type=float, default=None)
    ap.add_argument("--tol", type=float, default=0.015)
    ap.add_argument("--h-off", type=float, default=400.0, help="no DEM below this altitude (m)")
    ap.add_argument("--h-full", type=float, default=800.0, help="full DEM from this altitude (m)")
    ap.add_argument("--width", type=int, default=320, help="image width in px (for the footprint relief)")
    ap.add_argument("--height", type=int, default=256, help="image height in px (for the footprint relief)")
    ap.add_argument("--takeoff", default="", help="lat,lon of the take-off point (read its height from the DEM)")
    a = ap.parse_args()
    tl = tuple(float(v) for v in a.takeoff.split(",")) if a.takeoff else None
    blk = DemBlock(a.dem, a.dem_type, a.e_abs, a.tol, tl, h_off=a.h_off, h_full=a.h_full)
    m = pd.read_csv(a.meta)
    rows = []
    for _, r in m.iterrows():
        hd = blk.heights(r.to_dict())
        rel = (blk.relief(*hd["anchor"], max(hd["h"], 1.0), float(r.cam_fx), a.width, a.height)
               if hd["H_amsl"] is not None else None)
        rows.append(dict(filename=r.filename, alt=hd["alt"], dz=hd["dz"], w=hd["w"], h=hd["h"], relief=rel,
                         mode="terrain" if hd["gate"].terrain_ortho(hd["alt"], hd["w"], rel) else "flat",
                         e=hd["gate"].e))
    d = pd.DataFrame(rows)
    d.to_csv(a.out, index=False)
    print(f"{len(d)} frames: ramp {a.h_off:.0f}->{a.h_full:.0f} m, e={d.e.iloc[0]:.1f} m | DEM used (w>0): {(d.w > 0).sum()} "
          f"| full (w=1): {(d.w >= 1).sum()} | terrain ortho: {(d['mode'] == 'terrain').sum()} -> {a.out}")


if __name__ == "__main__":
    main()
