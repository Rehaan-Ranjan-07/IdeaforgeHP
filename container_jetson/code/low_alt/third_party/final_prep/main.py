"""Preprocessing: raw 16-bit thermal frame -> clean, orthorectified tile. One entry point.

    altitude <  500 m :  sensor fix -> Restormer -> MaDCoW -> DEM     (denoise on the raw sensor grid first)
    altitude >= 500 m :  sensor fix -> MaDCoW -> Restormer -> DEM     (warp first, Restormer also cleans the warp)

"sensor fix" = devignette + destripe (camera_maps.npz). It always runs on the RAW 320x256 grid, in both branches:
stripes follow the sensor columns and the vignetting maps are per sensor pixel, so after a warp they are wrong.
(Pass --high-no-sensor-fix to skip it in the >= 500 m branch.)

Everything is loaded once: Restormer weights, camera maps, DEM tiles, one MaDCoW warper per camera calibration.

Folder layout (everything sits next to this file):
    main.py                     this file
    weights/restormer_thermal_merged.pth, weights/camera_maps.npz
    thermal_prep.py, restormer_arch.py        Restormer + sensor corrections
    tirpp/                                    MaDCoW warp, Wallis
    dem_block.py, ppt/                        DEM / orthorectification
    dem_tiles/                                put the Copernicus DSM .tif tile(s) here (empty -> flat ground)

Command line (a folder of raw frames + their metadata.csv):
    python main.py --images RAW_DIR --meta metadata.csv --out OUT_DIR
        [--dem dem_tiles/] [--alt-threshold 500] [--device cuda] [--frames a.png b.png] [--save-warped]

Outputs per frame (OUT_DIR):
    ortho/<name>.png          north-up ortho, 16-bit; real pixels 1..65535, no-data 0   (no Wallis: retrieval tile)
    ortho_wallis/<name>.png   same ortho after Wallis                                     (match tile)
    mask/<name>.png           255 = real ground, 0 = no data (use this, never "== 0")
    preprocess_log.csv        branch, heights, DEM mode, day/night, per-stage times
    warped/ and maps/         MaDCoW frame and its maps (only with --save-warped)

From Python (inside the localisation pipeline):
    from main import Preprocessor
    pp = Preprocessor()                         # once
    out = pp.process(raw16, meta_row)           # every frame; meta_row = dict with alt, yaw, pitch, roll, cam_*, lat_sc...
    out["ortho"], out["ortho_wallis"], out["mask"], out["branch"], out["window"], out["times_ms"]
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dem_block import DemBlock                                   # noqa: E402
from thermal_prep import ThermalPrep                             # noqa: E402
from tirpp.enhance import adaptive_wallis, clahe, robust_normalize      # noqa: E402
from tirpp.geometry import Camera                                # noqa: E402
from tirpp.madcow import MaDCoWWarper                            # noqa: E402
from map_recover import maps_or_recover                          # noqa: E402  (DIS fallback when MaDCoW's map is unusable)

SENSOR_HW = (256, 320)


class Preprocessor:
    def __init__(self, weights_dir=HERE / "weights", dem=HERE / "dem_tiles", alt_threshold=500.0, device=None,
                 high_sensor_fix=True, wallis=True, tta=False, dem_type="dsm", clahe_after=True, clahe_clip=2.0, clahe_blend=1.0):
        weights_dir = Path(weights_dir)
        ckpt, maps = weights_dir / "restormer_thermal_merged.pth", weights_dir / "camera_maps.npz"
        for f in (ckpt, maps):
            if not f.exists():
                raise FileNotFoundError(f"missing {f}")
        self.prep = ThermalPrep(str(maps), str(ckpt), device=device, tta=tta)
        self.dem = DemBlock(dem, dem_type=dem_type)
        self.dem_used = not type(self.dem.dem).__name__.startswith("_No")
        self.thr = float(alt_threshold)
        self.high_sensor_fix = high_sensor_fix
        self.wallis = wallis
        self.clahe_after, self.clahe_clip, self.clahe_blend = clahe_after, clahe_clip, clahe_blend
        self._warpers = {}

    # ------------------------------------------------------------------ helpers
    def _warper(self, meta):
        cam = Camera.from_metadata_row(meta)
        key = (cam.fx, cam.fy, cam.cx, cam.cy, cam.k1, cam.k2, cam.p1, cam.p2, cam.k3)
        if key not in self._warpers:                      # built once per calibration; prepare() resets per frame
            self._warpers[key] = MaDCoWWarper(cam, mode="rect")
        return self._warpers[key]

    def _sensor_fix(self, raw, dn):
        x = self.prep.devignette(raw, dn)
        return self.prep.destripe(x)

    # ------------------------------------------------------------------ one frame
    def pixels(self, raw16, meta):
        """Steps before the DEM block (sensor fix / Restormer / MaDCoW in the altitude branch's order, then Wallis).
        Returns dict(branch, alt, day_night, p99_p1_range, imgs=[frame(, wallis)], mask, warper, times, t0, t_last)."""
        raw = np.asarray(raw16).astype(np.float32)
        if raw.ndim == 3:
            raw = raw[..., 0]
        if raw.shape != SENSOR_HW:
            raise ValueError(f"expected the raw {SENSOR_HW[1]}x{SENSOR_HW[0]} sensor frame, got {raw.shape[1]}x{raw.shape[0]}")
        alt = float(meta["alt"])
        branch = "low" if alt < self.thr else "high"
        t = {}
        t0 = time.perf_counter()
        dn, rng = self.prep.day_night(raw)
        W = self._warper(meta)

        if branch == "low":                               # sensor fix -> Restormer -> MaDCoW
            x = self._sensor_fix(raw, dn)
            t1 = time.perf_counter(); t["sensor_fix"] = t1 - t0
            x = self.prep.restore(x)
            t2 = time.perf_counter(); t["restormer"] = t2 - t1
            x01, _, _ = robust_normalize(x, None, 0.1, 99.9)
            W.prepare(x01)
            frame = W.undistort(x01)
            mask = W.mask.copy()
            t3 = time.perf_counter(); t["madcow"] = t3 - t2
        else:                                             # sensor fix -> MaDCoW -> Restormer
            x = self._sensor_fix(raw, dn) if self.high_sensor_fix else raw
            t1 = time.perf_counter(); t["sensor_fix"] = t1 - t0
            x01, _, _ = robust_normalize(x, None, 0.1, 99.9)
            W.prepare(x01)
            warped = W.undistort(x01)
            mask = W.mask.copy()
            if self.wallis:                               # low_alt 3.0.0: Wallis is part of the MaDCoW step, so before Restormer here
                warped, _ = adaptive_wallis(warped, mask)
                warped[~mask] = 0
            t2 = time.perf_counter(); t["madcow"] = t2 - t1
            frame = self.prep.restore(warped, valid=mask)
            t3 = time.perf_counter(); t["restormer"] = t3 - t2

        frame = np.clip(frame, 0, 1).astype(np.float32)   # cubic remap / network can overshoot a little
        frame[~mask] = 0
        imgs = [frame]
        if self.wallis:        # low_alt 3.0.0: low branch: Wallis right after MaDCoW; high branch: already applied before Restormer
            if branch == "low":
                wal, _ = adaptive_wallis(frame, mask)
                wal[~mask] = 0
            else:
                wal = frame
            imgs.append(wal)
        if self.clahe_after:   # low_alt 3.0.0: CLAHE last, at all altitudes (low: Restormer -> MaDCoW + Wallis -> CLAHE;
            #                    high: MaDCoW + Wallis -> Restormer -> CLAHE); extra ortho image
            cl, _ = clahe(imgs[1] if self.wallis else frame, mask, clip=self.clahe_clip, blend=self.clahe_blend)
            imgs.append(cl)
        t4 = time.perf_counter(); t["wallis"] = t4 - t3

        return dict(branch=branch, alt=alt, dn=dn, rng=rng, imgs=imgs, mask=mask, W=W, t=t, t0=t0, t4=t4, frame=frame, raw=raw)

    def process(self, raw16, meta, window=None, gsd=None, anchor=None):
        """window / gsd / anchor: passed to DemBlock.process (output grid, DEM anchor); None = its defaults."""
        px = self.pixels(raw16, meta)
        branch, alt, dn, rng, imgs, mask, W, t, t0, t4, frame = (px[k] for k in
            ("branch", "alt", "dn", "rng", "imgs", "mask", "W", "t", "t0", "t4", "frame"))
        mx, my, map_source = maps_or_recover(getattr(W, "map_x", None), getattr(W, "map_y", None), frame, px["raw"], meta, mask)
        d = self.dem.process(imgs, meta, anchor=anchor, gsd=gsd, window=window, src_maps=(mx, my), src_valid=mask)
        t5 = time.perf_counter(); t["dem"] = t5 - t4
        t["total"] = t5 - t0
        return dict(branch=branch, alt=alt, day_night=dn, p99_p1_range=rng,
                    ortho=d["ortho"][0], ortho_wallis=d["ortho"][1] if self.wallis else None,
                    ortho_clahe=d["ortho"][-1] if self.clahe_after else None, mask=d["mask"],
                    window=d["window"], h=d["h"], dem_mode=d["mode"], dem_weight=d["w"],
                    warped=frame, warped_mask=mask, map_x=mx, map_y=my, map_source=map_source,
                    times_ms={k: round(v * 1e3, 1) for k, v in t.items()})


# ---------------------------------------------------------------------- saving
def to_u16(img01, mask):
    """[0,1] -> uint16 with real pixels 1..65535 and no-data 0 (so a real black pixel is never read as a hole)."""
    out = np.round(np.clip(img01, 0, 1) * 65534.0).astype(np.uint16) + 1
    out[~mask] = 0
    return out


def main():
    ap = argparse.ArgumentParser(description="Altitude-switched preprocessing (Restormer / MaDCoW / DEM).")
    ap.add_argument("--images", type=Path, required=True, help="folder of raw 16-bit 320x256 frames")
    ap.add_argument("--meta", type=Path, required=True, help="metadata.csv (filename, alt, yaw, pitch, roll, cam_*, ...)")
    ap.add_argument("--out", type=Path, default=Path("out_preprocess"))
    ap.add_argument("--weights", type=Path, default=HERE / "weights")
    ap.add_argument("--dem", type=Path, default=HERE / "dem_tiles", help="DEM .tif or folder (empty -> flat ground)")
    ap.add_argument("--dem-type", default="dsm", choices=("dsm", "dtm"))
    ap.add_argument("--alt-threshold", type=float, default=500.0, help="metres; below -> Restormer first")
    ap.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    ap.add_argument("--frames", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-wallis", action="store_true")
    ap.add_argument("--no-clahe", action="store_true", help="skip CLAHE (default: ON, writes ortho_clahe/; applied after Restormer + MaDCoW)")
    ap.add_argument("--clahe-clip", type=float, default=2.0)
    ap.add_argument("--clahe-blend", type=float, default=1.0)
    ap.add_argument("--high-no-sensor-fix", action="store_true",
                    help="skip devignette/destripe in the >= threshold branch")
    ap.add_argument("--tta", action="store_true", help="Restormer x8 test-time augmentation (slower)")
    ap.add_argument("--save-warped", action="store_true", help="also save the MaDCoW frame and its maps")
    a = ap.parse_args()

    pp = Preprocessor(a.weights, a.dem, a.alt_threshold, a.device, not a.high_no_sensor_fix, not a.no_wallis,
                      a.tta, a.dem_type, not a.no_clahe, a.clahe_clip, a.clahe_blend)
    print(f"Restormer on {pp.prep.dev} | DEM: {'tiles from ' + str(a.dem) if pp.dem_used else 'none -> flat ground'} | "
          f"threshold {pp.thr:.0f} m", flush=True)
    meta = {r["filename"]: r for r in csv.DictReader(open(a.meta))}
    names = a.frames or [n for n in meta if (a.images / n).exists()]
    if a.limit:
        names = names[:a.limit]
    if not names:
        sys.exit("no frame of the metadata file was found in --images")
    subs = ["ortho", "mask"] + ([] if a.no_wallis else ["ortho_wallis"]) + ([] if a.no_clahe else ["ortho_clahe"]) + (["warped", "maps"] if a.save_warped else [])
    for s in subs:
        (a.out / s).mkdir(parents=True, exist_ok=True)

    stages = ["sensor_fix", "restormer", "madcow", "wallis", "dem", "total"]
    log = [["filename", "branch", "alt", "h", "dem_mode", "dem_weight", "day_night", "p99_p1_range",
            "ortho_w", "ortho_h", "gsd", "col0", "row0"] + [f"{s}_ms" for s in stages]]
    for i, f in enumerate(names, 1):
        raw = cv2.imread(str(a.images / f), cv2.IMREAD_UNCHANGED)
        if raw is None:
            print(f"skip {f}: cannot read", flush=True)
            continue
        o = pp.process(raw, meta[f])
        stem = Path(f).stem
        cv2.imwrite(str(a.out / "ortho" / f"{stem}.png"), to_u16(o["ortho"], o["mask"]))
        cv2.imwrite(str(a.out / "mask" / f"{stem}.png"), o["mask"].astype(np.uint8) * 255)
        if o["ortho_wallis"] is not None:
            cv2.imwrite(str(a.out / "ortho_wallis" / f"{stem}.png"), to_u16(o["ortho_wallis"], o["mask"]))
        if o["ortho_clahe"] is not None:
            cv2.imwrite(str(a.out / "ortho_clahe" / f"{stem}.png"), to_u16(o["ortho_clahe"], o["mask"]))
        if a.save_warped:
            cv2.imwrite(str(a.out / "warped" / f"{stem}.png"), to_u16(o["warped"], o["warped_mask"]))
            np.savez_compressed(a.out / "maps" / f"{stem}.npz", map_x=o["map_x"], map_y=o["map_y"])
        w = o["window"]
        log.append([f, o["branch"], o["alt"], round(o["h"], 1), o["dem_mode"], round(float(o["dem_weight"]), 3),
                    o["day_night"], round(o["p99_p1_range"], 1), o["ortho"].shape[1], o["ortho"].shape[0],
                    round(w.gsd, 4), round(w.col0, 2), round(w.row0, 2)] + [o["times_ms"].get(s, "") for s in stages])
        print(f"[{i}/{len(names)}] {f[:24]:24s} {o['branch']:4s} alt {o['alt']:7.1f} m  "
              f"{o['times_ms']['total']:7.1f} ms", flush=True)
    with open(a.out / "preprocess_log.csv", "w", newline="") as fh:
        csv.writer(fh).writerows(log)
    print("done ->", a.out)


if __name__ == "__main__":
    main()
