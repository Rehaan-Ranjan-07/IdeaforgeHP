"""Apply sensor corrections and Restormer to a raw 16-bit thermal frame, on the raw sensor grid before rectification.

image_proc.Preprocessor builds ThermalPrep(camera_maps.npz, restormer_thermal_merged.pth) once and calls it per frame.

Every step is blind (one frame, no clean reference). The output stays > 0 because the pipeline treats 0 as no-data.

  * devignette and destripe run only on the raw 256x320 sensor grid: the vignette maps and the column/row stripe model
    are tied to sensor pixels (stripes come from per-column readout amplifiers). Any other size (for example a MaDCoW
    or orthorectified frame) raises an explicit error instead of correcting the wrong pixels.
  * restore() accepts a validity mask, so the black canvas pixels of a warped frame do not skew the percentile scaling,
    and it also works on [0, 1] frames (no floor of 1.0 on the scale for them).
  * restore(keep=a) puts back a share a of the removed noise (two-stage denoising); keep=0 gives the plain Restormer output.
  * day_night can be forced (dn="day" or "night"); info also reports the p99-p1 range used for the decision.
  * torch is imported only when the network is used, so the sensor corrections run, and can be tested, without it.
"""
import warnings

import cv2
import numpy as np


class ThermalPrep:
    """Correct a raw thermal frame (devignette, destripe) and optionally denoise it with Restormer."""

    def __init__(self, maps_npz, restormer_ckpt=None, device=None, night_range_thr=760.0, devignette=True,
                 destripe=True, tta=False):
        M = np.load(maps_npz)
        self.V = {"day": M["V_day"].astype(np.float32), "night": M["V_night"].astype(np.float32)}
        self.sensor_shape = self.V["day"].shape                      # (256, 320)
        self.thr, self.do_vig, self.do_str, self.tta = night_range_thr, devignette, destripe, tta
        self.net, self.dev = None, device
        if restormer_ckpt:
            import torch
            from high_alt.image_proc.restormer_arch import load_restormer
            self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.net = load_restormer(restormer_ckpt, weights_only=True).to(self.dev).eval()   # Original or pruned (widths in the checkpoint)

    # ------------------------------------------------------------------ checks
    def _check_sensor_grid(self, x, step):
        if x.shape[:2] != self.sensor_shape:
            raise ValueError(
                f"ThermalPrep.{step} needs the RAW sensor frame {self.sensor_shape[1]}x{self.sensor_shape[0]}, "
                f"got {x.shape[1]}x{x.shape[0]}. Run ThermalPrep BEFORE MaDCoW / DEM / any warp "
                f"(or build it with devignette=False, destripe=False).")

    # ------------------------------------------------------------------ steps
    def day_night(self, x):
        """Return ('day' or 'night', p99 - p1 range); a range below night_range_thr means night."""
        p1, p99 = np.percentile(x, [1, 99])
        rng = float(p99 - p1)
        return ("night" if self.thr > rng else "day"), rng

    def devignette(self, x, dn):
        """Subtract the `dn` vignette map, scaled by its least-squares fit (clipped to [0, 2.5]) to the low-pass frame."""
        self._check_sensor_grid(x, "devignette")
        V = self.V[dn]
        h, w = x.shape
        lp = cv2.GaussianBlur(x, (0, 0), 24)
        lp = lp - lp[h // 2 - 16:h // 2 + 16, w // 2 - 20:w // 2 + 20].mean()   # = [112:144, 140:180] on 256x320
        m = np.abs(V) > 40
        amp = float(np.clip(np.sum(lp[m] * V[m]) / max(float(np.sum(V[m] ** 2)), 1e-9), 0, 2.5))
        return x - amp * V

    def destripe(self, x):
        """Subtract column and row stripes, estimated as median high-pass residuals away from strong edges."""
        self._check_sensor_grid(x, "destripe")
        hp = x - cv2.GaussianBlur(x, (0, 0), 2.0)
        g = cv2.GaussianBlur(x, (0, 0), 1.5)
        gm = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
        hpm = np.where(gm > np.percentile(gm, 60), np.nan, hp)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)              # An all-NaN column gets no correction
            col = np.nan_to_num(np.nanmedian(hpm, axis=0))
            row = np.nan_to_num(np.nanmedian(hpm, axis=1))
        col -= cv2.GaussianBlur(col[None], (0, 0), 4)[0]
        row -= cv2.GaussianBlur(row[None], (0, 0), 4)[0]
        return x - col[None, :] - row[:, None]

    def restore(self, x, valid=None, keep=0.0):
        """Denoise with Restormer. valid: boolean mask of real pixels (warped frames); keep: share of removed noise put back."""
        if self.net is None:
            raise RuntimeError("restore() needs restormer_ckpt")
        import torch
        x = np.asarray(x, np.float32)
        v = np.ones(x.shape, bool) if valid is None else np.asarray(valid, bool)
        if valid is not None and (~v).any():          # Fill the canvas so it neither skews the scaling nor creates a hard edge
            x = x.copy()
            x[~v] = float(np.median(x[v]))
        lo, hi = np.percentile(x[v], [0.5, 99.5])
        floor = 1.0 if hi > 2.0 else 1e-6               # 16-bit counts keep the old floor; [0, 1] frames are not flattened
        sc = max(float(hi - lo), floor)

        def run(a):
            with torch.no_grad():
                t = torch.from_numpy(np.ascontiguousarray((a - lo) / sc, dtype=np.float32))[None, None].to(self.dev)
                return self.net(t)[0, 0].float().cpu().numpy()

        if not self.tta:
            out = run(x)
        else:
            out = np.zeros_like(x, dtype=np.float64)
            for rot in range(4):
                for flip in (False, True):
                    a = np.rot90(x[:, ::-1] if flip else x, rot)
                    o = np.rot90(run(a), -rot)
                    out += o[:, ::-1] if flip else o
            out /= 8
        out = (out * sc + lo).astype(np.float32)
        if keep > 0:
            out = out + float(keep) * (x - out)
        if valid is not None:
            out[~v] = 0
        return out

    def __call__(self, img16, dn=None):
        """Run the enabled steps on a raw frame; return (frame shifted to a minimum of 1.0, info dict)."""
        x = img16.astype(np.float32)
        auto, rng = self.day_night(x)
        dn = dn or auto
        if self.do_vig:
            x = self.devignette(x, dn)
        if self.do_str:
            x = self.destripe(x)
        if self.net is not None:
            x = self.restore(x)
        return (x - x.min() + 1.0).astype(np.float32), dict(day_night=dn, auto_day_night=auto, p99_p1_range=rng)
