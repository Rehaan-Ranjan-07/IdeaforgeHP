"""Vignetting (dark-rim / narcissus) removal on the raw 16-bit sensor grid, before flattening.
Ported from the preprocessing_rehaan branch (MaDCoW/tirpp/sensor.py: SensorCalibration.estimate and
fit_vignetting_amplitude / remove_vignetting); only the vignetting part, bad pixels are not included.

The pattern is learned ONCE from a stack of frames of the same camera (scene-based: the per-pixel median over many
different scenes leaves only what the sensor adds). Its strength is then fitted per frame, so each frame is still
handled on its own. Learn it from frames you do NOT score (e.g. the ones above the test altitude), and for the final
from dev frames of the same camera, before the test.

    python -m prep.vignette --images <dir> --meta metadata.csv --min-alt 1000 --out vignette.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def estimate_field(frames, sigma: float = 8.0) -> np.ndarray:
    """(N, H, W) raw frames -> zero-median low-frequency offset field (H, W), in sensor counts."""
    import cv2
    frames = np.asarray(frames, np.float32)
    med = np.median(frames.reshape(len(frames), -1), axis=1)
    o = np.median(frames - med[:, None, None], axis=0)
    F = cv2.GaussianBlur(o, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)
    return (F - np.median(F)).astype(np.float32)


def fit_amplitude(f, F, clip=(0.3, 2.5)) -> float:
    """Robust (Tukey re-weighted) amplitude of the field in this frame, on a heavily low-passed copy."""
    import cv2
    lp = cv2.GaussianBlur(f.astype(np.float32), (0, 0), 6)
    y = (lp - np.median(lp)).ravel()
    x = (F - np.median(F)).ravel()
    w, a = np.ones_like(y), 1.0
    for _ in range(6):
        a = float((w * x * y).sum() / ((w * x * x).sum() + 1e-9))
        r = y - a * x
        s = 1.4826 * np.median(np.abs(r)) + 1e-6
        u = np.clip(r / (4.685 * s), -1, 1)
        w = (1 - u ** 2) ** 2
    return float(np.clip(a, *clip))


class Vignette:
    def __init__(self, path):
        z = np.load(path)
        self.F = z["field"].astype(np.float32)

    def __call__(self, img):
        """Raw frame -> frame with a * F subtracted (float32, same counts scale). Returns (frame, a)."""
        f = img.astype(np.float32)
        if f.shape != self.F.shape:
            raise ValueError(f"frame {f.shape} != vignetting field {self.F.shape} (other camera?)")
        a = fit_amplitude(f, self.F)
        return f - a * self.F, a


def main():
    import cv2
    import pandas as pd
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--min-alt", type=float, default=None, help="learn only from frames at or above this altitude")
    ap.add_argument("--max-alt", type=float, default=None, help="... or only below this altitude")
    ap.add_argument("--max-frames", type=int, default=400)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = pd.read_csv(a.meta)
    if a.min_alt is not None:
        d = d[d.alt >= a.min_alt]
    if a.max_alt is not None:
        d = d[d.alt < a.max_alt]
    d = d.sample(min(len(d), a.max_frames), random_state=0)
    fr = [cv2.imread(str(Path(a.images) / f), cv2.IMREAD_UNCHANGED) for f in d.filename]
    fr = np.stack([f for f in fr if f is not None]).astype(np.float32)
    F = estimate_field(fr)
    np.savez(a.out, field=F, n_frames=len(fr), files=np.array(list(d.filename)))
    print(f"vignetting field from {len(fr)} frames: range {F.min():.1f} .. {F.max():.1f} counts "
          f"(frames span {np.median(fr.reshape(len(fr), -1), 1).std():.1f} counts frame-to-frame) -> {a.out}")


if __name__ == "__main__":
    main()
