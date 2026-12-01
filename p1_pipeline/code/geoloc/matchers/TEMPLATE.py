"""Template for adding a stage-2 matcher to stage2_bench.py. Copy to matchers/<name>.py (or anywhere) and fill in.

Run with:   python pipeline_a/stage2_bench.py --mode isolated --matcher <name>          (file in matchers/)
       or:  python pipeline_a/stage2_bench.py --mode isolated --matcher path/to/my_matcher.py

The matcher's own packages (its repo, weights, torch/kornia version, ...) live in whatever environment you run the
bench from; the bench itself only needs numpy, opencv-python, rasterio and pyproj on top.
"""
import numpy as np


class Matcher:
    def __init__(self, device="cuda"):
        # Load the model once. Examples (pick what your matcher's repo documents):
        #   import kornia.feature as KF;  self.net = KF.LoFTR(pretrained="outdoor").eval().to(device)
        #   sys.path.insert(0, "/path/to/XoFTR");  from src.xoftr import XoFTR;  ...load weights...
        self.device = device

    def match(self, q, s, q_mask=None):
        """q: thermal uint8 grey (H, W); s: satellite crop uint8 RGB (Hs, Ws, 3), same heading and m/px as q and
        larger than it; q_mask: bool (H, W) of valid thermal pixels or None.

        Most matchers want a fixed input size or a multiple of 8/16/32: resize here and scale the points back to
        the ORIGINAL q / s pixel coordinates before returning. Convert grey/RGB as your model expects.
        """
        pts_q = np.zeros((0, 2))          # (N, 2) pixel (x, y) in q
        pts_s = np.zeros((0, 2))          # (N, 2) pixel (x, y) in s, same order
        conf = np.zeros((0,))             # optional per-match confidence
        # Optional: drop matches on invalid thermal pixels
        # if q_mask is not None and len(pts_q):
        #     keep = q_mask[pts_q[:, 1].astype(int).clip(0, q.shape[0] - 1), pts_q[:, 0].astype(int).clip(0, q.shape[1] - 1)]
        #     pts_q, pts_s, conf = pts_q[keep], pts_s[keep], conf[keep]
        return {"pts_q": pts_q, "pts_s": pts_s, "conf": conf}
        # A matcher that estimates the transform directly can instead return {"H": 3x3 (q -> s pixels), "score": x}.
