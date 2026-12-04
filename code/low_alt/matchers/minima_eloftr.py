# low_alt 1.0.0 (2026-12-04). Ported from p1_pipeline (aquibvishesh @ 4f7a57d) code/geoloc/matchers/minima_eloftr.py; unchanged apart from this line.
"""MINIMA ELoFTR, detector-free (weights minima_eloftr.ckpt from github.com/LSXI7/MINIMA; Apache-2.0).

MINIMA ships no ELoFTR inference code, so the model is the upstream EfficientLoFTR (github.com/zju3dv/EfficientLoFTR,
pinned at ffd4a46, the last Apache-2.0 commit) with its README's 'full' config, reparameterised, fp32, coarse thr 0.2.
Both images go in grey at the bench's working size, each rounded down to a multiple of 32; points are scaled back to
the original q / s pixels.
Needs its own environment (see matchers/README.md: minima_eloftr).
"""
import sys
from copy import deepcopy

import cv2
import numpy as np
import torch

from . import REPOS, WEIGHTS

REPO = REPOS / "EfficientLoFTR"
CKPT = WEIGHTS / "minima/minima_eloftr.ckpt"
DF = 32


class Matcher:
    def __init__(self, device="cuda", thr=0.2):
        sys.path.insert(0, str(REPO))
        from src.loftr import LoFTR, full_default_cfg, reparameter
        cfg = deepcopy(full_default_cfg)
        cfg["match_coarse"]["thr"] = thr
        self.device = device
        net = LoFTR(config=cfg)
        net.load_state_dict(torch.load(CKPT, map_location="cpu")["state_dict"], strict=True)
        self.net = reparameter(net).eval().to(device)
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()

    def _prep(self, img):
        h, w = img.shape
        wn, hn = w // DF * DF, h // DF * DF
        t = torch.from_numpy(cv2.resize(img, (wn, hn), interpolation=cv2.INTER_AREA))[None, None]
        return t.float().to(self.device) / 255.0, np.array([w / wn, h / hn])

    @torch.no_grad()
    def match(self, q, s, q_mask=None):
        sg = cv2.cvtColor(s, cv2.COLOR_RGB2GRAY)
        i0, k0 = self._prep(q)
        i1, k1 = self._prep(sg)
        batch = {"image0": i0, "image1": i1}
        self.net(batch)
        out = {"pts_q": batch["mkpts0_f"].cpu().numpy() * k0, "pts_s": batch["mkpts1_f"].cpu().numpy() * k1,
               "conf": batch["mconf"].cpu().numpy()}
        if self.device.startswith("cuda"):
            out["gpu_peak_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
        return out
