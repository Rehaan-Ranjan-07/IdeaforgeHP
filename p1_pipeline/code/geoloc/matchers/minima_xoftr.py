"""MINIMA XoFTR, detector-free (github.com/LSXI7/MINIMA, weights minima_xoftr.ckpt; MINIMA Apache-2.0, XoFTR Apache-2.0).

Config and thresholds are MINIMA's load_model.load_xoftr (coarse 0.3, fine 0.1). Both images go in grey at the bench's
working size, each rounded down to a multiple of 8 (MINIMA's df); points are scaled back to the original q / s pixels.
Needs its own environment (see matchers/README.md: minima_xoftr).
"""
import sys

import cv2
import numpy as np
import torch

from . import REPOS, WEIGHTS

REPO = REPOS / "MINIMA"
CKPT = WEIGHTS / "minima/minima_xoftr.ckpt"
DF = 8


class Matcher:
    def __init__(self, device="cuda", match_thr=0.3, fine_thr=0.1):
        sys.path.insert(0, str(REPO))
        from src.config.default import get_cfg_defaults
        from src.utils.data_io import lower_config
        from third_party.XoFTR.src.xoftr import XoFTR
        cfg = lower_config(get_cfg_defaults(inference=True))["xoftr"]
        cfg["match_coarse"]["thr"] = match_thr
        cfg["fine"]["thr"] = fine_thr
        self.device = device
        self.net = XoFTR(config=cfg)
        self.net.load_state_dict(torch.load(CKPT, map_location="cpu")["state_dict"], strict=True)
        self.net = self.net.eval().to(device)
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
               "conf": batch["mconf_f"].cpu().numpy()}
        if self.device.startswith("cuda"):
            out["gpu_peak_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
        return out
