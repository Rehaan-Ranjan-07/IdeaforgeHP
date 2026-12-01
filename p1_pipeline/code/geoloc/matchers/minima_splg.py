"""MINIMA SuperPoint + LightGlue (github.com/LSXI7/MINIMA, weights minima_lightglue.pth; Apache-2.0).

SuperPoint / LightGlue configs are MINIMA's load_model.load_sp_lg. Both images go in grey at the bench's working size
(SuperPoint's internal resize is disabled), so q and s keep the same m/px and keypoints are already in q / s pixels.
Needs its own environment (see matchers/README.md: minima_splg).
"""
import sys

import cv2
import torch

from . import REPOS, WEIGHTS

REPO = REPOS / "MINIMA"
CKPT = WEIGHTS / "minima/minima_lightglue.pth"

SP_CONF = dict(descriptor_dim=256, nms_radius=4, max_num_keypoints=2048, detection_threshold=0.0005, remove_borders=4)
LG_CONF = dict(name="lightglue", input_dim=256, descriptor_dim=256, add_scale_ori=False, n_layers=9, num_heads=4,
               flash=True, mp=False, depth_confidence=0.95, width_confidence=0.99, filter_threshold=0.1, weights=None)


class Matcher:
    def __init__(self, device="cuda", max_kp=2048):
        sys.path.insert(0, str(REPO / "third_party/LightGlue"))
        from lightglue import LightGlue, SuperPoint
        self.device = device
        self.extractor = SuperPoint(**dict(SP_CONF, max_num_keypoints=max_kp)).eval().to(device)
        self.matcher = LightGlue(features="superpoint", **LG_CONF).eval().to(device)
        sd = torch.load(CKPT, map_location=device)
        for i in range(LG_CONF["n_layers"]):                       # rename old state dict entries (as MINIMA does)
            sd = {k.replace(f"self_attn.{i}", f"transformers.{i}.self_attn")
                   .replace(f"cross_attn.{i}", f"transformers.{i}.cross_attn"): v for k, v in sd.items()}
        missing, unexpected = self.matcher.load_state_dict(sd, strict=False)
        assert not unexpected, unexpected
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()

    def _t(self, img):
        return torch.from_numpy(img)[None, None].float().to(self.device) / 255.0

    @torch.no_grad()
    def match(self, q, s, q_mask=None):
        sg = cv2.cvtColor(s, cv2.COLOR_RGB2GRAY)
        f0 = self.extractor.extract(self._t(q), resize=None)
        f1 = self.extractor.extract(self._t(sg), resize=None)
        m = self.matcher({"image0": f0, "image1": f1})
        idx = m["matches"][0]
        pq = f0["keypoints"][0][idx[:, 0]].cpu().numpy()
        ps = f1["keypoints"][0][idx[:, 1]].cpu().numpy()
        conf = m["matching_scores0"][0][idx[:, 0]].cpu().numpy()
        out = {"pts_q": pq, "pts_s": ps, "conf": conf, "n_kp": [int(f0["keypoints"].shape[1]),
                                                                int(f1["keypoints"].shape[1])]}
        if self.device.startswith("cuda"):
            out["gpu_peak_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
        return out
