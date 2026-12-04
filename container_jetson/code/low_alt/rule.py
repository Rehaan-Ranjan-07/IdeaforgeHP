# low_alt 1.0.0 (2026-12-04). Ported from p1_pipeline (aquibvishesh @ 4f7a57d) code/geoloc/rule.py; unchanged apart from this line.
"""The frozen R2na_x3 answer rule for ONE frame: 14 signals -> logistic probability -> answer if P >= cut.
Same signal definitions as eval/e1_confidence.load (rows) and eval/score_frozen.py; nothing is fitted here and no ground truth exists.
"""
import json
import math

import numpy as np


class Rule:
    def __init__(self, path):
        r = json.load(open(path))
        self.feats = r["feats"]
        self.mu, self.sd, self.w = np.array(r["mu"]), np.array(r["sd"]), np.array(r["w"])
        self.cut = float(r["cut"])
        assert len(self.w) == len(self.feats) + 1 and len(self.mu) == len(self.sd) == len(self.feats), "rule file shape mismatch"

    @staticmethod
    def signals(x1, x3, texture):
        """x1: stage-1 values of the frame; x3: matcher values; texture: raw-frame gradient. NaN becomes 0 (e1_confidence.matrix)."""
        peak, margin = x1["peak"], x1["margin"]
        s = dict(
            margin=margin, peak=peak, peak2=peak - margin, psr=x1["psr"],
            shift_frac=x1["shift_m"] / x1["level_m"],
            from_vote=1.0 if x3["winner_src"] in ("vote", "vote2") else 0.0,
            log_rank=math.log1p(max(x3["winner_src_rank"], 0)),
            winner_score=x1["winner_score"], n_crops=float(x1["n_crops"]), texture=texture,
            x3_log_inliers=math.log1p(max(x3["x3_inliers"], 0)), x3_inlier_ratio=x3["x3_inlier_ratio"],
            x3_agree_cfog1=1.0 if x3["x3_agree_cfog1"] else 0.0, x3_runner_ratio=x3["x3_runner_ratio"])
        return s

    def prob(self, sig):
        x = np.nan_to_num(np.array([sig[k] for k in self.feats], float), nan=0.0)
        z = float(self.w[0] + ((x - self.mu) / self.sd) @ self.w[1:])
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))

    def answer(self, sig):
        p = self.prob(sig)
        return p >= self.cut, p
