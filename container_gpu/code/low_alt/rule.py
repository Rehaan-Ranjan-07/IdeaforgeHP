"""Frozen R2na_x3 answer rule: 14 signals -> logistic probability -> answer if P >= cut.

Signal definitions follow eval/e1_confidence.load and eval/score_frozen.py; nothing is fitted here. locate.py uses the
rule only when f2.json `answer` is not x3_valid (for example GEOLOC_LOW_MODE=legacy).
"""
import json
import math

import numpy as np


class Rule:
    """Logistic answer rule loaded from a frozen JSON file (feats, mu, sd, w, cut)."""

    def __init__(self, path):
        r = json.load(open(path))
        self.feats = r["feats"]
        self.mu, self.sd, self.w = np.array(r["mu"]), np.array(r["sd"]), np.array(r["w"])
        self.cut = float(r["cut"])
        assert len(self.w) == len(self.feats) + 1 and len(self.mu) == len(self.sd) == len(self.feats), "rule file shape mismatch"

    @staticmethod
    def signals(x1, x3, texture):
        """Return the rule's signals for one frame. x1: stage-1 values; x3: matcher values; texture: raw-frame gradient.
        NaN signals are not replaced here; prob() treats them as 0 (as e1_confidence.matrix)."""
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
        """Return the answer probability: NaN signals count as 0, and the logit is clipped to [-30, 30]."""
        x = np.nan_to_num(np.array([sig[k] for k in self.feats], float), nan=0.0)
        z = float(self.w[0] + ((x - self.mu) / self.sd) @ self.w[1:])
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))

    def answer(self, sig):
        """Return (answer, probability); the rule answers when the probability reaches the cut."""
        p = self.prob(sig)
        return p >= self.cut, p
