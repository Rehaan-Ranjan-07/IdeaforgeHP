"""Reference matcher: SIFT + Lowe ratio test (OpenCV). A sanity check: classic gradient features are expected to do
poorly thermal -> optical (contrast differs and polarity can flip), so a learned matcher should beat this easily."""
import cv2
import numpy as np


class Matcher:
    def __init__(self, device="cpu", n_features=4000, ratio=0.8):
        self.sift = cv2.SIFT_create(nfeatures=n_features)
        self.ratio = ratio

    def match(self, q, s, q_mask=None):
        sg = cv2.cvtColor(s, cv2.COLOR_RGB2GRAY)
        m = None if q_mask is None else q_mask.astype(np.uint8) * 255
        kq, dq = self.sift.detectAndCompute(q, m)
        ks, ds = self.sift.detectAndCompute(sg, None)
        if dq is None or ds is None or len(kq) < 2 or len(ks) < 2:
            return {"pts_q": np.zeros((0, 2)), "pts_s": np.zeros((0, 2))}
        good = [a for a, b in cv2.BFMatcher().knnMatch(dq, ds, k=2) if a.distance < self.ratio * b.distance]
        pq = np.array([kq[g.queryIdx].pt for g in good]).reshape(-1, 2)
        ps = np.array([ks[g.trainIdx].pt for g in good]).reshape(-1, 2)
        return {"pts_q": pq, "pts_s": ps, "n_kp": [len(kq), len(ks)]}
