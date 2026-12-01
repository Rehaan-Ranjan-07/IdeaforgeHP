"""Step 1: every UAV frame -> north-up 256 px query -> SAMF embedding.

Repo pipeline (M1-M5) unchanged, then one added step: the 0.28 m/px image
is rotated north-up about its centre with M4's bearing, then brought to
256 px by uav_query.to_samf_px (TAD x2 encoder passes, area pooling).
Uses only the image, altitude, attitude and camera values.

    .venv/bin/python q01_queries.py
"""
import math
import os
import time

import cv2
import numpy as np

from common import IMAGES, MODELS, OUT, rows, save_frame
from geoloc import uav_query as U
from geoloc.samf_embed import SamfEmbedder


def north_up(img, mask, bearing):
    """Rotate so image-up points north. `bearing` = compass bearing of the
    current image-up (offset.py). Centre stays fixed, so M4's offset holds."""
    h, w = img.shape
    c = ((w - 1) / 2, (h - 1) / 2)
    M = cv2.getRotationMatrix2D(c, -bearing, 1.0)      # positive = counter-clockwise on screen
    r = cv2.warpAffine(img.astype(np.float32), M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    m = cv2.warpAffine(mask.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0) > 0
    # self-check: the rotated image's "up" must map back to compass bearing 0
    inv = cv2.invertAffineTransform(M)
    sx, sy = inv @ np.array([c[0], c[1] - 100.0, 1.0])
    up = (bearing + math.degrees(math.atan2(sx - c[0], -(sy - c[1])))) % 360
    assert min(up, 360 - up) < 0.5, f"north-up check failed: up -> {up:.2f} deg"
    return r, m


def main():
    qdir = os.path.join(OUT, "queries")
    tmp = os.path.join(OUT, "tmp")
    os.makedirs(qdir, exist_ok=True)
    os.makedirs(tmp, exist_ok=True)
    tad = U.load_tad(MODELS)
    recs, queries, queries_inv = [], [], []
    t0 = time.time()
    for i, meta in enumerate(rows()):
        keep = {}
        r = U.make_query(os.path.join(IMAGES, meta["filename"]), meta, tad, scratch=tmp, keep=keep)
        rot, rm = north_up(keep["m5"], keep["m5_mask"], r["img_up_bearing_deg"])
        q, qm, info = U.to_samf_px(rot, rm, tad)
        # the frame itself, for q04_vote_cfog.py (sub-square votes and CFOG)
        save_frame("", meta["filename"], U.stretch(rot, rm), rm, r["footprint_m"] / rot.shape[0])
        queries.append(q)
        queries_inv.append(U.inverted(q, qm))
        stem = os.path.splitext(meta["filename"])[0]
        cv2.imwrite(os.path.join(qdir, f"{stem}.png"), (q * 255 + 0.5).astype(np.uint8))
        recs.append(dict(filename=meta["filename"], alt=meta["alt"], footprint_m=r["footprint_m"],
                         offset_n_m=r["offset_n_m"], offset_e_m=r["offset_e_m"],
                         bearing=r["img_up_bearing_deg"], tilt=r["tilt_deg"], valid_frac=r["valid_frac"],
                         m5_px=r["m5_px"], tad_down=info["tad_down"], pre_pool_px=info["pre_pool_px"],
                         query_valid=float(qm.mean()), cam_fx=float(meta["cam_fx"])))
        if (i + 1) % 50 == 0:
            print(f"{i + 1} frames, {(time.time() - t0) / (i + 1):.2f} s/frame", flush=True)

    del tad
    samf = SamfEmbedder(MODELS)
    emb = np.concatenate([samf.queries(queries[i:i + 64]) for i in range(0, len(queries), 64)])
    emb_inv = np.concatenate([samf.queries(queries_inv[i:i + 64]) for i in range(0, len(queries_inv), 64)])
    cols = {k: np.array([r[k] for r in recs]) for k in recs[0]}
    np.savez(os.path.join(OUT, "queries.npz"), emb=emb.astype(np.float32), emb_inv=emb_inv.astype(np.float32),
             **cols)
    print(f"done: {len(recs)} queries in {time.time() - t0:.0f} s -> queries.npz")


if __name__ == "__main__":
    main()
