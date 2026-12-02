"""Feature matching used ONLY as a measurement tool for PPT (SIFT + robust homography)."""
from __future__ import annotations

import cv2
import numpy as np


def to_u8(img: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Any dtype / channels -> uint8 gray, contrast-stretched (1-99 percentile) inside the mask."""
    if img.ndim == 3:
        img = img[..., :3].mean(-1)
    if img.dtype == np.uint8 and mask is None:
        return img
    vals = img[mask] if mask is not None and mask.any() else img.ravel()
    lo, hi = np.percentile(vals, [1, 99]) if vals.size else (0, 1)
    out = np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    if mask is not None:
        out[~mask] = 0
    return out


def _erode(mask, px=4):
    if mask is None:
        return None
    return cv2.erode(mask.astype(np.uint8), np.ones((2 * px + 1, 2 * px + 1), np.uint8)) > 0


_SIFT = {}


def sift(nfeatures=6000):
    if nfeatures not in _SIFT:
        _SIFT[nfeatures] = cv2.SIFT_create(nfeatures=nfeatures)
    return _SIFT[nfeatures]


_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def prep_u8(img, mask=None, clahe=False, invert=False, highpass=0.0):
    """8-bit matcher input: contrast stretch, optional local-contrast evening (CLAHE), optional
    brightness flip (heat photos are often 'negative' compared with daytime satellite photos).
    highpass > 0: subtract a blur of that many pixels first, keeping edges/outlines and removing big
    smooth brightness differences (e.g. warm water vs cool fields)."""
    if highpass > 0:
        f = img.astype(np.float32) if img.ndim == 2 else img[..., :3].mean(-1).astype(np.float32)
        f = f - cv2.GaussianBlur(f, (0, 0), highpass)
        img = f - f.min()
    a = to_u8(img, mask)
    if clahe:
        a = _CLAHE.apply(a)
    if invert:
        a = 255 - a
    if mask is not None:
        a = a.copy()
        a[~mask] = 0
    return a


def match_sift(img1, img2, mask1=None, mask2=None, ratio=0.8, nfeatures=6000, clahe=False, invert1=False):
    """Returns matched point arrays p1 (n,2), p2 (n,2) after Lowe's ratio test.

    clahe=True evens out local contrast first (helps when the photo and map differ in season/light).
    """
    a, b = prep_u8(img1, mask1, clahe, invert1), prep_u8(img2, mask2, clahe)
    m1 = _erode(mask1)
    m2 = _erode(mask2)
    det = sift(nfeatures)
    k1, d1 = det.detectAndCompute(a, None if m1 is None else m1.astype(np.uint8))
    k2, d2 = det.detectAndCompute(b, None if m2 is None else m2.astype(np.uint8))
    if d1 is None or d2 is None or len(k1) < 2 or len(k2) < 2:
        return np.zeros((0, 2)), np.zeros((0, 2))
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < ratio * n.distance]
    p1 = np.float64([k1[m.queryIdx].pt for m in good]).reshape(-1, 2)
    p2 = np.float64([k2[m.trainIdx].pt for m in good]).reshape(-1, 2)
    return p1, p2


_LEARNED = {}
_DEVICE = None
ELOFTR_SIDE = 832  # working size (longest side) for the ELoFTR-type matchers ("enlarge_pad" mode)
ELOFTR_MODE = "stretch"  # how ELoFTR-type matchers (MatchAnything, ELoFTR) get images: stretch | pad | enlarge_pad
MAX_SIDE_GPU = 1600  # longest side fed to LoFTR (both images shrunk by one common factor if larger)
MAX_SIDE_CPU = 840
MAX_BLOCK_PAIRS = 2.0e8  # cap on (8x8 blocks in image 1) x (blocks in image 2) for LoFTR memory


def device():
    """'cuda' when a GPU is available (set PPT_DEVICE=cpu to force CPU)."""
    global _DEVICE
    if _DEVICE is None:
        import os
        import torch
        want = os.environ.get("PPT_DEVICE", "auto")
        _DEVICE = "cuda" if (want != "cpu" and torch.cuda.is_available()) else "cpu"
    return _DEVICE


def _use_fp16():
    import os
    return device() == "cuda" and os.environ.get("PPT_FP16", "0") == "1"


def _learned_model(kind):
    """Load a pretrained matcher once (weights download on first use; CPU is fine for small images)."""
    if kind not in _LEARNED:
        import kornia.feature as KF
        dev = device()
        if kind == "loftr":
            _LEARNED[kind] = KF.LoFTR(pretrained="outdoor").eval().to(dev)
        elif kind == "minima_loftr":  # LoFTR retrained across image types by MINIMA (Apache-2.0)
            import torch
            from pathlib import Path as _P
            ck = _P(__file__).resolve().parents[1] / "data" / "weights" / "minima_loftr.ckpt"
            sd = torch.load(ck, map_location="cpu", weights_only=True)  # safe loader: tensors only
            sd = sd.get("state_dict", sd)
            sd = {k[len("matcher."):] if k.startswith("matcher.") else k: v for k, v in sd.items()}
            m = KF.LoFTR(pretrained=None)
            m.load_state_dict(sd, strict=True)
            _LEARNED[kind] = m.eval().to(dev)
        elif kind in ("matchanything", "eloftr"):
            # MatchAnything-ELoFTR (trained across image types) or plain EfficientLoFTR; both Apache-2.0
            from transformers import AutoImageProcessor, AutoModelForKeypointMatching
            name = {"matchanything": "zju-community/matchanything_eloftr",
                    "eloftr": "zju-community/efficientloftr"}[kind]
            _LEARNED[kind] = (AutoImageProcessor.from_pretrained(name),
                              AutoModelForKeypointMatching.from_pretrained(name).eval().to(dev))
        elif kind == "disk_lightglue":
            _LEARNED[kind] = (KF.DISK.from_pretrained("depth").eval().to(dev), KF.LightGlueMatcher("disk").eval().to(dev))
        else:
            raise ValueError(kind)
    return _LEARNED[kind]


def match_learned(img1, img2, mask1=None, mask2=None, kind="loftr", max_side=None, min_conf=0.3,
                  clahe=False, invert1=False, highpass=0.0):
    """Matches from a pretrained deep matcher. NOT rotation-invariant: both images should face the
    same way (which is what north-up rectification gives). Returns p1, p2 in original pixel coords.

    Both images are shrunk by the SAME factor (only if the larger one exceeds max_side), so their
    relative scale stays exactly 1 - these matchers are not scale-invariant."""
    import torch
    if max_side is None:
        max_side = MAX_SIDE_GPU if device() == "cuda" else MAX_SIDE_CPU
    s_common = min(1.0, max_side / max(max(img1.shape[:2]), max(img2.shape[:2])))
    # LoFTR compares every 8x8 block of one image with every block of the other: memory grows with
    # (blocks1 x blocks2). Cap that product so large search windows do not run out of GPU memory.
    pairs = (img1.shape[0] * img1.shape[1] / 64.0) * (img2.shape[0] * img2.shape[1] / 64.0)
    if pairs * s_common ** 4 > MAX_BLOCK_PAIRS:
        s_common = (MAX_BLOCK_PAIRS / pairs) ** 0.25
    try:
        return _match_learned_at(img1, img2, mask1, mask2, kind, s_common, min_conf, clahe, invert1, highpass)
    except RuntimeError as e:  # includes torch.cuda.OutOfMemoryError: retry smaller instead of crashing
        if "out of memory" not in str(e).lower():
            raise
        import torch
        torch.cuda.empty_cache()
        return _match_learned_at(img1, img2, mask1, mask2, kind, s_common * 0.7, min_conf, clahe, invert1, highpass)


def _match_learned_at(img1, img2, mask1, mask2, kind, s_common, min_conf, clahe, invert1, highpass):
    import torch

    def prep(img, mask, inv=False):
        a = prep_u8(img, mask, clahe, inv, highpass)
        s = s_common
        if s < 1.0:
            a = cv2.resize(a, (int(round(a.shape[1] * s)) // 8 * 8, int(round(a.shape[0] * s)) // 8 * 8),
                           interpolation=cv2.INTER_AREA)
        else:
            a = a[: a.shape[0] // 8 * 8, : a.shape[1] // 8 * 8]
        sx = a.shape[1] / img.shape[1] if s < 1.0 else 1.0
        sy = a.shape[0] / img.shape[0] if s < 1.0 else 1.0
        return torch.from_numpy(a).float()[None, None] / 255.0, sx, sy

    t1, sx1, sy1 = prep(img1, mask1, invert1)
    t2, sx2, sy2 = prep(img2, mask2)
    dev = device()
    import contextlib
    amp = torch.autocast("cuda", dtype=torch.float16) if _use_fp16() else contextlib.nullcontext()
    with torch.inference_mode(), amp:
        if kind in ("matchanything", "eloftr"):
            proc, model = _learned_model(kind)
            ims = [(t[0, 0].numpy() * 255).astype(np.uint8) for t in (t1, t2)]
            hh0 = int(np.ceil(max(ims[0].shape[0], ims[1].shape[0]) / 32) * 32)
            ww0 = int(np.ceil(max(ims[0].shape[1], ims[1].shape[1]) / 32) * 32)
            if ELOFTR_MODE == "stretch":
                # Stretch both to one common size (default). Measured best for MatchAnything on real heat
                # photos (0.920 vs 0.888 enlarge+pad vs 0.873 pad) even though it changes relative scale.
                rgb = [np.repeat(im[..., None], 3, -1) for im in ims]
                inputs = proc(rgb, return_tensors="pt", size={"height": hh0, "width": ww0}).to(dev)
                sizes = [im.shape[:2] for im in ims]
                up = 1.0
            else:
                # "pad": keep scale, pad to a common canvas; "enlarge_pad": enlarge both equally first.
                up = max(1.0, ELOFTR_SIDE / max(max(im.shape) for im in ims)) if ELOFTR_MODE == "enlarge_pad" else 1.0
                if up > 1.0:
                    ims = [cv2.resize(im, (int(round(im.shape[1] * up)), int(round(im.shape[0] * up))),
                                      interpolation=cv2.INTER_CUBIC) for im in ims]
                hh = int(np.ceil(max(ims[0].shape[0], ims[1].shape[0]) / 32) * 32)
                ww = int(np.ceil(max(ims[0].shape[1], ims[1].shape[1]) / 32) * 32)
                canv = []
                for im in ims:
                    c = np.zeros((hh, ww), np.uint8)
                    c[: im.shape[0], : im.shape[1]] = im
                    canv.append(np.repeat(c[..., None], 3, -1))
                inputs = proc(canv, return_tensors="pt", do_resize=False).to(dev)
                sizes = [(hh, ww), (hh, ww)]
            outm = model(**inputs)
            outm = type(outm)(**{k: (v.float().cpu() if hasattr(v, "cpu") else v) for k, v in outm.items()})
            res = proc.post_process_keypoint_matching(outm, [sizes], threshold=min_conf)[0]
            k1, k2 = res["keypoints0"].numpy().astype(float), res["keypoints1"].numpy().astype(float)
            inside = ((k1[:, 0] < ims[0].shape[1]) & (k1[:, 1] < ims[0].shape[0]) &
                      (k2[:, 0] < ims[1].shape[1]) & (k2[:, 1] < ims[1].shape[0]))
            k1, k2 = k1[inside] / up, k2[inside] / up  # back to the original pixel grid
        elif kind in ("loftr", "minima_loftr"):
            out = _learned_model(kind)({"image0": t1.to(dev), "image1": t2.to(dev)})
            k1, k2 = out["keypoints0"].float().cpu().numpy(), out["keypoints1"].float().cpu().numpy()
            conf = out["confidence"].float().cpu().numpy()
            keep = conf >= min_conf
            k1, k2 = k1[keep], k2[keep]
        else:
            disk, lg = _learned_model("disk_lightglue")
            import kornia.feature as KF
            f1 = disk(t1.to(dev).repeat(1, 3, 1, 1), 2048, pad_if_not_divisible=True)[0]
            f2 = disk(t2.to(dev).repeat(1, 3, 1, 1), 2048, pad_if_not_divisible=True)[0]
            lafs1 = KF.laf_from_center_scale_ori(f1.keypoints[None], torch.ones(1, len(f1.keypoints), 1, 1, device=dev))
            lafs2 = KF.laf_from_center_scale_ori(f2.keypoints[None], torch.ones(1, len(f2.keypoints), 1, 1, device=dev))
            _, idx = lg(f1.descriptors, f2.descriptors, lafs1, lafs2,
                        hw1=torch.tensor(t1.shape[2:], device=dev), hw2=torch.tensor(t2.shape[2:], device=dev))
            idx = idx.cpu().numpy()
            k1 = f1.keypoints.float().cpu().numpy()[idx[:, 0]]
            k2 = f2.keypoints.float().cpu().numpy()[idx[:, 1]]
    p1 = np.column_stack([(k1[:, 0] + 0.5) / sx1 - 0.5, (k1[:, 1] + 0.5) / sy1 - 0.5]) if len(k1) else np.zeros((0, 2))
    p2 = np.column_stack([(k2[:, 0] + 0.5) / sx2 - 0.5, (k2[:, 1] + 0.5) / sy2 - 0.5]) if len(k2) else np.zeros((0, 2))
    # drop matches that land in the empty (masked-out) parts of either image
    keep = np.ones(len(p1), bool)
    for p, m in ((p1, _erode(mask1)), (p2, _erode(mask2))):
        if m is not None and len(p):
            c = np.clip(p[:, 0].round().astype(int), 0, m.shape[1] - 1)
            r = np.clip(p[:, 1].round().astype(int), 0, m.shape[0] - 1)
            keep &= m[r, c]
    return p1[keep], p2[keep]


def match(img1, img2, mask1=None, mask2=None, matcher="sift", ratio=0.8, clahe=False, invert1=False, **opts):
    """opts for learned matchers: min_conf (keep spots at least this confident), highpass (pixels)."""
    if matcher == "sift":
        return match_sift(img1, img2, mask1, mask2, ratio=ratio, clahe=clahe, invert1=invert1)
    return match_learned(img1, img2, mask1, mask2, kind=matcher, clahe=clahe, invert1=invert1, **opts)


def fit_homography(p1, p2, thresh=3.0):
    """Robust homography p1 -> p2. Returns (H or None, inlier bool mask)."""
    if len(p1) < 8:
        return None, np.zeros(len(p1), bool)
    method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
    H, inl = cv2.findHomography(p1, p2, method, thresh, maxIters=10000, confidence=0.999)
    if H is None:
        return None, np.zeros(len(p1), bool)
    return H, inl.ravel().astype(bool)


def fit_similarity_ransac(p1, p2, thresh=3.0):
    """Shift + rotation + uniform scale (4 numbers). Needs fewer good matches than a homography."""
    if len(p1) < 4:
        return None, np.zeros(len(p1), bool)
    M, inl = cv2.estimateAffinePartial2D(p1, p2, method=cv2.RANSAC, ransacReprojThreshold=thresh,
                                         maxIters=5000, confidence=0.999)
    if M is None:
        return None, np.zeros(len(p1), bool)
    return np.vstack([M, [0, 0, 1]]), inl.ravel().astype(bool)


def fit_translation_vote(p1, p2, thresh=3.0):
    """Pure shift found by voting: every match votes for the offset it implies; the most popular
    offset wins. Works even if 90% of matches are wrong, but only if the two images already share
    orientation and scale - which is exactly what PPT provides."""
    if len(p1) < 3:
        return None, np.zeros(len(p1), bool)
    d = p2 - p1
    cell = max(thresh, 1.0)
    keys = np.floor(d / cell).astype(np.int64)
    # count votes in each cell including its 8 neighbours (handles offsets on a cell border)
    from collections import Counter
    c = Counter(map(tuple, keys))
    best, best_n = None, -1
    for (kx, ky) in c:
        n = sum(c.get((kx + a, ky + b), 0) for a in (-1, 0, 1) for b in (-1, 0, 1))
        if n > best_n:
            best, best_n = (kx, ky), n
    centre = (np.array(best) + 0.5) * cell
    inl = np.linalg.norm(d - centre, axis=1) <= 1.5 * cell
    t = np.median(d[inl], axis=0)
    inl = np.linalg.norm(d - t, axis=1) <= thresh
    if inl.sum() >= 2:
        t = d[inl].mean(0)
    return np.array([[1, 0, t[0]], [0, 1, t[1]], [0, 0, 1]], float), inl


def fit_model(p1, p2, model="homography", thresh=3.0):
    if model == "homography":
        return fit_homography(p1, p2, thresh)
    if model == "similarity":
        return fit_similarity_ransac(p1, p2, thresh)
    if model == "translation":
        return fit_translation_vote(p1, p2, thresh)
    raise ValueError(model)


def apply_h(H, pts):
    pts = np.asarray(pts, float).reshape(-1, 2)
    q = np.column_stack([pts, np.ones(len(pts))]) @ H.T
    return q[:, :2] / q[:, 2:3]


def fit_similarity(src, dst):
    """Least-squares similarity (Umeyama): dst ~ s R src + t. Returns 2x3 matrix."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1, d])
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / max((a ** 2).sum() / len(src), 1e-12)
    t = md - s * R @ ms
    return np.column_stack([s * R, t])


def residual_metrics(H, eval_pts):
    """How far H is from the closest similarity over eval_pts (pixels of the query image).

    Returns scale, rotation (deg), max and median displacement (in pixels of the target image).
    For a perfect PPT image matched to a north-up map at the same GSD: scale 1, rotation 0,
    displacement ~0 (only a shift remains).
    """
    dst = apply_h(H, eval_pts)
    ok = np.isfinite(dst).all(1)
    if ok.sum() < 3:
        return dict(scale=np.nan, rot_deg=np.nan, persp_max_px=np.nan, persp_med_px=np.nan)
    S = fit_similarity(eval_pts[ok], dst[ok])
    pred = eval_pts[ok] @ S[:, :2].T + S[:, 2]
    disp = np.linalg.norm(dst[ok] - pred, axis=1)
    return dict(scale=float(np.sqrt(abs(np.linalg.det(S[:, :2])))),
                rot_deg=float(np.degrees(np.arctan2(S[1, 0], S[0, 0]))),
                persp_max_px=float(disp.max()), persp_med_px=float(np.median(disp)))


def mask_grid(mask, n=15):
    """About n x n pixel coordinates spread over the True area of a mask."""
    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        return np.zeros((0, 2))
    r = np.linspace(rows.min(), rows.max(), n)
    c = np.linspace(cols.min(), cols.max(), n)
    cc, rr = np.meshgrid(c, r)
    pts = np.column_stack([cc.ravel(), rr.ravel()])
    keep = mask[pts[:, 1].round().astype(int), pts[:, 0].round().astype(int)]
    return pts[keep]
