"""M1 experiment: frozen DINOv2 (ViT-B/14, self-supervised, off-the-shelf) + classical VLAD
aggregation, as a drop-in replacement for SamfEmbedder (geoloc/samf_embed.py). SAMF's own code is
untouched; this is a new, separate module. See CAMERA_CALIBRATION_REPORT.md's sibling doc (the M1
plan) for the full writeup -- in short: AnyLoc (Keetha et al.) showed frozen DINOv2 patch features +
VLAD transfer across very different visual domains, including aerial imagery, with ZERO fine-tuning
-- no training step, so no dev-data overfitting risk, unlike every camera-calibration attempt.

Pipeline:
  image (float32 [0, 1] grey, any size) -> replicate to 3ch -> resize to 224x224 (14x14 patches,
  16x16 = 256 patch tokens) -> ImageNet normalise -> DINOv2 forward (frozen) -> patch tokens
  (256, 768) -> VLAD against a fixed codebook (N_CLUSTERS centres, built ONCE from map tiles only,
  never from UAV images or ground truth) -> power-norm + L2-norm -> one (N_CLUSTERS*768,) vector.

The codebook is built by `build_codebook()` below (see eval/dinov2_build_codebook.py for the CLI
that samples real map tiles) and loaded from disk; this module never clusters on the fly.

torch is imported inside functions, matching the project convention (geoloc/__init__.py).
"""
import os

import numpy as np

MODEL_NAME = "dinov2_vitb14"     # ViT-B/14, 86.6M params, frozen, embed_dim 768 (verified by hand)
EMBED_DIM = 768
IMG_SIZE = 224                   # multiple of patch_size=14 -> 16x16 = 256 patch tokens
N_CLUSTERS = 32                  # AnyLoc-style default; not tuned on our data
MEAN = np.array([0.485, 0.456, 0.406], np.float32)   # same ImageNet stats samf_embed.py uses
STD = np.array([0.229, 0.224, 0.225], np.float32)


def dummy_weights():
    """True only for a pipeline smoke test: DINOv2 is built with random weights, no download."""
    return os.environ.get("GEOLOC_DUMMY_WEIGHTS") == "1"


def _load_dinov2(device):
    import torch
    if dummy_weights():
        print(f"WARNING: GEOLOC_DUMMY_WEIGHTS=1 -- DINOv2 has RANDOM weights. "
              "Pipeline smoke test only; every result is meaningless.", flush=True)
        m = torch.hub.load("facebookresearch/dinov2", MODEL_NAME, pretrained=False)
    else:
        m = torch.hub.load("facebookresearch/dinov2", MODEL_NAME)
    return m.eval().to(device)


def _sqdist(X, C):
    """(n, k) squared Euclidean distances via the dot-product expansion -- avoids ever
    materialising an (n, k, d) broadcast array, which for n ~ 6*10^5 patches, k=32, d=768 would be
    ~100+ GiB (the bug this replaced)."""
    X = X.astype(np.float32, copy=False)
    C = C.astype(np.float32, copy=False)
    x2 = (X * X).sum(1, keepdims=True)
    c2 = (C * C).sum(1)[None, :]
    return x2 + c2 - 2.0 * (X @ C.T)


def kmeans_fit(X, k, iters=100, seed=0):
    """Plain Lloyd's-algorithm k-means (no sklearn dependency). X: (n, d) float32. Returns (k, d)
    cluster centres. Used ONCE, offline, to build the VLAD codebook from map-tile patch features."""
    rng = np.random.default_rng(seed)
    X = X.astype(np.float32, copy=False)
    centers = X[rng.choice(len(X), k, replace=False)].copy()
    assign = None
    for _ in range(iters):
        new_assign = _sqdist(X, centers).argmin(1)
        new_centers = centers.copy()
        for i in range(k):
            m = new_assign == i
            if m.any():
                new_centers[i] = X[m].mean(0)
        if assign is not None and np.array_equal(new_assign, assign):
            centers = new_centers
            break
        centers, assign = new_centers, new_assign
    return centers.astype(np.float32)


def vlad_aggregate(patch_tokens, centers):
    """patch_tokens: (n_patches, d). centers: (k, d). Returns one (k*d,) VLAD vector: for each
    patch, accumulate (patch - nearest centre) into that centre's bucket; power-normalise
    (sign(x)*sqrt(|x|), the standard VLAD trick) then L2-normalise."""
    assign = _sqdist(patch_tokens, centers).argmin(1)
    k, d = centers.shape
    vlad = np.zeros((k, d), np.float32)
    for i in range(k):
        m = assign == i
        if m.any():
            vlad[i] = (patch_tokens[m] - centers[i]).sum(0)
    v = vlad.reshape(-1)
    v = np.sign(v) * np.sqrt(np.abs(v) + 1e-12)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def build_codebook(patch_tokens_list, n_clusters=N_CLUSTERS, seed=0):
    """patch_tokens_list: list of (n_patches, d) arrays from a SAMPLE of map tiles (map side only,
    never UAV images, never ground truth). Returns (n_clusters, d) centres."""
    X = np.concatenate(patch_tokens_list, axis=0)
    return kmeans_fit(X, n_clusters, seed=seed)


def patch_tokens_for_images(net, device, greys, batch=32):
    """float32 [0, 1] grey images, any size -> (n, 256, 768) DINOv2 patch tokens. Standalone (no
    codebook needed) so the codebook builder can reuse the exact same preprocessing/forward pass
    that Dinov2VladEmbedder uses at index/query time."""
    import cv2
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(greys), batch):
            chunk = greys[i:i + batch]
            x = np.stack([cv2.resize(np.clip(g, 0, 1).astype(np.float32), (IMG_SIZE, IMG_SIZE),
                                     interpolation=cv2.INTER_AREA) for g in chunk])
            x = np.repeat(x[..., None], 3, -1)
            x = (x - MEAN) / STD
            t = torch.from_numpy(x.transpose(0, 3, 1, 2).astype(np.float32)).to(device)
            feats = net.forward_features(t)["x_norm_patchtokens"]   # (b, 256, 768)
            out.append(feats.float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, (IMG_SIZE // 14) ** 2, EMBED_DIM), np.float32)


class Dinov2VladEmbedder:
    """Drop-in replacement for geoloc.samf_embed.SamfEmbedder: same `dim`, `.queries(greys)`,
    `.tiles01(greys)` interface, so every call site needs only its import line swapped."""

    dim = N_CLUSTERS * EMBED_DIM        # 24576 with the defaults above (vs SAMF's 8192)

    def __init__(self, models_dir=None, device=None, codebook_path=None):
        import torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = _load_dinov2(self.device)
        cb_path = codebook_path or os.environ.get("GEOLOC_DINOV2_CODEBOOK")
        if not cb_path or not os.path.exists(cb_path):
            raise FileNotFoundError(
                "Dinov2VladEmbedder needs a VLAD codebook. Build one first with "
                "eval/dinov2_build_codebook.py, then pass codebook_path= or set "
                "GEOLOC_DINOV2_CODEBOOK=<path to the .npz>.")
        self.centers = np.load(cb_path)["centers"].astype(np.float32)
        assert self.centers.shape == (N_CLUSTERS, EMBED_DIM), self.centers.shape

    def _patch_tokens(self, greys, batch=32):
        return patch_tokens_for_images(self.net, self.device, greys, batch)

    def _run(self, greys):
        tokens = self._patch_tokens(greys)
        return np.stack([vlad_aggregate(t, self.centers) for t in tokens]).astype(np.float32)

    def queries(self, greys):
        """float32 [0, 1] UAV images, any size -> (n, dim). No contrast boost (unlike SAMF) --
        a known simplification for this first pass, not claimed to be optimal."""
        return self._run(greys)

    def tiles01(self, greys):
        """float32 [0, 1] grey satellite tiles -> (n, dim)."""
        return self._run(greys)

    def tiles(self, rgbs):
        """uint8 or grey satellite tiles -> (n, dim). Accepts SAMF's uint8 convention too."""
        greys = [r if r.ndim == 2 else r.mean(-1) for r in rgbs]
        return self._run([g.astype(np.float32) / 255.0 for g in greys])
