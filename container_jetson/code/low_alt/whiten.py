"""PCA whitening for retrieval embeddings, one (mu, W) per model and tile level.

PCA is fit on up to SAMPLE_SIZE embeddings drawn with a fixed seed from the level's tile bank (sorted
indices, so the sample is independent of row order), keeping the top N_DIRECTIONS components scaled by
1/sqrt(eigenvalue). Output rows are L2-normalised because consumers (q04_vote_cfog.py `scored()`) use a
plain dot product. Levels with fewer than MIN_TILES_FOR_WHITEN tiles are not fitted (mu/W are None);
the caller falls back to raw embeddings for them.

    mu, W = fit_whiten(tile_embeddings)             # (N, D) any dtype
    projected = apply_whiten(raw_embeddings, mu, W)  # (M, k) float32, unit rows
"""
import numpy as np

N_DIRECTIONS = 1024
SAMPLE_SIZE = 40_000
SEED = 0
MIN_TILES_FOR_WHITEN = 3_000
EPS = 1e-6


def _sample_indices(n, rng):
    """Up to SAMPLE_SIZE sorted indices; sorting makes the sample depend only on n and the seed."""
    if n <= SAMPLE_SIZE:
        return np.arange(n)
    return np.sort(rng.choice(n, SAMPLE_SIZE, replace=False))


def fit_whiten(tile_emb, n_directions=N_DIRECTIONS, seed=SEED):
    """tile_emb: (N, D) raw embeddings. Returns (mu (D,), W (D, k)) float32, k = min(n_directions, D); (None, None) if N < MIN_TILES_FOR_WHITEN."""
    n = tile_emb.shape[0]
    if n < MIN_TILES_FOR_WHITEN:
        return None, None
    rng = np.random.default_rng(seed)
    idx = _sample_indices(n, rng)
    X = np.asarray(tile_emb[idx], dtype=np.float64)
    mu = X.mean(axis=0)
    Xc = X - mu
    cov = (Xc.T @ Xc) / max(len(idx) - 1, 1)
    eigval, eigvec = np.linalg.eigh(cov)        # ascending
    k = min(n_directions, eigvec.shape[1])
    eigval = eigval[-k:][::-1]
    eigvec = eigvec[:, -k:][:, ::-1]
    eigval = np.clip(eigval, 0.0, None)
    scale = 1.0 / np.sqrt(eigval + EPS)
    W = (eigvec * scale[None, :]).astype(np.float32)     # (D, k)
    return mu.astype(np.float32), W


def apply_whiten(emb, mu, W):
    """emb: (M, D) raw embeddings -> (M, k) float32 unit rows. Raises if mu/W is None; callers must fall back to raw."""
    if mu is None or W is None:
        raise ValueError("apply_whiten: no fitted transform for this level (mu/W is None)")
    x = np.asarray(emb, dtype=np.float32) - mu[None, :]
    y = x @ W
    n = np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-12)
    return (y / n).astype(np.float32)


def save_whiten(path, mu, W):
    np.savez(path, mu=mu, W=W)


def load_whiten(path):
    d = np.load(path)
    return d["mu"], d["W"]


def whiten_rows(src, mu, W, chunk=4096):
    """Tile embeddings -> whitened, L2-normalised float32 rows: exactly the start-up loop of locate.Localizer.load (row-wise, so
    chunking changes nothing). Shared by serve and by circle.export_d so both produce the same numbers."""
    out = np.empty((len(src), W.shape[1]), np.float32)
    for i in range(0, len(src), chunk):
        y = (np.asarray(src[i:i + chunk], np.float32) - mu[None, :]) @ W
        y /= np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-12)
        out[i:i + chunk] = y
    return out
