# low_alt 1.0.0 (2026-12-04). Ported from p1_pipeline (aquibvishesh @ 4f7a57d) code/geoloc/whiten.py; unchanged apart from this line.
"""PCA whitening for retrieval embeddings -- PCA_ADOPTION_PLAN.md, Step 1.

One (mu, W) per model and per tile level: PCA fit on up to SAMPLE_SIZE tile embeddings
sampled with a fixed seed from that level's own tile bank (sorted indices, so the sample
is reproducible regardless of OS/filesystem row order), kept to the top N_DIRECTIONS
components, each direction scaled by 1/sqrt(eigenvalue) (PCA whitening -- the sample
covariance of the projected training sample is close to the identity). Output rows are
L2-normalised, since every consumer (q04_vote_cfog.py's `scored()`) compares vectors with
a plain dot product. Levels with fewer than MIN_TILES_FOR_WHITEN tiles are not fitted --
callers fall back to the raw embedding for those levels (sat_tiles' ladder leaves L06-L09
under that count on newD1; see PCA_ADOPTION_PLAN.md Step 2/3).

    mu, W = fit_whiten(tile_embeddings)             # tile_embeddings: (N, D) any dtype
    projected = apply_whiten(raw_embeddings, mu, W)  # -> (M, k) float32, unit rows

mu/W are None/None when N is below MIN_TILES_FOR_WHITEN -- the caller decides whether to
keep that level raw (this module never silently whitens on too few tiles).
"""
import numpy as np

N_DIRECTIONS = 1024
SAMPLE_SIZE = 40_000
SEED = 0
MIN_TILES_FOR_WHITEN = 3_000
EPS = 1e-6


def _sample_indices(n, rng):
    """Up to SAMPLE_SIZE indices out of n, sorted -- sorted so the sample depends only on
    n and the seed, never on the order rows happen to be read in."""
    if n <= SAMPLE_SIZE:
        return np.arange(n)
    return np.sort(rng.choice(n, SAMPLE_SIZE, replace=False))


def fit_whiten(tile_emb, n_directions=N_DIRECTIONS, seed=SEED):
    """tile_emb: (N, D) raw tile embeddings (any numeric dtype, as stored in a Lxx.npz).
    Returns (mu, W): mu (D,) float32, W (D, k) float32 with k = min(n_directions, D),
    or (None, None) if N < MIN_TILES_FOR_WHITEN."""
    n = tile_emb.shape[0]
    if n < MIN_TILES_FOR_WHITEN:
        return None, None
    rng = np.random.default_rng(seed)
    idx = _sample_indices(n, rng)
    X = np.asarray(tile_emb[idx], dtype=np.float64)
    mu = X.mean(axis=0)
    Xc = X - mu
    # top-k eigenpairs of the DxD sample covariance (cheap enough even at D=8192 since we
    # need the full symmetric eigendecomposition only once, offline, per level per model --
    # not something any production or scoring path repeats).
    cov = (Xc.T @ Xc) / max(len(idx) - 1, 1)
    eigval, eigvec = np.linalg.eigh(cov)        # ascending order
    k = min(n_directions, eigvec.shape[1])
    eigval = eigval[-k:][::-1]
    eigvec = eigvec[:, -k:][:, ::-1]
    eigval = np.clip(eigval, 0.0, None)
    scale = 1.0 / np.sqrt(eigval + EPS)
    W = (eigvec * scale[None, :]).astype(np.float32)     # (D, k)
    return mu.astype(np.float32), W


def apply_whiten(emb, mu, W):
    """emb: (M, D) raw embeddings (any numeric dtype). Returns (M, k) float32, L2-normalised
    rows. Raises if this level has no fitted transform -- callers must check mu/W is not
    None themselves and use the raw embedding instead (MIN_TILES_FOR_WHITEN levels)."""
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
