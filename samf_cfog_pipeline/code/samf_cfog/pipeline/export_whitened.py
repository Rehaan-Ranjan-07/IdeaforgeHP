"""Export a READY-TO-RUN whitened index: do the heavy part once (on Colab), ship the result to the Jetson.

The raw index (8192-d SAMF-D1 embeddings per tile) is loaded, each tile size is whitened with the PCA learned from the
map's own tiles (pipeline.locate.Index._whiten, the same code the pipeline runs on load), and the whitened
1024-d fp16 embeddings are saved with each size's mean and projection. pipeline.locate.Index loads such a folder
directly (it contains whitened.json): ~1 GB for the 489k-tile desert index instead of ~8 GB raw, and nothing to learn.

    python -m pipeline.export_whitened --index-dir <raw index> --out <whitened index> [--config cfg.json]

Run it where the raw index fits on the GPU (Colab T4). The pipeline then runs with  index_dir = <whitened index>.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .locate import Index
from .settings import PipeConfig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index-dir", required=True, help="raw index folder (manifest.json, L<size>.npz ...)")
    ap.add_argument("--out", required=True, help="folder to write the whitened index to")
    ap.add_argument("--config", help="PipeConfig JSON (whiten_dim, whiten_sample, whiten_cache)")
    a = ap.parse_args()
    pc = PipeConfig.load(a.config, index_dir=a.index_dir)
    if not pc.whiten_dim:
        raise SystemExit("whiten_dim is 0: nothing to export")
    idx = Index(a.index_dir, pc)                      # loads the raw index and whitens it (learns / reads the cache)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mw, n_all = {}, 0
    for L, (emb, xy) in sorted(idx.levels.items()):
        e = emb.cpu().numpy() if hasattr(emb, "cpu") else np.asarray(emb)
        np.savez(out / f"W{L:g}.npz", emb=e.astype(np.float16), xy=np.asarray(xy, np.float64))
        mu, W = idx.wt[L]
        mw[f"mu_{L:g}"] = mu.cpu().numpy().astype(np.float32)
        mw[f"W_{L:g}"] = W.cpu().numpy().astype(np.float32)
        n_all += len(xy)
        print(f"  size {L:g} m: {len(xy)} tiles, {e.shape[1]}-d", flush=True)
    np.savez(out / "whiten.npz", **mw)
    dim = int(next(iter(idx.levels.values()))[0].shape[1])
    (out / "whitened.json").write_text(json.dumps(dict(sizes=sorted(idx.levels), step=idx.step_frac, dim=dim,
                                                       manifest=idx.man), indent=1))
    tot = sum(f.stat().st_size for f in out.glob("*.npz"))
    print(f"exported {n_all} tiles to {out}: {tot / 1e9:.2f} GB on disk", flush=True)


if __name__ == "__main__":
    main()
