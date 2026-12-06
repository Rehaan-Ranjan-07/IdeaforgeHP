"""low_alt 2.5.0: B's tile indexes as flat whitened rows, read per frame inside the search circle. B's interpreter only.

    python circle_index.py <cfg_B.json>           export (b_index.export_circle, at map preprocessing; cwd samf_cfog)
    make_index(d, pc)                             the worker's index: CircleIndex when a current export exists, else Index as before

Each index is built exactly as the worker builds it (pipeline.locate.Index with the worker's PipeConfig: loads the raw index, whitens it
with the cached whiten_d1024.npz), then per size the whitened fp16 rows the worker would hold on the GPU are written to
<index>/circle/E<size>.npy, the tile centres to X<size>.npy, each size's (mu, W) to whiten.npz, and circle.json last.
Like pipeline.export_whitened, but flat .npy (memory-mappable) instead of .npz.
"""
import json
import os
import sys
import time
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))
BROOT = os.path.join(HERE, "samf_cfog")
sys.path.insert(0, BROOT)
sys.path.insert(0, os.path.join(HERE, "stubs"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from pipeline.locate import Index  # noqa: E402

SUBDIR = "circle"


def source(d, pc):
    """What the export is made from (the worker re-checks it): the index manifest and the whitening cache."""
    w = os.path.join(d, f"whiten_d{int(pc.whiten_dim)}.npz")
    return dict(manifest_bytes=os.path.getsize(os.path.join(d, "manifest.json")), whiten_bytes=os.path.getsize(w) if os.path.exists(w) else 0)


class CircleIndex(Index):
    """The index main() wrote (the whitened fp16 rows the worker would otherwise hold on the GPU). Nothing is loaded at start-up but
    tile centres and each size's (mu, W); every search maps its size's rows, copies only the circle's rows to the GPU and drops them
    after the matmul. project / score_all / search are Index's, unchanged."""

    def __init__(self, d, pc):
        cd = os.path.join(d, SUBDIR)
        j = json.load(open(os.path.join(cd, "circle.json")))
        self.dir, self.pc, self.man, self.step_frac = d, pc, j["manifest"], j["step"]
        self.dev = "cuda" if torch.cuda.is_available() else None
        dev = self.dev or "cpu"
        wz = np.load(os.path.join(cd, "whiten.npz"))
        self.levels, self.wt = {}, {}
        for L in j["sizes"]:
            self.levels[float(L)] = (os.path.join(cd, f"E{L:g}.npy"), np.load(os.path.join(cd, f"X{L:g}.npy")))
            if f"mu_{L:g}" in wz:
                self.wt[float(L)] = (torch.from_numpy(wz[f"mu_{L:g}"]).to(dev), torch.from_numpy(wz[f"W_{L:g}"]).to(dev))

    def _scores(self, emb, sel, qembs):
        rows = np.ascontiguousarray(np.load(emb, mmap_mode="r")[sel])          # this frame's circle only; unmapped on return
        q = np.asarray(qembs, np.float32)
        if self.dev:
            qt = torch.from_numpy(q).to(self.dev, torch.float16)
            return (torch.from_numpy(rows).to(self.dev) @ qt.T).float().max(1).values.cpu().numpy()   # = Index._scores
        return (rows.astype(np.float32) @ q.T).max(1)


def make_index(d, pc):
    cj = os.path.join(d, SUBDIR, "circle.json")
    if os.environ.get("GEOLOC_LOW_CIRCLE", "1") != "0" and os.path.exists(cj):
        if json.load(open(cj)).get("source") == source(d, pc):
            print(f"[b_worker] {d}: per-frame circle reads", flush=True)
            return CircleIndex(d, pc)
        print(f"[b_worker] {d}: circle export is stale (index or whitening rebuilt), loading the whole index", flush=True)
    return Index(d, pc)


def main(cfg_path):
    from pipeline.embedders import INPUT_PX
    from pipeline.settings import PipeConfig
    pc = PipeConfig.load(cfg_path)
    idirs = dict(d1=pc.index_dir, configa=pc.index_configa)
    for nm in pc.retrieval_models:
        d = idirs[nm]
        out = os.path.join(d, SUBDIR)
        os.makedirs(out, exist_ok=True)
        if os.path.exists(os.path.join(out, "circle.json")):
            os.remove(os.path.join(out, "circle.json"))     # written last: its presence means a complete export
        t0 = time.time()
        idx = Index(d, replace(pc, embedder=nm, input_px=INPUT_PX[nm], index_dir=d))     # = worker.build without an export
        mw, n_all, dim = {}, 0, 0
        for L, (emb, xy) in sorted(idx.levels.items()):
            e = emb.cpu().numpy() if hasattr(emb, "cpu") else np.asarray(emb)
            np.save(os.path.join(out, f"E{L:g}.npy"), np.ascontiguousarray(e))
            np.save(os.path.join(out, f"X{L:g}.npy"), np.asarray(xy))
            if L in idx.wt:
                mu, W = idx.wt[L]
                mw[f"mu_{L:g}"] = mu.cpu().numpy()
                mw[f"W_{L:g}"] = W.cpu().numpy()
            n_all, dim = n_all + len(xy), max(dim, int(e.shape[1]))    # small sizes whiten to fewer dims (n_tiles - 1)
        np.savez(os.path.join(out, "whiten.npz"), **mw)
        with open(os.path.join(out, "circle.json"), "w") as fh:
            json.dump(dict(sizes=sorted(idx.levels), step=idx.step_frac, dim=dim, manifest=idx.man, source=source(d, pc)), fh, indent=1)
        print(f"[circle_index] {nm}: {n_all} tiles, {len(idx.levels)} sizes, up to {dim}-d -> {out} in {time.time() - t0:.0f} s", flush=True)
        del idx
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1])
