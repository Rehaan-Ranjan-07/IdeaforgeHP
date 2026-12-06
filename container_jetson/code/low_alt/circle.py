"""low_alt 2.5.0: per-frame search circle. The tile banks stay on disk; each frame reads only the tiles of its 5 km circle.

Before 2.5.0 serve loaded every level of both of D's tile banks into RAM at start-up and whitened them there (and B's worker put both of
B's indexes, whitened, on the GPU). Now preprocessing writes the same whitened rows once, as flat .npy files, and serve opens them
memory-mapped for one search and closes them after it: a frame brings into memory only the rows inside radius_m + tile/2 of its search
centre, and they are dropped when the search returns. The query side is unchanged: each level's (mu, W) is still loaded and applied to
the query.

Same numbers as the in-RAM path: the rows are made by the same function (whiten.whiten_rows; B: pipeline.locate.Index._whiten), read
back without conversion, and scored by the unchanged _scored / Index._scores arithmetic. Only the machine that whitens changes (the
preprocessing server instead of the Jetson at start-up), which can move the last bits of a float.

    export_d(pre, c, log)       D's banks  -> <pre>/circle/<prefix>_L<k>.npy + d_circle.json      (low_alt.preprocess.run)
    d_levels(pre, c, levels)    serve: per level the .npy path, or None when the export is missing / stale (then the old in-RAM path)
    open_rows(path)             a read-only memmap of one level (opened per search; dropping it unmaps the file)

B's half: third_party/b_backend/circle_index.py (export run by b_index.export_circle in B's interpreter; CircleIndex in B's worker).
Off with GEOLOC_LOW_CIRCLE=0 (serve then loads everything as before).

    python -m low_alt.circle <preprocess>/low_alt     export D's banks for an already preprocessed map
"""
import json
import os
import time

import numpy as np

SUBDIR = "circle"
MANIFEST = "d_circle.json"


def enabled():
    return os.environ.get("GEOLOC_LOW_CIRCLE", "1") != "0"


def _levels(d):
    """(file name, footprint) of each level of a bank, in locate._load_levels order (by footprint)."""
    names = sorted(f for f in os.listdir(d) if f.endswith(".npz"))
    foot = [float(np.load(os.path.join(d, f))["footprint_m"]) for f in names]
    return [(names[j], foot[j]) for j in np.argsort(foot)]


def _banks(c):
    return (("samf", c["whiten"]["prefix_primary"]), ("cfga", c["whiten"]["prefix_second"]))


def _source(pre, bank, prefix, k, name):
    """What a level's export was made from: changes if the tiles or the whitening are rebuilt."""
    t = os.path.join(pre, bank, "tiles", name)
    w = os.path.join(pre, "whiten", f"{prefix}_L{k:02d}.npz")
    return dict(tiles=name, tiles_bytes=os.path.getsize(t), whiten=os.path.basename(w) if os.path.exists(w) else None,
                whiten_bytes=os.path.getsize(w) if os.path.exists(w) else 0)


def export_d(pre, c, log=print):
    """Write D's banks as flat rows, whitened exactly as locate.Localizer.load did at start-up. Resumes (levels already exported from
    the same sources are skipped). Returns seconds."""
    from .whiten import load_whiten, whiten_rows
    t0 = time.time()
    out = os.path.join(pre, SUBDIR)
    os.makedirs(out, exist_ok=True)
    mp = os.path.join(out, MANIFEST)
    old = json.load(open(mp)) if os.path.exists(mp) else {}
    man, nbytes = {}, 0
    for bank, prefix in _banks(c):
        for k, (name, foot) in enumerate(_levels(os.path.join(pre, bank, "tiles"))):
            key = f"{prefix}_L{k:02d}"
            src = _source(pre, bank, prefix, k, name)
            f = os.path.join(out, key + ".npy")
            if old.get(key, {}).get("source") == src and os.path.exists(f):
                man[key] = old[key]
                nbytes += os.path.getsize(f)
                continue
            z = np.load(os.path.join(pre, bank, "tiles", name))
            emb = z["emb"]
            if src["whiten"]:
                mu, W = load_whiten(os.path.join(pre, "whiten", src["whiten"]))
                emb = whiten_rows(emb, mu, W)
            tmp = f + ".tmp.npy"
            np.save(tmp, np.ascontiguousarray(emb))
            os.replace(tmp, f)
            man[key] = dict(source=src, footprint_m=foot, rows=int(emb.shape[0]), dim=int(emb.shape[1]), dtype=str(emb.dtype),
                            whitened=bool(src["whiten"]))
            nbytes += os.path.getsize(f)
            log(f"[low_alt circle] {key}: {emb.shape[0]} tiles x {emb.shape[1]} {emb.dtype}, {'whitened' if src['whiten'] else 'raw'}")
            del z, emb
    with open(mp + ".tmp", "w") as fh:
        json.dump(man, fh, indent=1)
    os.replace(mp + ".tmp", mp)
    log(f"[low_alt circle] D banks exported: {len(man)} levels, {nbytes / 2**30:.2f} GB, {time.time() - t0:.0f} s")
    return time.time() - t0


def d_levels(pre, c, prefix, levels, n_rows):
    """Serve: the export's path for each level of one bank, or None if any level is missing or was made from other tiles/whitening
    (the caller then loads the bank into RAM as before). levels: [(file name, footprint)], n_rows: tiles per level."""
    if not enabled():
        return None
    mp = os.path.join(pre, SUBDIR, MANIFEST)
    if not os.path.exists(mp):
        return None
    man = json.load(open(mp))
    bank = "samf" if prefix == c["whiten"]["prefix_primary"] else "cfga"
    paths = []
    for k, (name, foot) in enumerate(levels):
        key = f"{prefix}_L{k:02d}"
        f = os.path.join(pre, SUBDIR, key + ".npy")
        m = man.get(key)
        if (m is None or not os.path.exists(f) or m["source"] != _source(pre, bank, prefix, k, name) or m["rows"] != n_rows[k]
                or not np.isclose(m["footprint_m"], foot)):
            return None
        paths.append(f)
    return paths


def open_rows(path):
    return np.load(path, mmap_mode="r")


if __name__ == "__main__":
    import sys
    pre = sys.argv[1]
    here = os.path.dirname(os.path.abspath(__file__))
    export_d(pre, json.load(open(os.path.join(here, "constants.json"))))
