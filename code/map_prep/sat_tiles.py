"""Satellite map -> north-up tiles at several ground footprints -> 256 px -> SAMF.

A UAV query covers 320 x (tile m/px) metres of ground: about 160 m at
100 m altitude, about 4.8 km at 3000 m. SAMF compares 256 px images, so a
satellite tile must cover the same ground as the query to look like it.
We cut the map at a ladder of footprints and, at serve time, compare the
query with the level whose footprint is closest to its own.

Each tile goes to 256 px through uav_query.to_samf_px, the same function
the query uses: TAD x2 encoder passes while the result stays >= 256 px,
then area-average pooling to exactly 256. The map is already ~0.28 m/px,
the query's M5 scale, so a tile is as many pixels as the query was after
M5 (1016 m -> ~3630 px) and takes the same passes. The TAD decoder is
never needed here: even the smallest footprint is ~570 px.

Output in <preprocess>/samf_tiles/, one set of arrays per level k:
  L<k>_emb.npy     float16 (N, 8192)  SAMF embedding, zeros where invalid
  L<k>_latlon.npy  float64 (N, 2)     WGS84 lat, lon of the tile centre
  L<k>_valid.npy   bool    (N,)       False: mostly no-data, not embedded
  L<k>_file.npy    int16   (N,)       which map file (index.json "files")
  index.json                          levels, sizes, checkpoints, timings

Deterministic by construction: map files sorted, tiles row-major, fixed
constants (SPEC section 4). GPU arithmetic can still differ in the last
bits between machines; that is not verified.

Limits: rotated rasters are refused; tiles never cross from one map file
to another, so ground near a file seam is covered only at levels whose
tiles fit inside one file.

cv2, torch and rasterio are imported inside functions (retrieval/__init__.py).
"""
import hashlib
import json
import math
import os
import time

import numpy as np

from common import camera, config

OUT_SUBDIR = "samf_tiles"
INDEX = "index.json"

MIN_FOOTPRINT_M = 160.0      # 100 m altitude: 320 px x ~0.5 m/px
MAX_FOOTPRINT_M = 5120.0     # 3000 m altitude: 320 px x ~15 m/px = 4.8 km
LEVEL_RATIO = math.sqrt(2)   # neighbouring levels differ by x1.41 in footprint
STRIDE_FRAC = 0.4            # tile step = 0.4 x the footprint: neighbours overlap 60%
MIN_VALID = 0.5              # skip tiles that are more than half no-data
BATCH = 64                   # tiles per SAMF batch
MAP_EXT = (".tif", ".tiff")


def footprints():
    """The ladder of tile footprints in metres: 160, 226, 320, ... 5120."""
    out, f = [], MIN_FOOTPRINT_M
    while f <= MAX_FOOTPRINT_M * 1.0001:
        out.append(round(f, 3))
        f *= LEVEL_RATIO
    return out


def map_files(map_dir):
    """Every GeoTIFF under the map, sorted (relative paths)."""
    found = []
    for dirpath, dirnames, names in os.walk(map_dir):
        dirnames.sort()
        for name in sorted(names):
            if name.lower().endswith(MAP_EXT):
                found.append(os.path.relpath(os.path.join(dirpath, name), map_dir))
    return sorted(found)


def metres_per_pixel(src):
    """(east, north) metres per pixel of an open rasterio dataset.

    A geographic CRS (degrees) is converted at the raster's centre latitude
    on the scoring sphere (camera.metres_per_degree). A projected CRS is
    taken to be in metres.
    """
    t = src.transform
    if t.b != 0 or t.d != 0:
        raise ValueError(f"{src.name}: rotated raster, not supported")
    if src.crs is not None and src.crs.is_geographic:
        lat = (t * (src.width / 2, src.height / 2))[1]
        north, east = camera.metres_per_degree(lat)
        return abs(t.a) * east, abs(t.e) * north
    return abs(t.a), abs(t.e)


def grid(width, height, n_x, n_y, step_x, step_y):
    """Top-left pixel of every tile that fits inside the raster, row-major."""
    return [(r, c) for r in range(0, height - n_y + 1, step_y)
            for c in range(0, width - n_x + 1, step_x)]


def centres_latlon(src, origins, n_x, n_y):
    """WGS84 (lat, lon) of each tile's centre."""
    if not origins:
        return np.zeros((0, 2))
    t = src.transform
    xs, ys = zip(*[t * (c + n_x / 2, r + n_y / 2) for r, c in origins])
    if src.crs is not None and not src.crs.is_geographic:
        from rasterio.warp import transform
        xs, ys = transform(src.crs, "EPSG:4326", list(xs), list(ys))
    return np.stack([np.asarray(ys, np.float64), np.asarray(xs, np.float64)], axis=1)


def tile_to_samf_px(win, nodata, tad):
    """One map window (uint16) -> (256 x 256 float32 [0, 1], valid_frac).

    Returns (None, valid_frac) for a mostly no-data tile.
    """
    from uav_prep import uav_query
    valid = win != nodata if nodata is not None else win > 0
    frac = float(valid.mean())
    if frac < MIN_VALID:
        return None, frac
    out, _, _ = uav_query.to_samf_px(win, valid, tad)
    return out, frac


def _sha16(path):
    """First 16 hex digits of the file's sha256, or None when the file does not exist (the TAD checkpoint is optional:
    without it the tiles are area-average pooled, see uav_query.load_tad)."""
    if not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def build(map_dir=None, out_dir=None, models_dir=None, log=None):
    """Tile, resize and embed the whole map. Returns the index dict."""
    import rasterio
    from rasterio.windows import Window

    from uav_prep import uav_query
    from retrieval.samf_embed import CKPT_NAME, SamfEmbedder

    map_dir = map_dir or config.MAP
    models_dir = models_dir or config.MODELS
    out = os.path.join(out_dir or config.PREPROCESS, OUT_SUBDIR)
    os.makedirs(out, exist_ok=True)
    log = log or (lambda msg: None)

    files = map_files(map_dir)
    if not files:
        raise FileNotFoundError(f"no GeoTIFF under {map_dir}")
    tad = uav_query.load_tad(models_dir)
    samf = SamfEmbedder(models_dir)

    index = dict(
        files=files, footprints_m=footprints(), stride_frac=STRIDE_FRAC, min_valid=MIN_VALID,
        samf_px=uav_query.SAMF_PX, dim=SamfEmbedder.dim,
        resize=("TAD x2 encoder while >= 256, then INTER_AREA" if tad is not None else "INTER_AREA (area-average pooling), no TAD"),
        tad_ckpt=_sha16(os.path.join(models_dir, uav_query.TAD_CKPT_NAME)),
        samf_ckpt=_sha16(os.path.join(models_dir, CKPT_NAME)), levels=[],
    )
    srcs = [rasterio.open(os.path.join(map_dir, f)) for f in files]
    try:
        for k, foot in enumerate(index["footprints_m"]):
            t0 = time.time()
            plan = []                      # (file index, src, origins, n_x, n_y)
            for fi, src in enumerate(srcs):
                mx, my = metres_per_pixel(src)
                n_x, n_y = max(1, round(foot / mx)), max(1, round(foot / my))
                step_x = max(1, round(foot * STRIDE_FRAC / mx))
                step_y = max(1, round(foot * STRIDE_FRAC / my))
                plan.append((fi, src, grid(src.width, src.height, n_x, n_y, step_x, step_y), n_x, n_y))
            total = sum(len(p[2]) for p in plan)
            name = f"L{k:02d}"
            emb_path = os.path.join(out, f"{name}_emb.npy")
            if total:                      # written in place: the finest level is several GB
                emb = np.lib.format.open_memmap(emb_path, mode="w+", dtype=np.float16,
                                                shape=(total, SamfEmbedder.dim))
            else:                          # map smaller than one tile at this level
                emb = np.zeros((0, SamfEmbedder.dim), np.float16)
                np.save(emb_path, emb)
            latlon, valid, file_ix = [], np.zeros(total, bool), np.zeros(total, np.int16)

            i, pending = 0, []            # pending: (row in emb, 256 px tile)

            def flush():
                if pending:
                    e = samf.tiles01([q for _, q in pending])
                    for (row, _), v in zip(pending, e):
                        emb[row] = v.astype(np.float16)
                    pending.clear()

            for fi, src, origins, n_x, n_y in plan:
                latlon.append(centres_latlon(src, origins, n_x, n_y))
                nodata = src.nodata
                for r, c in origins:
                    win = src.read(1, window=Window(c, r, n_x, n_y))
                    q, _ = tile_to_samf_px(win, nodata, tad)
                    file_ix[i] = fi
                    if q is not None:
                        valid[i] = True
                        pending.append((i, q))
                        if len(pending) >= BATCH:
                            flush()
                    i += 1
            flush()
            if total:
                emb.flush()
            del emb
            np.save(os.path.join(out, f"{name}_latlon.npy"),
                    np.concatenate(latlon) if latlon else np.zeros((0, 2)))
            np.save(os.path.join(out, f"{name}_valid.npy"), valid)
            np.save(os.path.join(out, f"{name}_file.npy"), file_ix)
            level = dict(name=name, footprint_m=foot, stride_m=round(foot * STRIDE_FRAC, 3),
                         tiles=total, valid=int(valid.sum()),
                         tile_px=[[p[3], p[4]] for p in plan], seconds=round(time.time() - t0, 1))
            index["levels"].append(level)
            log(f"{name} footprint {foot:.0f} m: {level['valid']}/{total} tiles embedded "
                f"in {level['seconds']:.0f} s")
    finally:
        for s in srcs:
            s.close()

    with open(os.path.join(out, INDEX), "w", encoding="utf-8") as fh:
        json.dump({k: v for k, v in index.items()}, fh, indent=1, sort_keys=True)
        fh.write("\n")
    return index


def load(preprocess_dir=None):
    """For serve: the index and every level's arrays, memory-mapped
    read-only (/data/preprocess is read-only during serve)."""
    d = os.path.join(preprocess_dir or config.PREPROCESS, OUT_SUBDIR)
    with open(os.path.join(d, INDEX), encoding="utf-8") as fh:
        index = json.load(fh)
    for lv in index["levels"]:
        for part in ("emb", "latlon", "valid", "file"):
            lv[part] = np.load(os.path.join(d, f"{lv['name']}_{part}.npy"), mmap_mode="r")
    return index


def pick_level(index, footprint_m):
    """The level whose footprint is closest to the query's, on a log scale."""
    return min(index["levels"], key=lambda lv: abs(math.log(lv["footprint_m"] / footprint_m)))
