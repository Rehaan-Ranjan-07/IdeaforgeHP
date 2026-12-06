"""Turn one UAV image into the 256 x 256 query that SAMF embeds.

Steps (all but the last two from third_party/uav_pipeline, branch pre-processing-UAV-image-pipeline):

  M1  lens model for nadir.py, fitted from this row's cam_* columns
  M2  yaw/pitch/roll -> tilt and tilt direction
  M3  nadir.py: undistort, rotate to look straight down, 320 x 320 crop centred on what the frame's
      centre saw (black where the camera saw nothing, kept)
  M4  offset from that centre back to the drone, in metres
  M5  rescale.py: to the map's 0.28 m/px with TAD x2 decoder passes, then INTER_AREA to the exact size
  --  TAD x2 encoder passes while the result stays >= 256 px, then area pooling to 256
  --  SAMF embedding (samf_embed.py)

Depends only on this image, its metadata row and the pipeline's own folders (SPEC section 6). Scratch files go
under config.SCRATCH (/tmp), the only writable path during serve.

cv2 and torch are imported inside functions (see low_alt/__init__.py).
"""
import json
import os
import shutil
import sys
import tempfile
import time
import types

import numpy as np

from . import config

HERE = os.path.dirname(os.path.abspath(__file__))
PIPE = os.path.join(HERE, "third_party", "uav_pipeline")
TAD_MODEL_PY = os.path.join(PIPE, "components", "tad_upsampler", "model.py")
TAD_CKPT_NAME = "tad_x2_epoch13.pth"

TARGET_GSD_M = 0.28      # The map's m/px (SPEC section 1, tentative).
SAMF_PX = 256
TAD_TILE = 512           # Input pixels per TAD tile; bounds memory use at any image size.
TAD_MARGIN = 32          # Overlap per side, larger than the network's receptive radius.

THERMAL_CLAHE = os.environ.get("GEOLOC_THERMAL_CLAHE") == "1"   # Off by default.

_mods = {}


def pipeline():
    """Return the vendored M1-M5 modules, imported on first use."""
    if not _mods:
        p = os.path.join(PIPE, "pipeline")
        if p not in sys.path:
            sys.path.insert(0, p)
        from m1_calibration import calib_from_csv
        from m2_tilt import tilt
        from m3_nadir import nadir_runner
        from m4_offset import offset
        from m5_rescale import rescale
        rescale.tad_pass = lambda tad, y: _tad_tiled(tad, y, up=True)   # See VENDORED.md.
        _mods.update(calib=calib_from_csv, tilt=tilt, nadir=nadir_runner, offset=offset, rescale=rescale)
    return types.SimpleNamespace(**_mods)


def load_tad(models_dir=None, device=None):
    """Load the TAD x2 model and its checkpoint under its own module name (SAMF's package is also called `model`).

    Returns None with GEOLOC_TAD=off."""
    if os.environ.get("GEOLOC_TAD") == "off":
        print("NOTE: GEOLOC_TAD=off -- no TAD model; images are area-average pooled straight to "
              f"{SAMF_PX} px instead of TAD x2 encoder passes.", file=sys.stderr, flush=True)
        return None
    import importlib.util
    import torch
    spec = importlib.util.spec_from_file_location("uav_tad_model", TAD_MODEL_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from .samf_embed import dummy_weights, numpy_core_alias
    path = os.path.join(models_dir or config.MODELS, TAD_CKPT_NAME)
    if dummy_weights():
        print(f"WARNING: GEOLOC_DUMMY_WEIGHTS=1 -- TAD has RANDOM weights, {path} not read. "
              "Pipeline smoke test only; every result is meaningless.", file=sys.stderr, flush=True)
        ck = {"args": {}, "model": None}
    else:
        numpy_core_alias()
        ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck.get("args", {})
    net = mod.TAD(scale=a.get("scale", 2), in_channels=1, n_feats=a.get("n_feats", 64),
                  guide_skip=bool(a.get("guide_skip", 0)))
    if ck["model"] is not None:
        net.load_state_dict(ck["model"])
    torch.set_grad_enabled(False)
    return net.eval().to(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def _tad_tiled(tad, y, up):
    """Run one TAD x2 pass, decoder (up) or encoder (down), in overlapping tiles.

    y: float32 [0, 1], 2-D. The encoder needs even sides, so an odd last row or column is dropped.
    """
    import torch
    dev = next(tad.parameters()).device
    fn = tad.upscale if up else tad.downscale
    h, w = y.shape
    if not up:
        h, w = h - h % 2, w - w % 2
    num, den = (2, 1) if up else (1, 2)
    out = np.empty((h * num // den, w * num // den), np.float32)
    for y0 in range(0, h, TAD_TILE):
        for x0 in range(0, w, TAD_TILE):
            y1, x1 = min(h, y0 + TAD_TILE), min(w, x0 + TAD_TILE)
            ys, xs = max(0, y0 - TAD_MARGIN), max(0, x0 - TAD_MARGIN)
            ye, xe = min(h, y1 + TAD_MARGIN), min(w, x1 + TAD_MARGIN)
            t = torch.from_numpy(np.ascontiguousarray(y[ys:ye, xs:xe], np.float32))[None, None].to(dev)
            o = fn(t)[0, 0].clamp(0, 1).float().cpu().numpy()
            oy, ox = (y0 - ys) * num // den, (x0 - xs) * num // den
            dh, dw = (y1 - y0) * num // den, (x1 - x0) * num // den
            out[y0 * num // den:y1 * num // den, x0 * num // den:x1 * num // den] = o[oy:oy + dh, ox:ox + dw]
    return out


def stretch(img, valid):
    """Map 16-bit values to [0, 1] over the 1st-99th percentile of valid pixels; fill no-data with the mean (as rescale.py
    does before TAD)."""
    x = img.astype(np.float32)
    lo, hi = np.percentile(x[valid], (1, 99))
    y = np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)
    y[~valid] = float(y[valid].mean())
    return y


def clahe01(y, clip=2.0, tiles=8):
    """Apply CLAHE to a float32 [0, 1] image at 16-bit precision; used for embedder input only, never for CFOG or vote crops."""
    import cv2
    u16 = np.clip(np.round(y * 65535), 0, 65535).astype(np.uint16)
    out = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(u16)
    return (out.astype(np.float32) / 65535.0)


def to_samf_px(img, mask, tad):
    """Resize a 0.28 m/px image to SAMF_PX x SAMF_PX float32 [0, 1], no-data = 0.

    TAD works only in exact x2 steps: encoder passes while the next result stays >= SAMF_PX (1608 -> 804 -> 402),
    decoder passes while smaller than SAMF_PX, then INTER_AREA to exactly SAMF_PX (which only ever shrinks).
    tad=None (GEOLOC_TAD=off): INTER_AREA straight to SAMF_PX.
    """
    import cv2
    y = stretch(img, mask)
    if THERMAL_CLAHE:
        y = clahe01(y)
    down = up = 0
    while tad is not None and min(y.shape) // 2 >= SAMF_PX:
        y = _tad_tiled(tad, y, up=False)
        down += 1
    while tad is not None and min(y.shape) < SAMF_PX:
        y = _tad_tiled(tad, y, up=True)
        up += 1
    side = y.shape[0]
    out = cv2.resize(y, (SAMF_PX, SAMF_PX), interpolation=cv2.INTER_AREA)
    m = cv2.resize(mask.astype(np.float32), (SAMF_PX, SAMF_PX), interpolation=cv2.INTER_AREA) >= 0.5
    out[~m] = 0
    return out, m, dict(tad_down=down, tad_up=up, pre_pool_px=side)


def inverted(q, mask):
    """Return 1 - q on valid pixels; no-data stays 0. Thermal brightness encodes temperature and the map's encodes
    reflectance, so retrieval scores a tile with both polarities and keeps the better score."""
    return np.where(mask, 1.0 - q, 0.0).astype(np.float32)


def make_query(image_path, meta, tad, scratch=None, keep=None):
    """Run M1-M5 and the 256 px step on one image.

    meta: parsed row (io.parse_row); *_gtruth is never read. keep: optional dict filled with intermediate results.

    Returns `query` (256 x 256 float32 [0, 1]), `valid`, `offset_n_m`/`offset_e_m` (image centre minus
    drone, metres; subtract from a matched centre to get the UAV), `img_up_bearing_deg`, `footprint_m`,
    plus sizes and timings.
    """
    P = pipeline()
    t0 = time.perf_counter()
    tmp = tempfile.mkdtemp(prefix="uavq_", dir=scratch or config.SCRATCH)
    try:
        # M1: lens model from this row's intrinsics.
        calib, _ = P.calib.calib_from_row(meta)
        calib_path = os.path.join(tmp, "calib.json")
        with open(calib_path, "w") as fh:
            json.dump(calib, fh)
        # M2: tilt and tilt direction from the attitude.
        R_nc = P.tilt.cam_to_ned(float(meta["yaw"]), float(meta["pitch"]), float(meta["roll"]))
        tilt, tilt_dir, n_c = P.tilt.tilt_from_attitude(R_nc)
        # M3: nadir.py ortho tile.
        ns = P.nadir.run_nadir(image_path, os.path.join(tmp, "tile.png"), calib_path, tilt, tilt_dir)
        t_nadir = time.perf_counter()
        # M4: offset from the tile centre to the drone.
        g = P.offset.TileGeometry(ns, R_nc, n_c, float(meta["alt"]))
        if g.axis_err_deg > 0.01:
            raise RuntimeError(f"nadir.py rotation misses straight down by {g.axis_err_deg:.3f} deg")
        off_n, off_e, bearing = g.centre_offset()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    tile, valid = ns["tile"], ns["valid"]
    if valid.mean() < 0.05:
        raise RuntimeError(f"nadir tile is {valid.mean():.0%} valid")
    # M5: rescale to TARGET_GSD_M.
    img, mask, up_passes = P.rescale.rescale(tile, valid, g.gsd / TARGET_GSD_M, "tad", tad)
    t_m5 = time.perf_counter()
    q, qmask, info = to_samf_px(img, mask, tad)
    t_q = time.perf_counter()

    if keep is not None:
        keep.update(tile=tile, valid=valid, m5=img, m5_mask=mask)
    return dict(
        query=q, valid=qmask,
        offset_n_m=off_n, offset_e_m=off_e, img_up_bearing_deg=bearing,
        footprint_m=g.size * g.gsd, tilt_deg=tilt, tile_gsd_m=g.gsd, valid_frac=float(valid.mean()),
        m5_px=img.shape[0], m5_tad_passes=up_passes, **info,
        seconds=dict(nadir=t_nadir - t0, m5=t_m5 - t_nadir, to_256=t_q - t_m5),
    )


def main(argv=None):
    """Debug run on a folder of images: write each stage's image and the embedding.

        cd code && python3 -m low_alt.uav_query --images <dir> --meta <metadata.csv> --out <dir>
    """
    import argparse
    import csv

    import cv2

    from . import io
    from .samf_embed import SamfEmbedder

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--images", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default=os.path.join(HERE, "..", "..", "models", "low_alt"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-embed", action="store_true")
    a = ap.parse_args(argv)

    os.makedirs(a.out, exist_ok=True)
    tad = load_tad(a.models)
    samf = None if a.no_embed else SamfEmbedder(a.models)
    with open(a.meta, newline="") as fh:
        lines = fh.read().splitlines()
    header = io.parse_header(lines[0])
    rows = [io.parse_row(header, ln) for ln in lines[1:] if ln.strip()]
    if a.limit:
        rows = rows[:a.limit]

    def u8(x, m):
        v = x[m] if m.any() else x
        lo, hi = np.percentile(v, (1, 99))
        return np.clip((x - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8) * m

    summary = []
    for meta in rows:
        stem = os.path.splitext(meta["filename"])[0]
        keep = {}
        r = make_query(io.image_path(a.images, meta["filename"]), meta, tad, scratch=a.out, keep=keep)
        cv2.imwrite(os.path.join(a.out, f"{stem}_1_nadir.png"), u8(keep["tile"].astype(np.float32), keep["valid"]))
        cv2.imwrite(os.path.join(a.out, f"{stem}_2_m5.png"), u8(keep["m5"], keep["m5_mask"]))
        cv2.imwrite(os.path.join(a.out, f"{stem}_3_query256.png"), (r["query"] * 255 + 0.5).astype(np.uint8))
        rec = {k: v for k, v in r.items() if k not in ("query", "valid")}
        if samf is not None:
            t = time.perf_counter()
            e = samf.queries([r["query"]])[0]
            rec["seconds"]["samf"] = time.perf_counter() - t
            rec["embedding_norm"] = float(np.linalg.norm(e))
            np.save(os.path.join(a.out, f"{stem}_embedding.npy"), e)
        rec.update(filename=meta["filename"], alt=meta["alt"])
        summary.append(rec)
        print(json.dumps(rec, default=float), flush=True)
    with open(os.path.join(a.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
