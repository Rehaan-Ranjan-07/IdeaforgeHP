"""Map preprocessing for the low_alt_blocks pipeline: the two whitened tile indexes its Locator searches. Run by code/preprocess.

    python -m pipelines.low_alt_blocks.prep_index                 (from code/, no arguments)

The research branch's own steps (scripts/final_pipeline.py `index --whole`, `whiten`, then pipeline/export_whitened.py), on the WHOLE map
instead of circles around known start positions (the test frames do not exist at preprocessing time). For each retrieval model (D1,
Config A), each step in its own process so the GPU memory of one is freed before the next:

  maps    once, before the models: per map file a VRT in low_alt_blocks/maps/ with average overviews 1/2 ... 1/64 beside it (.vrt.ovr,
          DEFLATE, lossless), and maps.json listing them in map order. The research runs had these overviews INSIDE each map GeoTIFF
          (its prep/overviews.py); /data/map is read-only here, so they live beside a VRT instead (GDAL reads are pixel-identical, checked
          on a map crop at 2000 / 600 / 252 / 64 px and on a window). Both the index build and serve read the map through these VRTs:
          without overviews every area-averaged read pulls the full 0.28 m pixels (the research measured normal reads ~76x slower).
  build   every map tile of 160 / 226 / 320 / 453 / 640 m (step 0.4 x size, > 50 % no-data dropped) embedded at the model's input size
          -> low_alt_blocks/raw_<model>/                                                 (samf_cfog/pipeline/build_index.py)
  whiten  per size: mean + top whiten_dim PCA directions from a random 40,000 of that model's own map tiles, cached in the raw index
          as whiten_d1024.npz                                                            (samf_cfog/pipeline/locate.Index)
  export  the whitened 1024-d fp16 tile embeddings + each size's mean and projection (read back from that cache, so they are exactly the
          values the in-memory path uses) -> low_alt_blocks/index_<model>/  = what serve loads, in the format of the branch's
          pipeline/export_whitened.py (W<size>.npz, whiten.npz, whitened.json)

whiten and export load ONE tile size at a time (locate.Index over a view of the raw index that holds only that size's files), where the
branch loaded every size at once: each size is whitened on its own (its own mean, its own seeded sample), so the result is the same, and
the peak memory is one size's raw embeddings instead of all of them (a whole map's raw D1 index does not fit in the Orin's 16 GB).

Then the raw index is removed (constants.json preprocess.keep_raw = false): serve never reads it and it is ~8x the whitened size.
Nothing uses a frame or truth. A re-run resumes: build skips sizes already covered, a cached whitening is not learned again, and a model
whose whitened index is complete (whitened.json) is skipped.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

CODE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if CODE not in sys.path:
    sys.path.insert(0, CODE)

from common import config                                   # noqa: E402
from common import serve_support as S                       # noqa: E402
from pipelines.low_alt_blocks import serve                  # noqa: E402

MODULE = "pipelines.low_alt_blocks.prep_index"


def _write_durably(path, text):
    """Write, flush and fsync: a power cut (the Orin NX resets under sustained GPU load) must not leave an empty marker or list behind."""
    with open(path, "w") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())


class _PacedEmbedder:
    """The embedder with the GPU paced: after each batch of tiles (which ends with a copy to the CPU, so the GPU work is finished) it
    sleeps so that the GPU works `duty` of the wall time, one GPU batch at a time. The same idea as pipelines/high_alt/ppt/pace.py (#82): on the Orin NX in 15 W
    mode sustained GPU load resets the board. Only time changes, never an embedding. duty 1.0 = no pacing."""

    def __init__(self, emb, duty):
        self._emb, self._duty = emb, float(duty)

    def __getattr__(self, name):
        return getattr(self._emb, name)

    def tiles(self, greys):
        # one GPU batch (pc.batch tiles) at a time, a rest after each: the embedder cuts its input into the same batches itself, so the
        # embeddings are identical; a chunk of several batches back to back still reset the board at duty 0.5
        import time
        import numpy as np
        if self._duty >= 1.0:
            return self._emb.tiles(greys)
        b, out = self._emb.cfg.batch, []
        for i in range(0, len(greys), b):
            t = time.perf_counter()
            out.append(self._emb.tiles(greys[i:i + b]))
            time.sleep((time.perf_counter() - t) * (1.0 - self._duty) / self._duty)
        return np.concatenate(out) if out else self._emb.tiles(greys)


def _vrt(src, path):
    """A one-band VRT over map file `src` (same size, grid, CRS and no-data): GDAL keeps its overviews in path + '.ovr'."""
    import rasterio
    from xml.sax.saxutils import escape
    with rasterio.open(src) as s:
        if s.count != 1:
            raise SystemExit(f"{src}: {s.count} bands, the map is expected to be one grey band")
        W, H, T, dt = s.width, s.height, s.transform, s.dtypes[0]
        crs, nd = s.crs.to_wkt(), s.nodata
    gdal_type = {"uint8": "Byte", "uint16": "UInt16", "int16": "Int16", "uint32": "UInt32", "int32": "Int32", "float32": "Float32",
                 "float64": "Float64"}[dt]
    nodata = "" if nd is None else f"<NoDataValue>{nd:g}</NoDataValue>"
    with open(path, "w") as fh:
        fh.write(f'<VRTDataset rasterXSize="{W}" rasterYSize="{H}">\n  <SRS>{escape(crs)}</SRS>\n'
                 f"  <GeoTransform>{T.c!r}, {T.a!r}, {T.b!r}, {T.f!r}, {T.d!r}, {T.e!r}</GeoTransform>\n"
                 f'  <VRTRasterBand dataType="{gdal_type}" band="1">{nodata}\n'
                 f'    <SimpleSource><SourceFilename relativeToVRT="0">{escape(src)}</SourceFilename><SourceBand>1</SourceBand>'
                 f'<SrcRect xOff="0" yOff="0" xSize="{W}" ySize="{H}"/><DstRect xOff="0" yOff="0" xSize="{W}" ySize="{H}"/></SimpleSource>\n'
                 "  </VRTRasterBand>\n</VRTDataset>\n")


def maps_step(c, maps):
    """VRT + average overviews per map file, in map order -> the list of VRT paths (also written to maps.json). Resumes per file."""
    import time
    import rasterio
    from rasterio.enums import Resampling
    p = c["preprocess"]
    out = os.path.join(config.PREPROCESS, p["maps_dir"])
    os.makedirs(out, exist_ok=True)
    vrts = []
    for i, src in enumerate(maps):
        # build_index names a map by its folder (scene_id: .../<scene>/BAND.tif -> <scene>): one folder per map file
        folder = os.path.join(out, f"{i:02d}_{os.path.basename(os.path.dirname(src))}")
        os.makedirs(folder, exist_ok=True)
        vrt = os.path.join(folder, "BAND.vrt")
        done = vrt + ".done"
        if not os.path.exists(done):
            t = time.time()
            for f in (vrt, vrt + ".ovr"):
                if os.path.exists(f):
                    os.remove(f)
            _vrt(src, vrt)
            with rasterio.Env(GDAL_NUM_THREADS="ALL_CPUS", COMPRESS_OVERVIEW="DEFLATE", PREDICTOR_OVERVIEW="2"):
                with rasterio.open(vrt, "r+") as d:
                    d.build_overviews(p["overviews"], Resampling.average)
            _write_durably(done, "")
            print(f"{os.path.basename(vrt)}: overviews {p['overviews']} in {time.time() - t:.0f} s", file=sys.stderr, flush=True)
        vrts.append(vrt)
    _write_durably(os.path.join(config.PREPROCESS, p["maps_json"]),
                   json.dumps(dict(maps=vrts, sources=list(maps), overviews=p["overviews"]), indent=1))
    return vrts


def model_cfg(c, model):
    """The per-model config of the RAW index (the research branch's final_pipeline.model_cfg): `model` is the only embedder, with its own
    index folder and input size. Written next to the indexes (a record of what was built). -> (config path, whitened output folder)."""
    from pipelines.low_alt_blocks.samf_cfog.pipeline.embedders import INPUT_PX
    kw = serve.pipe_settings(c, raw=True)
    out = serve.pipe_settings(c)["index_dir" if model == "d1" else "index_configa"]
    kw.pop("retrieval_models", None)
    kw.update(embedder=model, input_px=INPUT_PX[model], index_dir=kw["index_dir"] if model == "d1" else kw["index_configa"])
    os.makedirs(kw["index_dir"], exist_ok=True)
    path = os.path.join(config.PREPROCESS, c["preprocess"]["dir"], f"cfg_{model}.json")
    _write_durably(path, json.dumps({k: list(v) if isinstance(v, tuple) else v for k, v in kw.items()}, indent=1))
    return path, out


def run(*args):
    cmd = [sys.executable, "-m", MODULE, *map(str, args)]
    env = dict(os.environ)
    if args[0] in ("whiten", "export") and os.environ.get("GEOLOC_PREP_WHITEN_CPU") == "1":
        # test aid for the Orin NX only (the evaluation sets no environment): whitening's seconds-long GPU matrix work resets the board
        # there, so these two steps run on the CPU (locate.Index then keeps the raw index in RAM; float32 sums in another order)
        env["CUDA_VISIBLE_DEVICES"] = ""
    print("+", " ".join(cmd), file=sys.stderr, flush=True)
    rc = subprocess.run(cmd, cwd=CODE, env=env).returncode
    if rc:
        raise SystemExit(f"{args[0]} {args[1]} failed with exit code {rc}")


def build(cfg_path, maps):
    """One model's raw index (build_index.main with the branch's `index --whole` arguments)."""
    c = serve.constants()
    serve.offline_env(c)
    p = c["preprocess"]
    from pipelines.low_alt_blocks.samf_cfog.pipeline import build_index, embedders
    make = embedders.make_embedder
    embedders.make_embedder = lambda pc, device=None: _PacedEmbedder(make(pc, device), p["gpu_duty"])   # build_index imports it at call time
    sys.argv = ["build_index", "--map", maps, "--whole", "--config", cfg_path, "--max-size", str(p["max_size_m"]),
                "--threads", str(p["threads"]), "--chunk", str(p["chunk"]), "--shard-every", str(p["shard_every"])]
    build_index.main()


def _size_views(pc):
    """(size, view folder) per tile size of the raw index: a folder with a copy of the manifest that lists only that size and links to
    that size's files, so locate.Index loads (and whitens) one size. The views are removed afterwards."""
    from pipelines.low_alt_blocks.samf_cfog.pipeline.build_index import size_files
    with open(os.path.join(pc.index_dir, "manifest.json")) as fh:
        man = json.load(fh)
    for L in man["sizes"]:
        view = os.path.join(pc.index_dir, f"_view_{L:g}")
        shutil.rmtree(view, ignore_errors=True)
        os.makedirs(view)
        for f in size_files(Path(pc.index_dir), L):
            os.symlink(os.path.abspath(f), os.path.join(view, os.path.basename(f)))
        with open(os.path.join(view, "manifest.json"), "w") as fh:
            json.dump(dict(man, sizes=[L]), fh, indent=1)
        try:
            yield L, view, man
        finally:
            shutil.rmtree(view, ignore_errors=True)


def _cached(pc):
    """The PipeConfig whose whitening cache is the raw index's own whiten_d<dim>.npz, whichever folder Index is given."""
    from pipelines.low_alt_blocks.samf_cfog.pipeline.settings import PipeConfig
    return PipeConfig.load(None, **dict(pc.__dict__, whiten_cache=os.path.join(pc.index_dir, f"whiten_d{pc.whiten_dim}.npz")))


def _eigh_cpu_fallback(torch):
    """torch.linalg.eigh (and svd) on the CPU when the CUDA one cannot run. In the Jetson image torch's CUDA linear-algebra library does not load
    (undefined symbol cusolverDnXsyevBatched_bufferSize in libcusolver.so.11), so locate.Index._learn's eigh of the covariance fails there.
    The covariance itself is still summed on the GPU; only its eigendecomposition moves, and the result is moved back. The same PCA: an
    eigenvector may change sign, which changes no cosine (index and queries share the one projection). Whitening step only, not serve."""
    def wrap(name):
        f = getattr(torch.linalg, name)

        def safe(A, *args, **kw):
            try:
                return f(A, *args, **kw)
            except RuntimeError as exc:
                if A.device.type != "cuda":
                    raise
                print(f"{name} on the CPU (CUDA {name} unavailable: {str(exc)[:120]})", file=sys.stderr, flush=True)
                return tuple(t.to(A.device) for t in f(A.cpu(), *args, **kw))
        setattr(torch.linalg, name, safe)
    for name in ("eigh", "svd"):      # _learn uses eigh (sample >= dim, every case here) or svd (fewer tiles than dimensions)
        wrap(name)


def whiten(cfg_path):
    """One model's whitening, learned and cached in the raw index by loading it (the branch's `whiten` command), one size at a time."""
    import torch
    from pipelines.low_alt_blocks.samf_cfog.pipeline.locate import Index
    from pipelines.low_alt_blocks.samf_cfog.pipeline.settings import PipeConfig
    pc = _cached(PipeConfig.load(cfg_path))
    _eigh_cpu_fallback(torch)
    for L, view, _ in _size_views(pc):
        idx = Index(view, pc)
        del idx
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if not os.path.exists(pc.whiten_cache):
        raise SystemExit(f"whitening was not cached: {pc.whiten_cache}")


def export(cfg_path, out):
    """The whitened index serve loads, from the raw index and its cached whitening, one size at a time. Same files and values as the
    branch's pipeline/export_whitened.py: W<size>.npz (whitened fp16 embeddings, float64 positions), whiten.npz (each size's mean and
    projection, float32), whitened.json (sizes, step, dim, the raw manifest), written last (its presence = complete)."""
    import numpy as np
    import torch
    from pipelines.low_alt_blocks.samf_cfog.pipeline.locate import Index
    from pipelines.low_alt_blocks.samf_cfog.pipeline.settings import PipeConfig
    pc = _cached(PipeConfig.load(cfg_path))
    if not pc.whiten_dim:
        raise SystemExit("whiten_dim is 0: nothing to export")
    os.makedirs(out, exist_ok=True)
    mw, sizes, dim, step, man, n_all = {}, [], None, None, None, 0
    for L, view, man in _size_views(pc):
        idx = Index(view, pc)                         # reads the cached whitening; learns nothing new
        for Lf, (emb, xy) in idx.levels.items():
            e = emb.cpu().numpy() if hasattr(emb, "cpu") else np.asarray(emb)
            np.savez(os.path.join(out, f"W{Lf:g}.npz"), emb=e.astype(np.float16), xy=np.asarray(xy, np.float64))
            mu, W = idx.wt[Lf]
            mw[f"mu_{Lf:g}"] = mu.cpu().numpy().astype(np.float32)
            mw[f"W_{Lf:g}"] = W.cpu().numpy().astype(np.float32)
            sizes.append(Lf)
            dim, n_all = int(e.shape[1]), n_all + len(xy)
            print(f"  size {Lf:g} m: {len(xy)} tiles, {e.shape[1]}-d", file=sys.stderr, flush=True)
            del e
        step = idx.step_frac
        del idx
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    np.savez(os.path.join(out, "whiten.npz"), **mw)
    _write_durably(os.path.join(out, "whitened.json"), json.dumps(dict(sizes=sorted(sizes), step=step, dim=dim, manifest=man), indent=1))
    print(f"exported {n_all} tiles to {out}", file=sys.stderr, flush=True)


def main(argv):
    if argv[:1] == ["build"]:
        return build(argv[1], argv[2])
    if argv[:1] == ["whiten"]:
        return whiten(argv[1])
    if argv[:1] == ["export"]:
        return export(argv[1], argv[2])
    c = serve.constants()
    maps = S.map_files(config.MAP)                 # the same order serve uses (the index records it; first file wins where scenes overlap)
    if not maps:
        raise SystemExit(f"no GeoTIFF under {config.MAP}")
    os.makedirs(os.path.join(config.PREPROCESS, c["preprocess"]["dir"]), exist_ok=True)
    vrts = maps_step(c, maps)
    for model in c["pipe"]["retrieval_models"]:
        cfg_path, out = model_cfg(c, model)
        if os.path.exists(os.path.join(out, "whitened.json")):
            print(f"{model}: whitened index already complete in {out}", file=sys.stderr, flush=True)
        else:
            run("build", cfg_path, ",".join(vrts))
            run("whiten", cfg_path)
            run("export", cfg_path, out)
        raw = serve.pipe_settings(c, raw=True)["index_dir" if model == "d1" else "index_configa"]
        if not c["preprocess"]["keep_raw"] and os.path.isdir(raw):
            shutil.rmtree(raw)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
