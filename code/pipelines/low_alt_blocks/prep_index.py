"""Map preprocessing for the low_alt_blocks pipeline: the two whitened tile indexes its Locator searches. Run by code/preprocess.

    python -m pipelines.low_alt_blocks.prep_index                 (from code/, no arguments)

The research branch's own steps (scripts/final_pipeline.py `index --whole`, `whiten`, then pipeline/export_whitened.py), on the WHOLE map
instead of circles around known start positions (the test frames do not exist at preprocessing time). For each retrieval model (D1,
Config A), each step in its own process so the GPU memory of one is freed before the next:

  build   every map tile of 160 / 226 / 320 / 453 / 640 m (step 0.4 x size, > 50 % no-data dropped) embedded at the model's input size
          -> low_alt_blocks/raw_<model>/                                                 (samf_cfog/pipeline/build_index.py)
  whiten  per size: mean + top whiten_dim PCA directions from a random 40,000 of that model's own map tiles, cached in the raw index
          as whiten_d1024.npz                                                            (samf_cfog/pipeline/locate.Index)
  export  the whitened 1024-d fp16 tile embeddings + each size's mean and projection (read back from that cache, so they are exactly the
          values the in-memory path uses) -> low_alt_blocks/index_<model>/  = what serve loads (samf_cfog/pipeline/export_whitened.py)

Then the raw index is removed (constants.json preprocess.keep_raw = false): serve never reads it and it is ~8x the whitened size.
Nothing uses a frame or truth. A re-run resumes: build skips sizes already covered, a cached whitening is not learned again, and a model
whose whitened index is complete (whitened.json) is skipped.
"""
import json
import os
import shutil
import subprocess
import sys

CODE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if CODE not in sys.path:
    sys.path.insert(0, CODE)

from common import config                                   # noqa: E402
from common import serve_support as S                       # noqa: E402
from pipelines.low_alt_blocks import serve                  # noqa: E402

MODULE = "pipelines.low_alt_blocks.prep_index"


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
    with open(path, "w") as fh:
        json.dump({k: list(v) if isinstance(v, tuple) else v for k, v in kw.items()}, fh, indent=1)
    return path, out


def run(*args):
    cmd = [sys.executable, "-m", MODULE, *map(str, args)]
    print("+", " ".join(cmd), file=sys.stderr, flush=True)
    rc = subprocess.run(cmd, cwd=CODE).returncode
    if rc:
        raise SystemExit(f"{args[0]} {args[1]} failed with exit code {rc}")


def build(cfg_path, maps):
    """One model's raw index (build_index.main with the branch's `index --whole` arguments)."""
    c = serve.constants()
    serve.offline_env(c)
    p = c["preprocess"]
    from pipelines.low_alt_blocks.samf_cfog.pipeline import build_index
    sys.argv = ["build_index", "--map", maps, "--whole", "--config", cfg_path, "--max-size", str(p["max_size_m"]),
                "--threads", str(p["threads"]), "--chunk", str(p["chunk"]), "--shard-every", str(p["shard_every"])]
    build_index.main()


def whiten(cfg_path):
    """One model's whitening, learned and cached in the raw index by loading it (the branch's `whiten` command)."""
    from pipelines.low_alt_blocks.samf_cfog.pipeline.locate import Index
    from pipelines.low_alt_blocks.samf_cfog.pipeline.settings import PipeConfig
    pc = PipeConfig.load(cfg_path)
    Index(pc.index_dir, pc)
    cache = os.path.join(pc.index_dir, f"whiten_d{pc.whiten_dim}.npz")
    if not os.path.exists(cache):
        raise SystemExit(f"whitening was not cached: {cache}")


def export(cfg_path, out):
    """The whitened index serve loads (export_whitened.main), from the raw index and its cached whitening."""
    from pipelines.low_alt_blocks.samf_cfog.pipeline import export_whitened
    from pipelines.low_alt_blocks.samf_cfog.pipeline.settings import PipeConfig
    sys.argv = ["export_whitened", "--index-dir", PipeConfig.load(cfg_path).index_dir, "--out", out, "--config", cfg_path]
    export_whitened.main()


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
    for model in c["pipe"]["retrieval_models"]:
        cfg_path, out = model_cfg(c, model)
        if os.path.exists(os.path.join(out, "whitened.json")):
            print(f"{model}: whitened index already complete in {out}", file=sys.stderr, flush=True)
        else:
            run("build", cfg_path, ",".join(maps))
            run("whiten", cfg_path)
            run("export", cfg_path, out)
        raw = serve.pipe_settings(c, raw=True)["index_dir" if model == "d1" else "index_configa"]
        if not c["preprocess"]["keep_raw"] and os.path.isdir(raw):
            shutil.rmtree(raw)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
