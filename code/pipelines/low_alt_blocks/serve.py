"""Serve adapter: the research pipeline's Locator (samf_cfog/pipeline/locate.py) behind the localize_one(image_path, meta) interface.

What it does per frame is exactly what the research branch's batch driver (pipeline/final.py) did: read the image with
cv2.IMREAD_UNCHANGED, call Locator(img, row), answer when its status is "ok". The only translation is the metadata row: the batch driver
gave a pandas record (blank number = NaN), code/run gives common.io.parse_row's dict (blank number = None), so None becomes NaN.

Start-up (before READY, untimed): settings from constants.json with the container paths filled in, offline environment, the Locator
(models, the two whitened tile indexes exported by prep_index.py, the map), then a warm-up of the two embedders on blank images.
Nothing is carried from one frame to the next: the Locator restores its model list after every frame (Locator.__call__) and keeps no
per-frame result; models, indexes and whitening are fixed after load().
"""
import json
import math
import os
import sys

from common import config, io
from common import serve_support as S

HERE = os.path.dirname(os.path.abspath(__file__))


class Fix:
    def __init__(self, lat, lon, confidence):
        self.lat, self.lon, self.confidence = lat, lon, confidence


def _log(msg):
    print(msg, file=sys.stderr, flush=True)


def constants():
    with open(os.path.join(HERE, "constants.json")) as fh:
        return json.load(fh)


def pipe_settings(c, models=None, pre=None, raw=False):
    """The PipeConfig keyword arguments: c["pipe"] plus the model files (under /data/models) and the two index folders (under /data/preprocess):
    the whitened indexes serve loads (pipeline/export_whitened.py output), or with raw=True the raw ones prep_index.py builds first."""
    models, pre = models or config.MODELS, pre or config.PREPROCESS
    m, ix = c["models"], c["preprocess"]["index_raw" if raw else "index"]
    kw = {k: tuple(v) if isinstance(v, list) else v for k, v in c["pipe"].items()}
    kw.update(samf_ckpt=os.path.join(models, m["samf_ckpt"]), configa_ckpt=os.path.join(models, m["configa_ckpt"]),
              restormer_ckpt=os.path.join(models, m["restormer_ckpt"]),
              index_dir=os.path.join(pre, ix["d1"]), index_configa=os.path.join(pre, ix["configa"]))
    return kw


def offline_env(c, models=None):
    """No network: torch.hub reads the cached DINOv2 repo and weights from TORCH_HOME (Config A), Hugging Face stays offline. The SAMF
    network module imports training-only packages (googledrivedownloader, faiss) at import time: stub the ones that are not installed
    (the research code's own helper, samf_cfog/pipeline/embedders._stub_training_imports)."""
    os.environ["TORCH_HOME"] = os.path.join(models or config.MODELS, c["models"]["torch_home"])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from pipelines.low_alt_blocks.samf_cfog.pipeline.embedders import _stub_training_imports
    _stub_training_imports()


def row_of(meta):
    """common.io.parse_row's dict -> the row the Locator was written for (pandas: a blank or unparsable number is NaN, not None)."""
    r = dict(meta)
    for k in io.NUMERIC:
        if k in r and r[k] is None:
            r[k] = math.nan
    return r


class Localizer:
    def load(self):
        c = constants()
        offline_env(c)
        from pipelines.low_alt_blocks.samf_cfog.pipeline.locate import Locator
        from pipelines.low_alt_blocks.samf_cfog.pipeline.settings import PipeConfig
        maps = self.map_vrts(c)
        for name, path in (("D1", "index_dir"), ("Config A", "index_configa")):
            d = pipe_settings(c)[path]
            if not os.path.exists(os.path.join(d, "whitened.json")):     # whitened index: nothing raw is loaded, nothing is learned here
                raise FileNotFoundError(f"{name} whitened tile index missing: {d} (run code/preprocess with LOW_ALT_PIPELINE = 'low_alt_blocks')")
        self.pc = PipeConfig.load(None, **pipe_settings(c))
        self.loc = Locator(maps, self.pc)
        _log(f"low_alt_blocks ready: {len(maps)} map file(s), models {'+'.join(n for n, _, _ in self.loc.retr)}, "
             f"sizes {self.loc.index.sizes()}")
        if os.environ.get("GEOLOC_WARMUP", "1") != "0":
            self._warmup()
        return self

    @staticmethod
    def map_vrts(c):
        """The map as prep_index.py left it: one VRT per map file with average overviews beside it, in map order (maps.json). The research
        runs read the map through such overviews; without them the area-averaged reads differ and are many times slower, so a missing or
        stale list is an error (this band then answers no_match)."""
        path = os.path.join(config.PREPROCESS, c["preprocess"]["maps_json"])
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} missing (run code/preprocess with LOW_ALT_PIPELINE = 'low_alt_blocks')")
        with open(path) as fh:
            m = json.load(fh)
        if m["sources"] != S.map_files(config.MAP):
            raise RuntimeError(f"{path} was built for other map files: {m['sources']}")
        missing = [v for v in m["maps"] if not (os.path.exists(v) and os.path.exists(v + ".ovr"))]
        if missing:
            raise FileNotFoundError(f"map VRT or its overviews missing: {missing}")
        return m["maps"]

    def _warmup(self):
        """Each embedder once on blank images at its input size (CUDA / cuDNN initialisation before READY). The embedders keep no state."""
        import numpy as np
        try:
            for name, emb, _ in self.loc.retr:
                emb.queries([np.full((emb.input_px, emb.input_px), 0.5, np.float32)] * 2)
        except Exception as exc:                       # noqa: BLE001  (a failed warm-up only costs the first frame some time)
            _log(f"low_alt_blocks warm-up skipped: {exc!r}")

    def localize_one(self, image_path, meta):
        import cv2
        img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"cannot read {image_path}")
        res = self.loc(img, row_of(meta))
        secs = res.get("seconds") or {}
        _log(f"{meta.get('filename')}: {res.get('status')} {res.get('reason') or ''} size {res.get('size_m')} "
             f"checked {res.get('n_checked')}/{res.get('n_places')} ({res.get('stop')}) "
             + " ".join(f"{k} {v:.2f}s" for k, v in secs.items()))
        if res.get("status") != "ok":
            return None
        return Fix(float(res["lat"]), float(res["lon"]), float(res["confidence"]))
