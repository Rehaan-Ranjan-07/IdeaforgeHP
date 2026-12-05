"""Which network embeds the primary tile bank and the queries: SAMF (default) or SAMF-D1 (low_alt 1.3.0).

SAMF-D1 is the same 8192-d interface with a DINOv2-B/14 backbone (252 px), trained on the team's data; the 4 Dec 2026 bundle
ran its pipeline "D" (SAMF-D1 + Config A, whitened) with it. It REPLACES SAMF (the two networks share the python package names
`model` and `parser`, so one process cannot hold both).

Switch: env GEOLOC_SAMF_IMPL=samf|d1, else speed.json "retriever" (default "samf"). Serve and preprocessing read the same
setting (preprocessing passes it on to its children), so they cannot disagree. Because the two banks have the same
dimension, a D1 query against a SAMF bank would not fail, it would just be wrong: therefore the D1 bank, its whitening and
its checkpoint have their own names:

    retriever   tile bank folder          whitening prefix   checkpoint
    samf        <preprocess>/low_alt/samf/    constants.json (samf)   <models>/low_alt/samf/samf_best_model.pth
    d1          <preprocess>/low_alt/d1/      d1                      <models>/low_alt/d1/D1bestmodel.pth (GEOLOC_D1_CKPT)

The D1 network code is vendored in third_party/samf_d1/ (GEOLOC_D1_DIR points elsewhere for tests).
"""
import json
import os

from . import config

HERE = os.path.dirname(os.path.abspath(__file__))
D1_CKPT_NAME = "D1bestmodel.pth"


def _speed():
    try:
        with open(os.path.join(HERE, "speed.json"), encoding="utf-8") as fh:
            return json.load(fh)
    except OSError:
        return {}


def impl():
    """"samf" or "d1": env GEOLOC_SAMF_IMPL, else speed.json retriever, else samf."""
    v = (os.environ.get("GEOLOC_SAMF_IMPL") or _speed().get("retriever") or "samf").strip().lower()
    if v not in ("samf", "d1"):
        raise ValueError(f"GEOLOC_SAMF_IMPL / speed.json retriever must be 'samf' or 'd1', got {v!r}")
    return v


def bank_dir():
    """Folder name under <preprocess>/low_alt/ holding the primary tile bank (tiles/L*.npz)."""
    return impl()


def whiten_prefix(constants):
    """Whitening file prefix of the primary bank (<preprocess>/low_alt/whiten/<prefix>_L<k>.npz)."""
    return constants["whiten"]["prefix_primary"] if impl() == "samf" else "d1"


def d1_ckpt():
    return os.environ.get("GEOLOC_D1_CKPT") or os.path.join(config.MODELS, "d1", D1_CKPT_NAME)


def d1_dir():
    """Folder holding samf_dinov2/ (the network code) and dinov2-base/config.json."""
    return os.environ.get("GEOLOC_D1_DIR") or os.path.join(HERE, "third_party", "samf_d1")


def child_env():
    """Environment the preprocessing children need so they embed with the same network as serve."""
    e = {"GEOLOC_SAMF_IMPL": impl()}
    if impl() == "d1":
        e.update(GEOLOC_D1_CKPT=d1_ckpt(), GEOLOC_D1_DIR=d1_dir())
    return e
