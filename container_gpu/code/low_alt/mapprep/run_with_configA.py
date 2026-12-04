"""Run an eval driver script with Config A's embedder (DINOv2 + LoRA + SALADHeadV2) monkeypatched in.

    python run_with_configA.py q01b_queries_direct.py
    python run_with_configA.py q02_tiles.py --needed direct
    NETVLAD_WRAP_MODE=as_second python run_with_configA.py q04_vote_cfog.py direct --second-model dinov2 ...
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_CODE = os.path.join(HERE, "..", "..")  # code/
for p in (HERE, REPO_CODE):
    if p not in sys.path:
        sys.path.insert(0, p)

import low_alt.retrieval_model as retrieval_model
from low_alt.configa_dinov2_embed import ConfigADinov2Embedder

_original_get_embedder_cls = retrieval_model.get_embedder_cls

# "always": every embedder lookup returns Config A's class.
# "as_second": only name="dinov2" (q04's --second-model slot) is redirected; the primary stays SAMF.
_MODE = os.environ.get("NETVLAD_WRAP_MODE", "always")


def _patched(name=None):
    if _MODE == "as_second":
        if name == "dinov2":
            return ConfigADinov2Embedder
        return _original_get_embedder_cls(name)
    return ConfigADinov2Embedder


retrieval_model.get_embedder_cls = _patched

if __name__ == "__main__":
    target = sys.argv[1]
    sys.argv = [target] + sys.argv[2:]
    runpy.run_path(os.path.join(HERE, target), run_name="__main__")
