"""Run one of this repo's existing eval driver scripts (q01b_queries_direct.py, q02_tiles.py,
q04_vote_cfog.py, ...) with Config A's embedder (DINOv2 + LoRA rank16/last-4-blocks + SALADHeadV2,
trained in retrieval_finetune/train_config_ab.py) swapped in, WITHOUT modifying
geoloc/retrieval_model.py or any driver script on disk.

Same monkeypatch mechanism as run_with_netvlad.py (reused as the structural template here) --
just pointed at ConfigADinov2Embedder instead of NetVLADDinov2Embedder. The model used is Config A
(LoRA+SALAD), not NetVLAD; only the swap-in plumbing is shared.

    python run_with_configA.py q01b_queries_direct.py
    python run_with_configA.py q02_tiles.py --needed direct
    NETVLAD_WRAP_MODE=as_second python run_with_configA.py q04_vote_cfog.py direct --second-model dinov2 ...
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_CODE = os.path.join(HERE, "..")  # samf_retrieval_eval/, where the geoloc package lives
for p in (HERE, REPO_CODE):
    if p not in sys.path:
        sys.path.insert(0, p)

import geoloc.retrieval_model as retrieval_model
from geoloc.configa_dinov2_embed import ConfigADinov2Embedder

_original_get_embedder_cls = retrieval_model.get_embedder_cls

# "always": every embedder-selection call in the target script returns Config A's class.
# "as_second": only a call explicitly passing name="dinov2" is redirected (q04_vote_cfog.py's
#   --second-model slot); the primary model call (no name / GEOLOC_RETRIEVAL_MODEL) falls through
#   to the real original function unchanged -- primary stays genuine SAMF, only the "--second"
#   shortlist becomes Config A's.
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
