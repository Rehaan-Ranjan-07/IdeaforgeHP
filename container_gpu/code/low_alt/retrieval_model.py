"""Select the retrieval embedder: SAMF by default, DINOv2 + VLAD with GEOLOC_RETRIEVAL_MODEL=dinov2.

Both classes share one interface. dinov2_vlad_embed.py is not ported (CHANGELOG.md), so the dinov2 option
raises ModuleNotFoundError unless a caller replaces get_embedder_cls (mapprep/run_with_configA.py does).
"""
import os


def get_embedder_cls(name=None):
    """Return the embedder class for `name` ("samf" or "dinov2"); None reads GEOLOC_RETRIEVAL_MODEL."""
    if (name or os.environ.get("GEOLOC_RETRIEVAL_MODEL")) == "dinov2":
        from low_alt.dinov2_vlad_embed import Dinov2VladEmbedder
        return Dinov2VladEmbedder
    from low_alt.samf_embed import SamfEmbedder
    return SamfEmbedder
