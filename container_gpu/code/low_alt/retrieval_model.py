"""Retrieval embedder switch: SAMF by default, GEOLOC_RETRIEVAL_MODEL=dinov2 for DINOv2+VLAD (same interface)."""
import os


def get_embedder_cls(name=None):
    """name: "samf" or "dinov2"; None reads GEOLOC_RETRIEVAL_MODEL."""
    if (name or os.environ.get("GEOLOC_RETRIEVAL_MODEL")) == "dinov2":
        from low_alt.dinov2_vlad_embed import Dinov2VladEmbedder
        return Dinov2VladEmbedder
    from low_alt.samf_embed import SamfEmbedder
    return SamfEmbedder
