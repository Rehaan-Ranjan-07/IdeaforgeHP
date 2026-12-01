"""M1 experiment switch: which embedder class q01b/q02/q03/q04 use for retrieval. Default is SAMF
(samf_embed.SamfEmbedder), unchanged. Set GEOLOC_RETRIEVAL_MODEL=dinov2 to swap in the frozen
DINOv2+VLAD embedder (dinov2_vlad_embed.Dinov2VladEmbedder) instead -- same `dim` / `.queries()` /
`.tiles01()` interface, so nothing downstream of the embedder needs to change.

SAMF's own code (geoloc/samf_embed.py) is never modified by this experiment.
"""
import os


def get_embedder_cls(name=None):
    """name: "samf" or "dinov2"; None reads GEOLOC_RETRIEVAL_MODEL (default SAMF)."""
    if (name or os.environ.get("GEOLOC_RETRIEVAL_MODEL")) == "dinov2":
        from geoloc.dinov2_vlad_embed import Dinov2VladEmbedder
        return Dinov2VladEmbedder
    from geoloc.samf_embed import SamfEmbedder
    return SamfEmbedder
