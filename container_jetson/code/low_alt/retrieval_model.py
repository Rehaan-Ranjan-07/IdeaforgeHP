# low_alt 1.0.0 (2026-12-04). Ported from p1_pipeline (aquibvishesh @ 4f7a57d) code/geoloc/retrieval_model.py; changed: imports geoloc.* -> low_alt.*. dinov2_vlad_embed.py is not
# ported: its branch needs GEOLOC_RETRIEVAL_MODEL=dinov2, which nothing here sets (preprocess strips it for its children).
"""M1 experiment switch: which embedder class q01b/q02/q03/q04 use for retrieval. Default is SAMF
(samf_embed.SamfEmbedder), unchanged. Set GEOLOC_RETRIEVAL_MODEL=dinov2 to swap in the frozen
DINOv2+VLAD embedder (dinov2_vlad_embed.Dinov2VladEmbedder) instead -- same `dim` / `.queries()` /
`.tiles01()` interface, so nothing downstream of the embedder needs to change.

SAMF's own code (low_alt/samf_embed.py) is never modified by this experiment.
"""
import os


def get_embedder_cls(name=None):
    """name: "samf" or "dinov2"; None reads GEOLOC_RETRIEVAL_MODEL (default SAMF)."""
    if (name or os.environ.get("GEOLOC_RETRIEVAL_MODEL")) == "dinov2":
        from low_alt.dinov2_vlad_embed import Dinov2VladEmbedder
        return Dinov2VladEmbedder
    from low_alt.samf_embed import SamfEmbedder
    return SamfEmbedder
