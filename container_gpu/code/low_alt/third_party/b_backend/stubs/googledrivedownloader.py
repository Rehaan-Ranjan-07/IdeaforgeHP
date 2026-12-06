"""Stub: network.py imports this for a training-time download that is never called at inference (same approach as geoloc/samf_embed._stub_training_imports)."""
def download_file_from_google_drive(*a, **k):
    raise RuntimeError("download disabled (offline stub)")
