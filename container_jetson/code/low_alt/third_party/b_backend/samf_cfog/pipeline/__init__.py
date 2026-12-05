"""Hybrid pipeline: new preprocessing (prep/) -> SAMF-DINOv2 retrieval -> rerank cascade (A's vote + CFOG, B's
heading search and safety checks) -> (later) matcher -> answer or no match."""
