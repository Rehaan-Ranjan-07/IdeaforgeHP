"""The altitude pipelines, one package each (see code/common/pipelines.py for how code/run loads them).

    pipelines.low_alt    UAV altitude (above take-off) < common.config.ALT_SPLIT_M
    pipelines.high_alt   altitude >= common.config.ALT_SPLIT_M (later)

Each package is self-contained: its method code, its constants and its frozen answer rule live in its own folder, and its `load()`
is what code/run calls before READY. Nothing may import a heavy library at this level.
"""
