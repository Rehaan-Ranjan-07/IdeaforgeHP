"""Second low-altitude pipeline (alt < 1000 m): SAMF-D1 + Config A retrieval, CFOG check of 50 places, block-evidence answer rule.

    Restormer -> MaDCoW -> ortho -> D1 + Config A whitened search (scores averaged) + multi-crop vote -> cheap CFOG order
    -> whole-frame CFOG check of each place -> 5 x 5 block evidence test (sig >= log10(50 / (1/3))) -> answer or no match

It is selected with common.config.LOW_ALT_PIPELINE = "low_alt_blocks" (default "low_alt", the frozen pipeline). See README.md.

Files: serve.py (the serve adapter: load(), localize_one()), prep_index.py (the map preprocessing step code/preprocess runs for it),
constants.json (every setting), samf_cfog/ (the method code, ported from the research branch: imports and paths only).

code/run reaches this through common.pipelines, which calls load() once, before READY. load() raises when anything is missing (weights,
map, index); that band then answers no_match and the other band is unaffected. Nothing heavy is imported until load().
"""


def load():
    from pipelines.low_alt_blocks.serve import Localizer
    return Localizer().load()
