"""Define the speed-optimisation flags and parse flag strings.

Every flag defaults to off here (original behaviour); serve sets "all,-prefetch,cand_fallback".

Exact (same answers up to float rounding):
  reuse_refine          area_fine tilt refinement + crop test reuse the precise check's map window and features
  sweep_refine_winner   height sweep: only the winning temperature gets tilt refinement
  coarse_gpu            coarse stage: template features stay on GPU, templates batched into one FFT pass
  batch_tiles           the 9 tile votes in one batched FFT
  prefetch              read and preprocess frame k+1 in a thread while the GPU matches frame k
  tmpl_cache            the frame flattened at gsd = h / fx is the same image for every height h, so flattening, turned
                        copies and CFOG features are computed once per frame (runner.pipeline.FLAT_CACHE)
May move answers (checked on the full Rajasthan 290 run):
  sweep_hill            height sweep hill-climbs from 20 C (10 and 30; 40 only if 30 beats 20; 50 only if 40 beats 30)
  sweep_narrow          height sweep: only the turns next to the one the fine stage found
  tile_reanchor         tile consensus reuses the sweep winner's position and turn instead of a new precise check
Opt-in by name only, never in 'all' or 'exact':
  cand_fallback         when coarse rank 1 is refused, ranks 2..topk get the same chain in coarse order; the first pass wins
  fallback_quick_vote   with cand_fallback, a candidate first gets a quick tile vote (no height sweep); only a candidate
                        that reaches fallback_gate (Locator default 5/9) gets the sweep and the full vote
Same answers as code_v6 with fewer kernel launches and transfers (included in 'all'):
  batch_turns           the turn tries of one coarse-to-fine step go through one batched FFT pass (dense.match_stack),
                        same order and winner as the sequential walk
  batch_blocks          the 36 tilt-refinement block searches in one batched FFT pass per crop size (dense.block_match_batch)
  gpu_warp              turn warps on GPU with grid_sample instead of cv2.warpAffine (bilinear image, nearest mask,
                        zero outside, like cv2)
  gpu_quantile          fine-stage CFOG 1 / 99 % stretch limits via torch.quantile on GPU instead of CPU np.percentile
"""
from __future__ import annotations

FLAGS = ("reuse_refine", "sweep_refine_winner", "coarse_gpu", "sweep_hill", "sweep_narrow", "tile_reanchor",
         "batch_tiles", "prefetch", "tmpl_cache", "cand_fallback", "fallback_quick_vote",
         "batch_turns", "batch_blocks", "gpu_warp", "gpu_quantile")
EXACT = ("reuse_refine", "sweep_refine_winner", "coarse_gpu", "batch_tiles", "prefetch", "tmpl_cache")
OPT_IN = ("cand_fallback", "fallback_quick_vote")

ON: dict = {k: False for k in FLAGS}


def parse(s: str) -> dict:
    """Parse 'none' | 'exact' | 'all' | a comma list of flag names into a flag dict.

    A leading '-' removes a flag ('all,-sweep_narrow'). Raises ValueError for an unknown name.
    """
    s = (s or "none").strip().lower()
    on = {k: False for k in FLAGS}
    for part in [p.strip() for p in s.split(",") if p.strip()]:
        neg = part.startswith("-")
        name = part.lstrip("-")
        names = (tuple(f for f in FLAGS if f not in OPT_IN) if name == "all" else EXACT if name == "exact"
                 else () if name == "none" else (name,))
        for n in names:
            if n not in on:
                raise ValueError(f"unknown fast flag {n!r}; choose from {FLAGS}, 'exact', 'all', 'none'")
            on[n] = not neg
    return on


def set_flags(s: str) -> dict:
    """Replace the active flags with parse(s) and return a copy of them."""
    ON.clear()
    ON.update(parse(s))
    return dict(ON)


def tag() -> str:
    """Return the active flags as a comma list, or 'none'."""
    on = [k for k in FLAGS if ON.get(k)]
    return ",".join(on) if on else "none"
