"""Switches of the speed optimizations (ideaforge_newprep_fast). Everything defaults to OFF = the original behaviour.

EXACT (same answers as before, up to float rounding; proven by the equivalence test scripts/equiv_check.py):
  reuse_refine   area_fine: the tilt refinement + crop test reuse the precise check's map window and features
  sweep_refine_winner   height sweep: only the winning temperature gets the tilt refinement
  coarse_gpu     coarse stage: template features stay on the GPU, templates batched into one FFT pass
MAY MOVE ANSWERS A LITTLE (behind flags, checked on the full Rajasthan 290 run):
  sweep_hill     height sweep: hill-climb from 20 C (20, then 10 and 30, 40 only if 30 beats 20, 50 only if 40 beats 30)
  sweep_narrow   height sweep: only the turns next to the turn the fine stage found
  tile_reanchor  tile consensus: reuse the sweep winner's position and turn instead of a new precise check
  batch_tiles    tile votes: the 9 tiles in one batched FFT
  prefetch       run_frame: read + pre-process frame k+1 in a thread while the GPU matches frame k (answers unchanged)
ADDED in ideaforge_sobel3_tile_cache (30 Nov 2026):
  tmpl_cache     EXACT (up to float rounding). The frame flattened at gsd = h / fx is the same picture for every height h
                 (a pixel's ground point divided by h does not depend on h), so the flattening, every turned copy and its
                 CFOG features are computed ONCE per frame and reused by the coarse search, the precise check, the re-check,
                 every sweep temperature, the tile votes and the fallback candidates (ppt.search.pipeline.FLAT_CACHE).
                 Only the map side (window read, map CFOG, map FFTs) is done per check.
  cand_fallback  MAY CHANGE ANSWERS, only of frames that coarse rank 1 leaves REFUSED (tile rule). NOT part of 'all' or
                 'exact': name it ('all,cand_fallback'). When rank 1 is refused, ranks 2..topk get the same chain (precise
                 check, re-check, refinement, height sweep, tile vote) in coarse order; the first that passes is answered.
  fallback_quick_vote  with cand_fallback (also opt-in): a fallback candidate first gets a QUICK tile vote at the height its
                 precise check used (metadata altitude, DEM ground; no height sweep, the precise check's own position +
                 turn as anchor). Only if that reaches the gate (--fallback-gate, default 2/9) does it get the height sweep
                 and the real vote; below the gate it is rejected without the sweep. Rank 1 is not affected.
ADDED in code_v6_fast (2026-12-02): the same answers as code_v6, fewer launches / transfers (all included in 'all'):
  batch_turns    precise check / re-check: the turn tries of one coarse-to-fine step (the 5 coarse turns, then the neighbours of
                 the best one) go through ONE batched FFT pass (dense.match_stack) instead of one pass each. The same turns are
                 tried in the same order, so the same winner as the sequential walk.
  batch_blocks   tilt refinement: the 36 block searches (each its own small map crop) in ONE batched FFT pass per crop size
                 (dense.block_match_batch) instead of 36 passes.
  gpu_warp       the turn warps (rotate / scale about the drone pixel) on the GPU with grid_sample instead of cv2.warpAffine
                 (all turns of a step in one call). Bilinear for the picture, nearest for the mask, zero outside, like cv2.
  gpu_quantile   fine-stage CFOG (cfog_torch): the 1 / 99 % stretch limits with torch.quantile on the GPU instead of a CPU
                 np.percentile (no copy of the picture to the host).
"""
from __future__ import annotations

FLAGS = ("reuse_refine", "sweep_refine_winner", "coarse_gpu", "sweep_hill", "sweep_narrow", "tile_reanchor",
         "batch_tiles", "prefetch", "tmpl_cache", "cand_fallback", "fallback_quick_vote",
         "batch_turns", "batch_blocks", "gpu_warp", "gpu_quantile")
EXACT = ("reuse_refine", "sweep_refine_winner", "coarse_gpu", "batch_tiles", "prefetch", "tmpl_cache")
# change which frames are answered: switched on only by name, never by 'all' / 'exact'
OPT_IN = ("cand_fallback", "fallback_quick_vote")

ON: dict = {k: False for k in FLAGS}


def parse(s: str) -> dict:
    """'none' | 'exact' | 'all' | comma list of flag names (a leading '-' removes one: 'all,-sweep_narrow')."""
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
    ON.clear()
    ON.update(parse(s))
    return dict(ON)


def tag() -> str:
    on = [k for k in FLAGS if ON.get(k)]
    return ",".join(on) if on else "none"
