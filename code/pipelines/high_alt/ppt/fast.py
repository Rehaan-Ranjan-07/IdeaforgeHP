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
"""
from __future__ import annotations

FLAGS = ("reuse_refine", "sweep_refine_winner", "coarse_gpu", "sweep_hill", "sweep_narrow", "tile_reanchor",
         "batch_tiles", "prefetch")
EXACT = ("reuse_refine", "sweep_refine_winner", "coarse_gpu", "batch_tiles", "prefetch")

ON: dict = {k: False for k in FLAGS}


def parse(s: str) -> dict:
    """'none' | 'exact' | 'all' | comma list of flag names (a leading '-' removes one: 'all,-sweep_narrow')."""
    s = (s or "none").strip().lower()
    on = {k: False for k in FLAGS}
    for part in [p.strip() for p in s.split(",") if p.strip()]:
        neg = part.startswith("-")
        name = part.lstrip("-")
        names = FLAGS if name == "all" else EXACT if name == "exact" else () if name == "none" else (name,)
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
