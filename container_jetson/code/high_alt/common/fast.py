"""Speed-optimization flags. All default to off (original behaviour).

exact (same answers up to float rounding; scripts/equiv_check.py):
  reuse_refine          area_fine tilt refinement + crop test reuse the precise check's map window and features
  sweep_refine_winner   height sweep: only the winning temperature gets tilt refinement
  coarse_gpu            coarse stage: template features stay on GPU, templates batched into one FFT pass
  batch_tiles           the 9 tile votes in one batched FFT
  prefetch              read + pre-process frame k+1 in a thread while the GPU matches frame k
  tmpl_cache            the frame flattened at gsd = h / fx is the same picture for every height h, so flattening, turned
                        copies and CFOG features are computed once per frame (ppt.search.pipeline.FLAT_CACHE)
may move answers (checked on the full Rajasthan 290 run):
  sweep_hill            height sweep hill-climbs from 20 C (10 and 30; 40 only if 30 beats 20; 50 only if 40 beats 30)
  sweep_narrow          height sweep: only the turns next to the one the fine stage found
  tile_reanchor         tile consensus reuses the sweep winner's position and turn instead of a new precise check
opt-in by name only, never in 'all' or 'exact':
  coarse_keep_cache     coarse stage: skip the torch.cuda.empty_cache() between the map FFT and the scoring loop (the one
                        after the peaks stays). Same answers; trades a little peak memory for no cudaFree / re-alloc
  coarse_batch_rot      coarse scoring loop (area.score_map_gpu_b): the rotations of one height band go through the FFTs
                        together (the map spectrum is read once per chunk, not once per template), inverse FFTs cropped
                        to the valid rows, in-place elementwise tail. Same accumulation order as score_map_gpu_t; same
                        answers up to float rounding. Chunk size follows PPT_COARSE_BATCH_MB (default 1024)
  coarse_gpu_templates  coarse templates: shrunk frame uploaded once per band, all rotations warped with one batched
                        grid_sample and featurised without a CPU round trip (needs coarse_gpu, plain K = 1 fingerprint).
                        Bilinear warp like gpu_warp: scores equal up to the cv2 / grid_sample interpolation difference
  coarse_cpu_overlap    coarse templates are built in a worker thread while the map is read / featurised (needs coarse_gpu)
  cand_fallback         when coarse rank 1 is REFUSED, ranks 2..topk get the same chain in coarse order; first pass wins
  fallback_quick_vote   with cand_fallback: a candidate first gets a quick tile vote (no height sweep); only reaching
                        --fallback-gate (default 2/9) earns the sweep and the real vote
same answers as code_v6, fewer launches / transfers (in 'all'):
  batch_turns           the turn tries of one coarse-to-fine step go through one batched FFT pass (dense.match_stack),
                        same order and winner as the sequential walk
  batch_blocks          the 36 tilt-refinement block searches in one batched FFT pass per crop size (dense.block_match_batch)
  gpu_warp              turn warps on GPU with grid_sample instead of cv2.warpAffine (bilinear picture, nearest mask,
                        zero outside, like cv2)
  gpu_quantile          fine-stage CFOG 1 / 99 % stretch limits via torch.quantile on GPU instead of CPU np.percentile
"""
from __future__ import annotations

FLAGS = ("reuse_refine", "sweep_refine_winner", "coarse_gpu", "sweep_hill", "sweep_narrow", "tile_reanchor",
         "batch_tiles", "prefetch", "tmpl_cache", "cand_fallback", "fallback_quick_vote",
         "batch_turns", "batch_blocks", "gpu_warp", "gpu_quantile",
         "coarse_keep_cache", "coarse_batch_rot", "coarse_gpu_templates", "coarse_cpu_overlap")
EXACT = ("reuse_refine", "sweep_refine_winner", "coarse_gpu", "batch_tiles", "prefetch", "tmpl_cache")
OPT_IN = ("cand_fallback", "fallback_quick_vote",
          "coarse_keep_cache", "coarse_batch_rot", "coarse_gpu_templates", "coarse_cpu_overlap")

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
