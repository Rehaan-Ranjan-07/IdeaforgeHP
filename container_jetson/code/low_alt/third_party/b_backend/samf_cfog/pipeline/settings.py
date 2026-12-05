"""Pipeline settings: model files, retrieval, vote, precise CFOG check of every place, answer rule (block evidence).
Preprocessing settings live in prep/config.py. Override from JSON: PipeConfig.load("x.json", key=value)."""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent                                       # D:\ideaforge


def search_lists(reach_px: float, rot_range: float = 12.0, scale_range: float = 0.12, tol_px: float = 3.0):
    """Heading list (deg) and size list (factors) of the CFOG check, symmetric about 0 / 1.0 and ending exactly at the ranges.
    Turning or resizing the frame about its drone pixel by a leftover `d` (radians / fraction) moves its farthest pixel by reach_px x d. The
    search lands within half a step of the best value, so the leftover is at most step / 2: step = 2 x tol_px / reach_px keeps it within tol_px
    pixels. The number of steps is rounded UP so that the step is never larger than that."""
    import math
    step = 2.0 * float(tol_px) / max(float(reach_px), 1.0)
    n_r = max(1, math.ceil(rot_range / math.degrees(step)))
    n_s = max(1, math.ceil(scale_range / step))
    rots = tuple(round(k * rot_range / n_r, 4) for k in range(-n_r, n_r + 1))
    scales = tuple(round(1.0 + k * scale_range / n_s, 4) for k in range(-n_s, n_s + 1))
    return rots, scales


# settings of code that is no longer in this repository (old config files may still carry them)
REMOVED = frozenset("""use_dem dem_path refine refine_min_h refine_prior_deg refine_max_dev_deg refine_min_gain refine_max_move_m refine_local_px edge_ksize
ms_fuse ms_k rrf_k patch_pool patch_shift hier_cell_m hier_groups hier_expand cand_height small_max_m max_checks_small give_up early_stop order
min_score min_gap strong rival_sigma rival_floor_frac answer_mode block_window block_c block_margin_frac crop_sigma crop_px crop_tries""".split())


@dataclass(frozen=True)
class PipeConfig:
    # --- model and code --------------------------------------------------------------------------------------
    samf_dir: str = str(ROOT / "SAMF-work" / "SAMF")                     # samf-dinov2 branch
    samf_ckpt: str = str(DATA / "best_model.pth")                         # D1 checkpoint
    dinov2_config_dir: str = str(ROOT / "models" / "dinov2-base")         # config.json only (weights come from ckpt)
    input_px: int = 252                                                   # D1 input (multiple of 14)
    contrast: float = 3.0                                                 # thermal query, as in training
    device: str = "auto"                                                  # auto | cuda | dml | cpu
    half: bool = False                                                    # fp16 weights on the GPU
    batch: int = 32
    a_dir: str = str(ROOT / "Ideaforge_HP" / "samf_retrieval_eval")      # A: geoloc (vote, CFOG reranker, matchers)
    # --- UAV clean-up switch (passed to prep) ------------------------------------------------------------------
    vignetting: bool = False
    vignette_file: str = ""
    prep_mode: str = "current"         # "current" | "madcow" (Restormer -> MaDCoW with its map kept -> ortho): see prep/madcow_chain.py
    restormer_ckpt: str = ""
    wallis: bool = True
    final_prep: str = ""               # folder of the finalised preprocessing (final_low_jet/code/preprocess): replaces prep_mode's chain
    final_dem: str = ""                #   its DEM tile / folder ("" = flat ground at the metadata altitude)
    embedder: str = "d1"               # retrieval model: d1 | swin (SAMF-Swin) | configa (DINOv2 + LoRA + SALAD); see pipeline/embedders.py
    swin_ckpt: str = ""                #   SAMF-Swin checkpoint (samf_swin_best_model.pth)
    retrieval_models: tuple = ()       # () = the single model `embedder` searching index_dir. Else the models searched, e.g. ("configa",) or
                                       #   ("d1", "configa"): each searches its own index (d1: index_dir, configa: index_configa, swin: index_swin);
                                       #   with several, their tile scores are fused at score level (pipeline.fusion) before the top hits are taken
    fusion: str = "avgraw"             #   score fusion: avgraw (mean of the whitened cosines) | avgz (z-scored per model first)
    index_configa: str = ""
    index_swin: str = ""
    configa_ckpt: str = ""             #   Config A checkpoint (LoRA + SALAD head)
    # --- satellite index ---------------------------------------------------------------------------------------
    index_dir: str = str(DATA / "index")                                  # tile embeddings, one .npz per size
    radius_m: float = 5000.0                                              # search circle around the start position
    # --- retrieval -----------------------------------------------------------------------------------------------
    k_sq: int = 25
    nms_frac: float = 0.5                                                 # hits closer than this x size = one place
    whiten_dim: int = 1024             # PCA whitening learned from the MAP TILES of each size (0 = off); tiles and
                                       # queries centred on the tile mean, top whiten_dim directions, renormalised
    whiten_sample: int = 40000         # tiles per size used to learn it
    whiten_cache: str = ""             # .npz with the learned whitening ("" = <index_dir>/whiten_d<dim>.npz)
    query_rots: tuple = (-3.0, 0.0, 3.0)        # query copies about the crop centre (deg) ...
    query_scales: tuple = (1.0, 1.05, 1.10)     # ... x sizes; each tile keeps its best copy's score
    smooth: bool = True                # tile score = 0.5 own + 0.5 mean of its (up to 8) grid neighbours
    # --- multi-crop vote (A) -----------------------------------------------------------------------------------
    vote: bool = True
    k_vote: int = 30
    level_gap: int = 2
    vote_min_valid: float = 0.9
    vote_max_crops: int = 9
    # --- A's cheap CFOG pass: only ORDERS the places, drops none ----------------------------
    cfog_margin: float = 0.5           # stage A (all candidates): map window = frame + margin x size per side
    cfog_scale: float = 0.5            # stage A correlation resolution (fraction of the query crop)
    cfog_px: int = 384                 # query crop given to CFOG, longest side (native-gsd crop is shrunk to this)
    cfog_nms_frac: float = 0.5
    # --- precise check (B's whole-frame CFOG at the frame's own ground pixel) on every SAMF place ----------------
    merge_frac: float = 0.25           # places closer than this x tile size are checked once
    max_checks: int = 50
    pool_mult: float = 1.0             # candidate pool BEFORE the CFOG ordering = pool_mult x (search max_checks + vote k_sq / k_vote hits); the kept places stay max_checks.
                                       #   1 = 50 search + 25 vote hits -> top 50 after the ordering. 2 = 100 + 50 -> top 50 (a choice: twice the pool; the cost is the ordering pass, ~ linear in the pool)
    check_margin_frac: float = 0.4     # map window = frame footprint + this x tile size around each place: 0.4 = the tile step = the retrieval hit radius
                                       # (measured on Dahisar: a place lies within 0.3 / 0.4 / 0.5 x size of the truth for 83 / 89 / 90 % of the frames)
    check_rot_range: float = 12.0      # the frame is also turned over +- this many degrees: an allowance for the unknown yaw / camera-mount error
    check_scale_range: float = 0.12    # ... and resized over +- this fraction: an allowance for the unknown height above ground (the altitude is
                                       # given above the take-off point). Both ranges are choices (the spec gives no error figures).
    check_tol_px: float = 3.0          # the step of both lists is derived from this: the turn / size left over after the search (half a step)
                                       # moves the farthest frame pixel by at most this many pixels (3 = the 3 x gsd term of the PS sigma).
                                       # step = 2 x tol / reach_px (radians = fraction); see search_lists()
    check_search: str = "climb"        # "climb" (first pass: every 2nd turn at the nominal size; then climb over turns x sizes toward the better score)
                                       # | "c2f" (first pass: every 2nd turn and every 2nd size) | "grid" (every pair)
    time_budget_s: float = 8.5         # v3: no new check after this many seconds into the frame (T4: ~10 s per frame in
    budget_after_prep: bool = False    # True: the check budget counts from the end of the preprocessing (a slower chain then costs time, not checks)
                                       # total ~ 25 s on the Jetson Orin NX, limit 30 s). v2 used 20.
    # --- answer rule: the block evidence test of the best place so far ----------------------------------------------
    block_grid: int = 5                # the frame is cut into grid x grid non-overlapping blocks (a choice; 5 x 5 as in the cfog-cascade verification)
    derived_eps: float = 1.0 / 3.0     # +10 for a right answer against -20 for a wrong one break even at a false-alarm level of 1/3; answer when
                                       # sig >= log10(places / eps) (union bound over the places that are checked)
    block_fit_log: bool = False        # also log every used block's own shift (+ the position estimates of pipeline/block_fit.py) for the best place; changes no answer
    log_all_crops: bool = False        # calibration: after the decision, also log the evidence of every checked place (not in total_s)

    @staticmethod
    def load(path=None, **over) -> "PipeConfig":
        c = PipeConfig()
        if path:
            d = json.loads(Path(path).read_text())
            gone = sorted(k for k in d if k in REMOVED)
            if gone:                                             # settings of code that was removed (old configs): ignored, said once
                print(f"config {path}: ignoring removed settings {gone}", flush=True)
            c = replace(c, **{k: tuple(v) if isinstance(v, list) else v for k, v in d.items() if k not in REMOVED})
        return replace(c, **over) if over else c


def device_of(cfg: PipeConfig):
    """'cuda' / torch_directml device / 'cpu'."""
    import torch
    want = cfg.device
    if want in ("auto", "cuda") and torch.cuda.is_available():
        return "cuda"
    if want in ("auto", "dml"):
        try:
            import torch_directml
            return torch_directml.device()
        except Exception:
            if want == "dml":
                raise
    return "cpu"


def a_import(cfg: PipeConfig):
    import sys
    if cfg.a_dir not in sys.path:
        sys.path.insert(0, cfg.a_dir)
