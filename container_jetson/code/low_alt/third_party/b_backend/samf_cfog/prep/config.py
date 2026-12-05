"""Settings shared by the UAV and satellite preprocessing. Everything that may change with the embedder
(input size) or with tuning lives here, so changing the model is changing numbers, not code.

Override from a JSON file:  PrepConfig.load("my_settings.json")  (only the keys given are changed).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class PrepConfig:
    # --- embedder input ---------------------------------------------------------------------------------
    out_px: int = 256                     # Swin SAMF: 256. SAMF-DINOv2 (D1): 252 (a multiple of 14)
    # --- tile sizes (metres, ground side of the square). x1.41 apart; extended past 905 m for 2 km flights
    tile_sizes_m: tuple = (160, 226, 320, 453, 640, 905, 1280, 1810, 2560, 3620)
    tile_step_frac: float = 0.4           # tile step = 0.4 x size  (60 % overlap)
    tile_max_nodata: float = 0.5          # drop satellite tiles with more than this much no-data
    # --- UAV crop -----------------------------------------------------------------------------------------
    min_valid: float = 0.8                # the UAV square must be at least this much real ground
    max_off_nadir_deg: float = 60.0       # flattening ignores rays further than this from straight down
    rotations_deg: tuple = (0.0,)         # extra heading copies of the query, e.g. (-6, -3, 0, 3)
    stretch_pct: tuple = (1.0, 99.0)      # contrast stretch percentiles (both sides)
    # --- geometry (B's code, NO learned values) -------------------------------------------------------------
    use_dem: bool = True                  # height above ground = alt + take-off ground - DEM ground
    grid_north: bool = True               # draw the query in the map's grid north (tiles are cut on the grid)
    # --- optional raw-frame clean-up (off until tested) ------------------------------------------------------
    vignetting: bool = False              # subtract a learned dark-rim field (prep/vignette.py), strength fitted per frame
    vignette_file: str = ""               # .npz from `python -m prep.vignette` (learned from frames NOT being scored)
    denoise: bool = False                 # not built
    # --- new preprocessing chain (prep/madcow_chain.py): Restormer -> MaDCoW (map kept) -> ortho through the inverse map --------
    prep_mode: str = "current"            # "current" = raw -> flatten (v3) | "madcow" = Restormer -> MaDCoW -> ortho
    restormer_ckpt: str = ""              # restormer_thermal_merged.pth (prep_mode = "madcow")
    restormer_fp16: bool = False
    wallis: bool = True                   # adaptive Wallis after MaDCoW (tirpp.enhance.adaptive_wallis)
    dem_path: str = ""
    final_prep: str = ""                  # finalised preprocessing folder: its pixel chain (altitude-switched order) + its DEM block                    # Copernicus tile / folder: heights and terrain ortho through the DEM block ("" = raw altitude)
    # --- paths --------------------------------------------------------------------------------------------
    b_root: str = str(ROOT / "pipelineB")
    dem_dir: str = str(ROOT / "dem")

    @staticmethod
    def load(path=None, **over) -> "PrepConfig":
        c = PrepConfig()
        if path:
            d = json.loads(Path(path).read_text())
            d = {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}
            c = replace(c, **d)
        return replace(c, **over) if over else c

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1)


def b_import(cfg: PrepConfig):
    """Make pipeline B's package (ppt) importable."""
    import sys
    if cfg.b_root not in sys.path:
        sys.path.insert(0, cfg.b_root)
