"""Load this folder's preprocessing inside another pipeline without module-name clashes.

Pipelines B and D have their own packages called `ppt` / `tirpp` (different versions). load() imports this folder's
`main`, `dem_block`, `thermal_prep`, `restormer_arch`, `ppt.*`, `tirpp.*` with this folder first on the path, keeps the
loaded modules (their functions hold their own globals), and puts the caller's modules of the same names back.

    from bridge import load            # after sys.path.insert(0, <this folder>)
    F = load(weights_dir=..., dem=..., dem_type="dsm")
    F.pp (the Preprocessor, built inside the isolated import so its lazy `restormer_arch` import resolves here),
    F.Window, F.R_nc_from_ps, F.rectify_maps, F.invert_map, F.INVERT_TOL_PX
Lazy imports left outside: tirpp.geometry's warper factory and tirpp.enhance's fill_invalid (paths the chain never takes).
"""
import importlib
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = ("main", "dem_block", "thermal_prep", "restormer_arch", "map_recover", "ppt", "tirpp")
_loaded = None


def _ours(name):
    return name in NAMES or name.split(".")[0] in ("ppt", "tirpp")


def load(**pp_kwargs):
    global _loaded
    if _loaded is not None:
        return _loaded
    saved = {k: v for k, v in sys.modules.items() if _ours(k)}
    for k in saved:
        del sys.modules[k]
    path0 = list(sys.path)                        # main.py inserts its own folder at import: restore the path exactly
    sys.path.insert(0, HERE)
    try:
        main = importlib.import_module("main")
        geom = importlib.import_module("ppt.geometry")
        rect = importlib.import_module("ppt.rectify")
        proc = importlib.import_module("ppt.procmap")
        demb = importlib.import_module("dem_block")
        importlib.import_module("restormer_arch")
        pp = main.Preprocessor(**pp_kwargs)
        mine = {k: v for k, v in sys.modules.items() if _ours(k)}
    finally:
        sys.path[:] = path0
        for k in [k for k in sys.modules if _ours(k)]:
            sys.modules.pop(k, None)
        sys.modules.update(saved)
    _loaded = types.SimpleNamespace(pp=pp, Preprocessor=main.Preprocessor, Window=rect.Window, R_nc_from_ps=geom.R_nc_from_ps,
                                    rectify_maps=rect.rectify_maps, invert_map=proc.invert_map,
                                    INVERT_TOL_PX=demb.INVERT_TOL_PX, modules=mine)
    return _loaded
