"""Check at serve start-up that the low-altitude map artefacts exist (2.3.0; B's indexes are essential since 2.4.0).

The containers load what preprocessing wrote; they never build it (end-term guidelines 1.1 / 1.3: ideaForge runs
code/preprocess on the GPU server, then the containers on its output). Localizer.load() calls require() first: with all
essential artefacts present it loads and runs; with anything essential missing it raises a RuntimeError naming every
missing item (pipeline_low then answers no_match for every low-altitude frame). B is the second back-end (b_client.py).

Essential (all written by low_alt/preprocess.py; map_manifest.json is written last, so it marks a finished run):
    map_manifest.json        listing exactly the map files now in the map folder
    pyramid/<scene>_x{2..64}.tif + .done   every scene, every factor (CFOG reads them; without them a frame is far over 30 s)
    samf/tiles/L*.npz, cfga/tiles/L*.npz   both tile banks, the same number of levels
    whiten/                  the folder (a level gets a whitening file only with >= 3000 tiles, so files may be absent)
    B/ (2.4.0, only with B's back-end on: f2.json b.on, GEOLOC_LOW_B=0 skips it)   b_index.check: b_manifest.json for the current map
                             files; idx_d1/ and idx_cfga/ each with manifest.json, the shards of every size it lists, whiten_d1024.npz
                             with every size's mean and projection (low_alt/b_index.py builds them in code/preprocess)
Optional (a log line, never a stop): ladder/ (a speed-up).

Nothing heavy is imported here (see low_alt/__init__.py).
"""
import json
import os

from . import serve_support as S

ESSENTIAL_BANKS = ("samf", "cfga")


def _levels(d):
    """Return the sorted .npz file names in d, or [] if d is not a folder."""
    return sorted(f for f in os.listdir(d) if f.endswith(".npz")) if os.path.isdir(d) else []


def check(pre, map_dir, b_subdir="B"):
    """Return (missing essential, missing optional): two lists of readable items, both empty when everything is present.

    b_subdir None means B's back-end is off and its indexes are not checked; otherwise they are essential (2.4.0,
    b_index.check)."""
    missing, optional = [], []
    maps = S.map_files(map_dir)
    if not maps:
        missing.append(f"map GeoTIFFs under {map_dir}")
    man_path = os.path.join(pre, "map_manifest.json")
    if not os.path.isfile(man_path):
        missing.append(f"{man_path} (code/preprocess did not finish here)")
    else:
        try:
            man = json.load(open(man_path))
            built = sorted(man.get("map_files") or [])
        except (OSError, ValueError, AttributeError) as e:
            missing.append(f"{man_path} readable ({type(e).__name__}: {e})")
        else:
            now = sorted(os.path.relpath(m, map_dir) for m in maps)
            if built != now:
                missing.append(f"artefacts for the current map files: built for {built}, {map_dir} has {now}")
    pyr = os.path.join(pre, "pyramid")
    gaps = [os.path.basename(q) for m in maps for f in S.PYRAMID_FACTORS
            for q in [S.pyramid_path(m, f, map_dir, pyr)] if not (os.path.exists(q) and os.path.exists(q + ".done"))]
    if gaps:
        missing.append(f"{len(gaps)} pyramid cop{'y' if len(gaps) == 1 else 'ies'} in {pyr} ({', '.join(gaps[:4])}"
                       f"{', ...' if len(gaps) > 4 else ''})")
    n = {}
    for b in ESSENTIAL_BANKS:
        d = os.path.join(pre, b, "tiles")
        n[b] = len(_levels(d))
        if not n[b]:
            missing.append(f"tile bank {d}/L*.npz")
    if all(n.values()) and len(set(n.values())) > 1:
        missing.append(f"tile banks with the same levels (samf {n['samf']}, cfga {n['cfga']})")
    if not os.path.isdir(os.path.join(pre, "whiten")):
        missing.append(f"{os.path.join(pre, 'whiten')}/")
    if not os.path.isdir(os.path.join(pre, "ladder")):
        optional.append(f"{os.path.join(pre, 'ladder')}/ (CFOG reads the map pyramid instead)")
    if b_subdir:
        from . import b_index
        missing.extend(b_index.check(pre, map_dir, b_subdir))
    return missing, optional


def require(pre, map_dir, log=print, b_subdir="B"):
    """Raise RuntimeError listing every missing essential artefact and log the missing optional ones; return None when
    serve can run."""
    missing, optional = check(pre, map_dir, b_subdir)
    for o in optional:
        log(f"optional artefact missing: {o}")
    if missing:
        raise RuntimeError(f"low_alt map artefacts missing in {pre}: " + "; ".join(missing)
                           + ". Serve does not build them: run code/preprocess on this map first")
    log(f"low_alt map artefacts present in {pre}")
