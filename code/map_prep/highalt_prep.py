"""High-altitude map preparation (the map side of pipelines/high_alt). code/preprocess runs it after the low-altitude steps:

    python -m map_prep.highalt_prep [--verify] [--force]

For every GeoTIFF under /data/map, in the order of common.serve_support.map_files (newest DateOfPass first; where two maps overlap the pipeline
reads the first):
  1. highalt_base_map.base_copy   a map finer than 0.56 m is averaged down to 0.56 m (<preprocess>/highalt/base/<name>.base.tif); a coarser one is used as it is
  2. highalt_map_cache.build      the hashed x2 / x4 / x8 copies of the file from step 1 and their manifest (<preprocess>/highalt/map_cache/)
and then writes <preprocess>/highalt/maps.json: the files the pipeline reads (step 1's output, in that order), which used_maps() returns.

Writes only under <preprocess>/highalt/. CPU only, no network, no manual step. Deterministic: plain k x k means, sorted scan order, no random numbers.
Resumable: a finished base copy is reused, a map whose cache verifies is skipped (--force rebuilds), and a partly written copy is never taken for a
finished one (copies are written under a temporary name; a cache manifest only exists once every copy is complete).
--verify re-hashes everything and changes nothing, which is what the pipeline does at start-up.
"""
import argparse
import json
import os
import sys
import time

from common import config                                        # noqa: E402
from common import serve_support as S                            # noqa: E402
from map_prep import highalt_map_cache as cache                  # noqa: E402
from map_prep.highalt_base_map import base_copy                  # noqa: E402

BASE_RES_M = 0.56          # every validated high-altitude run used maps at 0.56 m
MANIFEST_VERSION = 1


def out_dir():
    return os.path.join(config.PREPROCESS, "highalt")


def manifest_path():
    return os.path.join(out_dir(), "maps.json")


def used_maps():
    """The map files the high-altitude pipeline reads, in priority order (the first wins where maps overlap), as absolute paths.
    Raises FileNotFoundError when the preparation has not run."""
    with open(manifest_path(), encoding="utf-8") as fh:
        man = json.load(fh)
    if man.get("version") != MANIFEST_VERSION:
        raise ValueError(f"{manifest_path()}: version {man.get('version')} != {MANIFEST_VERSION}; run the preparation again")
    return [os.path.join(config.DATA_ROOT, m["used"]) for m in man["maps"]]


def _write_manifest(entries):
    man = dict(version=MANIFEST_VERSION, base_res_m=BASE_RES_M, maps=entries)
    tmp = manifest_path() + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(man, fh, indent=1, sort_keys=True)
    os.replace(tmp, manifest_path())


def prepare(maps, force=False, log=print):
    """Steps 1 and 2 for every map; returns the manifest entries."""
    entries = []
    for src in maps:
        t0 = time.time()
        used = base_copy(src, BASE_RES_M)
        valid = False
        if not force and cache.paths_for(used)[1].is_file():
            try:
                cache.verify(used, log=log)
                valid = True
                log(f"{used}: valid cache already there")
            except cache.CacheError as e:
                log(f"{used}: existing cache is not valid ({e}); rebuilding")
        if not valid:
            log(f"building map cache of {used} (levels {cache.LEVELS}) ...")
            cache.build(used, cache.LEVELS, log=log)
            cache.verify(used, log=log)
        log(f"{os.path.relpath(src, config.MAP)}: done in {time.time() - t0:.0f} s")
        entries.append(dict(source=os.path.relpath(src, config.MAP).replace(os.sep, "/"),
                            used=os.path.relpath(used, config.DATA_ROOT).replace(os.sep, "/")))
    return entries


def verify_all(log=print):
    for p in used_maps():
        cache.verify(p, log=log)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--verify", action="store_true", help="only re-hash an existing preparation")
    ap.add_argument("--force", action="store_true", help="rebuild the caches even where they verify")
    a = ap.parse_args(argv)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")      # CPU only: this step never needs a GPU
    if a.verify:
        verify_all()
        return 0
    maps = S.map_files(config.MAP)
    if not maps:
        raise SystemExit(f"no GeoTIFF under {config.MAP}")
    os.makedirs(out_dir(), exist_ok=True)
    _write_manifest(prepare(maps, force=a.force, log=lambda m: print(m, flush=True)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
