"""Build the vast.ai zips on the laptop (CPU only):   python code/vastai/make_zips.py [--only code|data]

zips/ideaforge_vastai_both_pipelines.zip     code/ (with vastai/zip_manifest.json), data/test_sets/, README.md, docs
zips/data/DATA_*.zip                         unpacked by vastai/setup.sh into /workspace/inputs/:
  existing (made by colab/make_zips.py, reused as they are):
    DATA_rajasthan_290_frames_raw16bit_png.zip              -> rajasthan_290_frames/
    DATA_rajasthan_satellite_map_2tiles_0p56m_fullres_2.5GB.zip -> rajasthan_map/tile_*/BAND.base*.tif
    DATA_rajasthan_DEM_copernicus_glo30_N26_N27_E071.zip    -> rajasthan_dem/
    DATA_changsha_satellite_map_ref-007_0p6m.zip            -> changsha_map/ref-007_0p6m.tif
  new (29 Nov 2026):
    DATA_changsha_360_frames_700_2000m_320x256_png.zip      -> changsha_360_frames/      (all 360 Changsha frames)
    DATA_rajasthan_210_frames_100_500m_2000plus_raw16bit_png.zip -> rajasthan_210_frames/ (178 at 100-500 m, 32 at 2000 m+)
    DATA_rajasthan_map_cache_x2x4x8.zip                     -> rajasthan_map/tile_*/map_cache/  (hashed map cache)
    DATA_changsha_map_cache_x2x4x8.zip                      -> changsha_map/map_cache/
vastai/zip_manifest.json lists every data zip with its size, SHA-256 and files; setup.sh checks the uploads against it.
The map caches must be built first:  python code/scripts/build_map_cache.py --map <the three maps>  (CPU).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
DESK = ROOT.parent
PIPE = DESK / "ideaforge_pipeline"
CHS = DESK / "changsha" / "cfog_scc_share"
ZIPS = ROOT / "zips"
DATA = ZIPS / "data"
CODE_ZIP = "ideaforge_vastai_both_pipelines.zip"
TOP = "ideaforge_vastai"
MAP1 = PIPE / "satellite_data/2684532111/ppt_derived/BAND.base.tif"
MAP2 = PIPE / "satellite_data/2684532121/ppt_derived/ppt_derived/BAND.base.relief.tif"
CMAP = CHS / "map/ref-007_0p6m.tif"
EXISTING = ["DATA_rajasthan_290_frames_raw16bit_png.zip", "DATA_rajasthan_satellite_map_2tiles_0p56m_fullres_2.5GB.zip",
            "DATA_rajasthan_DEM_copernicus_glo30_N26_N27_E071.zip", "DATA_changsha_satellite_map_ref-007_0p6m.zip"]
STORED = {".png", ".tif", ".zip"}


def frames(csv):
    import pandas as pd
    return list(pd.read_csv(ROOT / "data" / "test_sets" / csv).filename)


def cache_files(map_path: Path, arc_dir: str):
    sys.path.insert(0, str(CODE))
    from ppt.maps import cache
    d, man, outs = cache.paths_for(map_path)
    cache.verify(map_path)                      # never ship a cache that does not match its map
    return [(man, f"{arc_dir}/map_cache/{man.name}")] + [(p, f"{arc_dir}/map_cache/{p.name}") for p in outs.values()]


def new_data_zips():
    r210 = frames("rajasthan_178_frames_100_500m.csv") + frames("rajasthan_32_frames_2000plus.csv")
    return {
        "DATA_changsha_360_frames_700_2000m_320x256_png.zip":
            [(CHS / "data/frames320" / f, f"changsha_360_frames/{f}") for f in frames("changsha_360_disc5km.csv")],
        "DATA_rajasthan_210_frames_100_500m_2000plus_raw16bit_png.zip":
            [(PIPE / "data/test_rajasthan/images" / f, f"rajasthan_210_frames/{f}") for f in r210],
        "DATA_rajasthan_map_cache_x2x4x8.zip":
            cache_files(MAP1, "rajasthan_map/tile_2684532111") + cache_files(MAP2, "rajasthan_map/tile_2684532121"),
        "DATA_changsha_map_cache_x2x4x8.zip": cache_files(CMAP, "changsha_map"),
    }


def write_zip(path: Path, adds):
    missing = [str(s) for s, _ in adds if not Path(s).is_file()]
    if missing:
        sys.exit(f"missing source files for {path.name}: {missing[:3]} ({len(missing)} in all)")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with zipfile.ZipFile(tmp, "w", allowZip64=True) as z:
        for src, name in adds:
            comp = zipfile.ZIP_STORED if Path(src).suffix in STORED else zipfile.ZIP_DEFLATED
            z.write(src, name, compress_type=comp)
    tmp.replace(path)
    print(f"wrote {path} ({len(adds)} files, {path.stat().st_size / 2**20:.1f} MB)", flush=True)


def describe(path: Path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    with zipfile.ZipFile(path) as z:
        files = [i for i in z.infolist() if not i.is_dir()]
    return dict(bytes=path.stat().st_size, sha256=h.hexdigest(), files=len(files),
                tops=sorted({i.filename.split("/")[0] for i in files}))


def build_data():
    for name, adds in new_data_zips().items():
        write_zip(DATA / name, adds)
    man = {}
    for name in EXISTING + list(new_data_zips()):
        p = DATA / name
        if not p.is_file():
            sys.exit(f"missing {p} (the existing data zips come from colab/make_zips.py --only data)")
        man[name] = describe(p)
        print(f"  {name}: {man[name]['bytes'] / 2**20:.1f} MB, {man[name]['files']} files, sha256 {man[name]['sha256'][:12]}",
              flush=True)
    (CODE / "vastai" / "zip_manifest.json").write_text(json.dumps(dict(code_zip=CODE_ZIP, data=man), indent=1),
                                                         encoding="utf-8")
    print(f"wrote {CODE / 'vastai' / 'zip_manifest.json'}")


def build_code():
    if not (CODE / "vastai" / "zip_manifest.json").is_file():
        sys.exit("vastai/zip_manifest.json missing: run with --only data first")
    adds = [(p, f"{TOP}/code/{p.relative_to(CODE).as_posix()}") for p in sorted(CODE.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"]
    adds += [(p, f"{TOP}/data/test_sets/{p.name}") for p in sorted((ROOT / "data" / "test_sets").glob("*.csv"))]
    adds += [(ROOT / "README.md", f"{TOP}/README.md"),
             (ROOT / "design_decisions" / "fine_stage_settings.md", f"{TOP}/design_decisions/fine_stage_settings.md")]
    write_zip(ZIPS / CODE_ZIP, adds)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", choices=("code", "data"), default=None)
    a = ap.parse_args()
    if a.only in (None, "data"):
        build_data()
    if a.only in (None, "code"):
        build_code()


if __name__ == "__main__":
    main()
