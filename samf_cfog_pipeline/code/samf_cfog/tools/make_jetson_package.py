"""Builds D:\\ideaforge\\samf_cfog_jetson_package.zip: the code, JETSON_RUN.md, and the moved-start CSVs for the two
datasets (the same ones the Colab runs used: make_offset, 5 km, seed 0). Not included (too big, come from Drive): the
D1 checkpoint, the whitened index (make it with export_whitened_colab.ipynb), the maps, the frames.

    python tools/make_jetson_package.py
"""
import io
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[2]
code = R / "samf_cfog"
tmp = R / "samf_cfog_docs" / "_jetson_tmp"
tmp.mkdir(exist_ok=True)


def moved_starts(meta: pd.DataFrame, name):
    src = tmp / f"{name}_meta.csv"
    meta.to_csv(src, index=False)
    out = tmp / f"meta_off5000_s0_{name}.csv"
    subprocess.run([sys.executable, "-m", "pipeline.make_offset", "--meta", str(src), "--offset-m", "5000", "--seed", "0",
                    "--out", str(out)], cwd=code, check=True)
    return out


desert = pd.read_csv(R / "extracted/d1/images/metadata.csv").query("alt < 1000")
dah = pd.read_csv(io.BytesIO(zipfile.ZipFile(R / "dahisar/d1.zip").read("images/metadata.csv")))
csvs = [moved_starts(desert, "desert"), moved_starts(dah, "dahisar")]

skip = {"dem", "__pycache__", "results", ".pytest_cache"}
skip_files = {"REPORT.md", "NOTION_REPORT.md"}
out = R / "samf_cfog_jetson_package.zip"
n = 0
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(R / "samf_cfog_docs/JETSON_RUN.md", "JETSON_RUN.md")
    for c in csvs:
        z.write(c, f"data/{c.name}")
    for f in sorted(code.rglob("*")):
        rel = f.relative_to(code)
        if f.is_dir() or skip & set(rel.parts) or rel.as_posix() in skip_files or f.suffix in (".pyc", ".tif", ".npz", ".pth"):
            continue
        z.write(f, f"samf_cfog/{rel.as_posix()}")
        n += 1
print(n, "code files;", round(out.stat().st_size / 1024), "KB;", [len(pd.read_csv(c)) for c in csvs], "frames in the CSVs")
