"""Builds D:\\ideaforge\\samf_cfog_v3_package.zip: the pipeline code, the Colab notebooks, and the reports in
D:\\ideaforge\\samf_cfog_docs (PIPELINE_REPORT.md, TESTS_REPORT.md, RETRIEVAL_PROBLEM.md).
Run tools/make_notebook.py first (it rebuilds samf_cfog_code.zip and the desert notebook).

    python tools/make_package.py
"""
import zipfile
from pathlib import Path

R = Path(__file__).resolve().parents[2]
out = R / "samf_cfog_v3_package.zip"
code = R / "samf_cfog"
skip = {"dem", "__pycache__", "results", ".pytest_cache"}
skip_files = {"REPORT.md", "NOTION_REPORT.md"}
n = 0
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for d in ("PIPELINE_REPORT.md", "TESTS_REPORT.md", "RETRIEVAL_PROBLEM.md"):
        z.write(R / "samf_cfog_docs" / d, d)
    for f in sorted(code.rglob("*")):
        rel = f.relative_to(code)
        if f.is_dir() or skip & set(rel.parts) or rel.as_posix() in skip_files or f.suffix in (".pyc", ".tif", ".npz", ".pth"):
            continue
        z.write(f, f"samf_cfog/{rel.as_posix()}")
        n += 1
    for nb in ("samf_cfog_colab.ipynb", "dahisar_A_index_colab.ipynb", "dahisar_B_pipeline_colab.ipynb"):
        z.write(R / nb, f"notebooks/{nb}")
    z.write(R / "samf_cfog_code.zip", "colab_upload/samf_cfog_code.zip")
names = zipfile.ZipFile(out).namelist()
print(n, "code files;", round(out.stat().st_size / 1024), "KB;", [x for x in names if not x.startswith("samf_cfog/")])
