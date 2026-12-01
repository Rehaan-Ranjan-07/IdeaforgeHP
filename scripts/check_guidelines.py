#!/usr/bin/env python3
"""Checks what must hold on every PR (end-term rules: no data or weights in
git, offline code, shell syntax, identity terms). Exit 1 if any check fails.

    python3 scripts/check_guidelines.py
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

SKIP_LEAK = ("scripts/forbidden_terms.txt", ".github/")
BAD_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".tfw", ".ovr", ".tar",
           ".gz", ".zip", ".engine", ".plan", ".trt", ".onnx"}
MAX_BYTES = 5 * 1024 * 1024
# the only files committed from tools/freeze.py output (frozen/): the generated hashes, never the images
FROZEN_TRACKED = {"frozen/freeze.json", "frozen/FREEZE_VALUE.txt"}
NET_PATTERNS = [r"\bimport\s+requests\b", r"urllib\.request", r"\burlopen\b",
                r"http\.client", r"\bimport\s+socket\b", r"\bftplib\b",
                r"\bwget\b", r"\bcurl\b", r"hf_hub_download",
                r"snapshot_download", r"pip3?\s+install"]
REQUIRED_IGNORES = ["/map/", "*.tif", "*.engine", "/dataset/",
                    "/runs/**/metadata.csv", "/frozen/*"]


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True,
                          text=True, check=True).stdout


def tracked(root):
    return [f for f in git(root, "ls-files").splitlines() if (root / f).is_file()]


def check_identity(root, files):
    tf = root / "scripts/forbidden_terms.txt"
    pats = [re.compile(l.strip(), re.I) for l in tf.read_text().splitlines()
            if l.strip() and not l.startswith("#")] if tf.exists() else []
    errs = []
    for f in files:
        for p in pats:  # file names too
            if p.search(f):
                errs.append(f"{f}: file name matches forbidden term /{p.pattern}/")
        if f.startswith(SKIP_LEAK):
            continue
        try:
            text = (root / f).read_text(errors="ignore")
        except OSError:
            continue
        for i, line in enumerate(text.splitlines(), 1):
            for p in pats:
                if p.search(line):
                    errs.append(f"{f}:{i}: forbidden term /{p.pattern}/")
    return errs


def check_data(root, files):
    errs = []
    for f in files:
        p = root / f
        if Path(f).suffix.lower() in BAD_EXT and not f.startswith("docs/"):
            errs.append(f"{f}: images, maps, archives and engines must not be committed")
        if p.stat().st_size > MAX_BYTES:
            errs.append(f"{f}: larger than 5 MB (weights belong off-repo)")
        if f.startswith(("map/", "maps/", "dataset/", "data/")):
            errs.append(f"{f}: competition data must not be committed")
        if f.endswith(".csv") and "lat_gtruth" in p.read_text(errors="ignore")[:4000]:
            errs.append(f"{f}: carries ground truth (lat_gtruth)")
        if f.startswith("models/") and f not in ("models/.gitkeep", "models/README.md"):
            errs.append(f"{f}: weights are gitignored; do not track them")
    gi = root / ".gitignore"
    text = gi.read_text() if gi.exists() else ""
    for pat in REQUIRED_IGNORES:
        if pat not in text.splitlines():
            errs.append(f".gitignore lost the rule {pat}")
    return errs


def check_offline(root, files):
    errs = []
    for f in files:
        if not f.startswith("code/") or f.endswith((".md", ".txt")):
            continue
        for i, line in enumerate((root / f).read_text(errors="ignore").splitlines(), 1):
            if line.lstrip().startswith("#"):
                continue
            for pat in NET_PATTERNS:
                if re.search(pat, line):
                    errs.append(f"{f}:{i}: network/download use /{pat}/ (run is offline)")
    return errs


def check_entry(root, files):
    """Once code/ exists it needs an executable `run` (kit interface); an
    optional `preprocess` must be executable too. Frozen output is never tracked."""
    errs = []
    if any(f.startswith("code/") for f in files):
        for name, required in (("run", True), ("preprocess", False)):
            f = f"code/{name}"
            if f not in files:
                if required:
                    errs.append("code/run is missing (the entry point, run as `run serve`)")
            elif not os.access(root / f, os.X_OK):
                errs.append(f"{f}: not executable")
    for f in files:
        if f.startswith("kit/"):
            errs.append(f"{f}: the old local kit/ folder must not be committed (the vendored kit is organiser_kit/)")
        elif f.startswith("frozen/") and f not in FROZEN_TRACKED:
            errs.append(f"{f}: only the generated hashes ({', '.join(sorted(FROZEN_TRACKED))}) are committed from frozen/, "
                        "never the images or solution.tar")
    errs += check_freeze_record(root, files)
    return errs


def check_freeze_record(root, files):
    """When the generated hashes are committed they must be well formed and agree with each other, so that anyone holding the
    delivered frozen/ folder can verify it against the repo."""
    errs = []
    fj, fv = "frozen/freeze.json", "frozen/FREEZE_VALUE.txt"
    if fj not in files and fv not in files:
        return errs
    if (fj in files) != (fv in files):
        return [f"{fj} and {fv} must be committed together"]
    try:
        meta = json.loads((root / fj).read_text(encoding="utf-8"))
    except ValueError as exc:
        return [f"{fj}: not valid JSON ({exc})"]
    for key in ("solution_sha256", "image_digest", "base_chain_id", "storage_bytes"):
        if key not in meta:
            errs.append(f"{fj}: missing '{key}'")
    value = (root / fv).read_text(encoding="utf-8").strip()
    actual = hashlib.sha256((root / fj).read_bytes()).hexdigest()
    if value != actual:
        errs.append(f"{fv}: {value or '(empty)'} is not the sha256 of {fj} ({actual})")
    return errs


def check_shell(root, files):
    errs = []
    for f in files:
        if f.endswith(".sh"):
            r = subprocess.run(["bash", "-n", str(root / f)], capture_output=True, text=True)
            if r.returncode:
                errs.append(f"{f}: bash syntax error: {r.stderr.strip()}")
    return errs


def run_all(root):
    files = tracked(root)
    results = {
        "no IIT identity leak": check_identity(root, files),
        "no data, weights or large files": check_data(root, files),
        "offline code": check_offline(root, files),
        "entry points and frozen output": check_entry(root, files),
        "shell syntax": check_shell(root, files),
    }
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    a = ap.parse_args()
    results = run_all(Path(a.root))
    failed = 0
    for name, errs in results.items():
        print(f"[{'FAIL' if errs else ' ok '}] {name}")
        for e in errs:
            print(f"        - {e}")
        failed += bool(errs)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
