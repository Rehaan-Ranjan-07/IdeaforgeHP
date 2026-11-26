#!/usr/bin/env python3
"""Checks the repo against the mid-term submission guidelines.

    python3 scripts/check_guidelines.py [--base-ref origin/main] [--strict]

Default mode checks what must hold on every PR. --strict also requires every
mid-term artefact to exist and to be free of placeholders (run it before
packaging the ZIP). Exit 1 if any check fails.
"""
import argparse
import py_compile
import re
import subprocess
import sys
import tempfile
from pathlib import Path

SKIP_LEAK = ("kit/", "scripts/forbidden_terms.txt", ".github/")
BAD_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".tfw", ".ovr", ".tar",
           ".gz", ".zip", ".engine", ".plan", ".trt", ".onnx"}
MAX_BYTES = 5 * 1024 * 1024
NET_PATTERNS = [r"\bimport\s+requests\b", r"urllib\.request", r"\burlopen\b",
                r"http\.client", r"\bimport\s+socket\b", r"\bftplib\b",
                r"\bwget\b", r"\bcurl\b", r"hf_hub_download",
                r"snapshot_download", r"pip3?\s+install"]
REQUIRED_IGNORES = ["/map/", "*.tif", "/frozen/", "*.engine", "/dataset/",
                    "/runs/**/metadata.csv"]
STRICT_FILES = [
    "evidence/results.csv", "evidence/score.json", "evidence/runtime_profile.csv",
    "evidence/summary.json", "evidence/ablation_study.csv",
    "evidence/reproduce.sh", "container/Dockerfile", "DECLARATIONS.md",
]


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True,
                          text=True, check=True).stdout


def tracked(root):
    return [f for f in git(root, "ls-files").splitlines() if (root / f).is_file()]


def check_kit_untouched(root, base_ref):
    try:
        out = git(root, "diff", "--name-only", f"{base_ref}...HEAD", "--", "kit")
    except subprocess.CalledProcessError:
        return [f"kit: cannot diff against {base_ref} (fetch it, or pass --base-ref)"]
    return [f"kit/ must not change, but {f} differs from {base_ref}"
            for f in out.splitlines()]


def parse_env(path):
    env = {}
    for line in path.read_text().splitlines():
        m = re.match(r'^([A-Z0-9_]+)=(.*)$', line)
        if m:
            env[m.group(1)] = m.group(2).strip('"')
    return env


def check_dockerfile(root):
    df = root / "container" / "Dockerfile"
    if not df.exists():
        return ["container/Dockerfile is missing"]
    errs, text = [], df.read_text()
    froms = re.findall(r"^FROM\s+(\S+)(?:\s+AS\s+(\S+))?", text, re.M | re.I)
    stages = {s for _, s in froms if s}
    if not froms:
        errs.append("Dockerfile has no FROM")
    for img, _ in froms:
        if not (img == "${BASE_IMAGE}" or img.startswith("base-") or img in stages):
            errs.append(f"Dockerfile FROM {img}: must be built FROM the base image")
    m = re.search(r"^ARG\s+BASE_IMAGE=(\S+)", text, re.M)
    if not m or m.group(1) != "uav-geoloc-base:jp6-arm64":
        errs.append("Dockerfile ARG BASE_IMAGE must default to uav-geoloc-base:jp6-arm64")
    ve = root / "kit/base/versions.env"
    if ve.exists():
        env = parse_env(ve)
        for name, val in re.findall(r'^ARG\s+([A-Z0-9_]+)="?([^"\n]*)"?\s*$', text, re.M):
            if name in env and env[name] != val:
                errs.append(f"Dockerfile ARG {name} differs from kit/base/versions.env")
    for line in text.splitlines():
        if re.match(r"\s*(LABEL|USER)\b", line, re.I):
            errs.append(f"Dockerfile sets metadata ({line.strip()}): review for identity leaks")
    req = root / "container/requirements.txt"
    if req.exists():
        for line in req.read_text().splitlines():
            s = line.split("#")[0].strip()
            if s and not s.startswith("-") and "==" not in s:
                errs.append(f"requirements.txt: pin an exact version: {s}")
    return errs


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
        if f.startswith("kit/"):
            continue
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


def check_entrypoint(root):
    run = root / "code" / "run"
    if not run.exists():
        return ["code/run is missing"]
    errs = []
    if not (run.stat().st_mode & 0o111):
        errs.append("code/run is not executable")
    try:
        py_compile.compile(str(run), cfile=tempfile.mktemp(), doraise=True)
    except py_compile.PyCompileError as e:
        return errs + [f"code/run does not compile: {e.msg}"]
    try:
        r = subprocess.run([sys.executable, str(run), "serve"], input="filename\n",
                           capture_output=True, text=True, timeout=60)
        if r.returncode != 0:
            errs.append(f"code/run serve exited {r.returncode} on a header-only input")
        if not r.stdout.startswith("READY"):
            errs.append("code/run serve must print READY first on stdout")
        bad = [l for l in r.stdout.splitlines()[1:] if not l.startswith("RESULT,")]
        if bad:
            errs.append(f"code/run serve printed non-protocol stdout: {bad[0]!r}")
    except subprocess.TimeoutExpired:
        errs.append("code/run serve did not exit when stdin closed")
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


def check_shell(root, files):
    errs = []
    for f in files:
        if f.endswith(".sh"):
            r = subprocess.run(["bash", "-n", str(root / f)], capture_output=True, text=True)
            if r.returncode:
                errs.append(f"{f}: bash syntax error: {r.stderr.strip()}")
    return errs


def check_strict(root, files):
    errs = []
    for f in STRICT_FILES:
        if not (root / f).exists():
            errs.append(f"missing required artefact {f}")
    if not (list((root / "report").glob("*_midterm_design_note.pdf"))):
        errs.append("missing report/<team_code>_midterm_design_note.pdf")
    if not list((root / "evidence").glob("failure_analysis.*")):
        errs.append("missing evidence/failure_analysis.pdf or .md")
    for f in files:
        if f.startswith(("evidence/", "scripts/midterm_package", "DECLARATIONS")) or f == "code/run":
            if re.search(r"placeholder", (root / f).read_text(errors="ignore"), re.I):
                errs.append(f"{f}: still a placeholder")
    return errs


def run_all(root, base_ref, strict):
    files = tracked(root)
    results = {
        "kit untouched": check_kit_untouched(root, base_ref),
        "Dockerfile / base image": check_dockerfile(root),
        "no IIT identity leak": check_identity(root, files),
        "no data, weights or large files": check_data(root, files),
        "entry point protocol": check_entrypoint(root),
        "offline code": check_offline(root, files),
        "shell syntax": check_shell(root, files),
    }
    if strict:
        results["submission complete"] = check_strict(root, files)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ref", default="origin/main")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    a = ap.parse_args()
    results = run_all(Path(a.root), a.base_ref, a.strict)
    failed = 0
    for name, errs in results.items():
        print(f"[{'FAIL' if errs else ' ok '}] {name}")
        for e in errs:
            print(f"        - {e}")
        failed += bool(errs)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
