#!/usr/bin/env python3
"""Stage the team folder that the kit's tools/freeze.py packs: <out>/code (from this repo) + <out>/models (a models folder).

    python3 stage_submission.py --models <models dir> --out <team folder> [--link]    # stage
    python3 stage_submission.py --models <models dir> --check-only                   # verify only, write nothing
    python3 stage_submission.py --models <models dir> --out <team folder> --dry-run  # all checks + the plan, write nothing
    options: --code <dir> (default: ../code next to this script), --exclude <glob> (repeatable, path under models/),
             --no-hash (sizes only), --strict (a reference-hash mismatch is an error), --limit N (stage only N model
             files: exercises the copy path, the result is NOT freezable), --force (replace an earlier <out>/code, models)

What it checks (container_jetson/SUBMISSION_CHECKLIST.md gives the rule behind each item):
- code/: `run` and `preprocess` exist, start with `#!` and are executable (freeze.py EXECUTABLES; SPEC 1 and 4); the
  files both pipelines import and their JSON configs exist and parse; no TensorRT engine (.engine/.plan/.trt).
- models/: every file the code loads, with its size and SHA-256. A hash pinned in the code or the docs ("pinned") must
  match; a hash recorded from the copy used in the team's Pokhran end-to-end runs ("reference") only warns, because a
  retrained model is a legitimate change (--strict makes it an error). Optional files are reported, not required.
- the team folder: no preprocess/ (SPEC 4: never handed over), no frozen/ (freeze.py refuses to overwrite it).
- sizes: code/ + models/ = the files of solution.tar; freeze.py has no size limit, the total is storage (tie-breaker 2).

What it copies: code/ without __pycache__, *.pyc/*.pyo, .pytest_cache, .ipynb_checkpoints, .git, .DS_Store, logs and
test outputs; models/ without the same strays and without --exclude matches. Symlinks are resolved (freeze.py stores
symlinks as the files they point to, and a symlink that leaves the folder breaks inside the container mount).
With --link, files are hard-linked (same file system only; else copied, and the report says so). A hard link shares the
file with the source: do not edit staged files in place. The script never writes, renames or chmods anything in the
source folders. Python 3.8+, standard library only.
"""
import argparse
import fnmatch
import hashlib
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CODE = os.path.normpath(os.path.join(HERE, "..", "code"))

# freeze.py STRAY (warned about, frozen if present) plus caches and test outputs that must not reach solution.tar.
STRAY_DIRS = {"__pycache__", ".git", ".ipynb_checkpoints", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".claude",
              "runs", "outputs"}
STRAY_FILES = {".DS_Store", "Thumbs.db"}
STRAY_SUFFIXES = (".pyc", ".pyo", ".log")
ENGINE_SUFFIXES = (".engine", ".plan", ".trt")   # SPEC 3/4: built at start-up under /tmp; this team ships none
GB = 1e9

# ---------------------------------------------------------------------------------------------------- code/
EXECUTABLES = ("run", "preprocess")              # freeze.py EXECUTABLES = ("code/run", "code/preprocess")
CODE_REQUIRED = (
    "altitude_router.py", "pipeline_high.py", "pipeline_low.py",
    "high_alt/__init__.py", "high_alt/common/__init__.py", "high_alt/image_proc/__init__.py",
    "high_alt/image_proc/restormer_arch.py", "high_alt/image_proc/thermal_prep.py",
    "high_alt/map_prep/__init__.py", "high_alt/map_prep/prepare.py", "high_alt/runner/__init__.py", "high_alt/runner/serve.py",
    "low_alt/__init__.py", "low_alt/config.py", "low_alt/locate.py", "low_alt/preprocess.py", "low_alt/b_index.py",
    "low_alt/b_client.py", "low_alt/prep_v2.py", "low_alt/samf_embed.py", "low_alt/configa_dinov2_embed.py",
    "low_alt/matchers/__init__.py", "low_alt/matchers/minima_eloftr.py",
    "low_alt/constants.json", "low_alt/f2.json", "low_alt/speed.json", "low_alt/rule/frozen_R2na_x3.json",
    "low_alt/third_party/final_prep/bridge.py", "low_alt/third_party/newprep/thermal/camera_maps.npz",
    "low_alt/third_party/samf/model/network.py", "low_alt/third_party/samf_d1/samf_d1_embed.py",
    "low_alt/third_party/samf_d1/dinov2-base/config.json", "low_alt/third_party/b_backend/worker.py",
    "low_alt/third_party/uav_pipeline",
)
# The code vendors the DINOv2 hub code from this folder on (user's low_alt 2.4.2 work); then the models checkout is unused.
CODE_DINOV2_HUB = "low_alt/third_party/dinov2_hub/hubconf.py"

# ---------------------------------------------------------------------------------------------------- models/
# need: "yes" = required by the default settings; "opt" = optional (feature off without it); "legacy" = only with
# GEOLOC_LOW_MODE=legacy. pin: "pinned" (hash given in the code / docs: must match) or "reference" (hash of the
# Pokhran end-to-end copy: warn on mismatch). Sizes and hashes from /run/media/spandan/SANDISK SSD/pokhran_e2e/models.
MODEL_FILES = (
    dict(rel="high_alt/weights/camera_maps.npz", need="yes", size=597143, pin="pinned",
         sha="ebedd7fc7167aeab553b56c58e48f3a7be713fcf67db3e8f32a25696983cc00f",
         by="high_alt image_proc/__init__.py:113 via runner/serve.py:365 (serve)",
         note="same bytes as the vendored code/low_alt/third_party/newprep/thermal/camera_maps.npz (prep_v2.py:325)"),
    dict(rel="high_alt/weights/restormer_thermal_merged.pth", need="yes", size=92293343, pin="pinned",
         sha="3ae8c1d16c9a1230700fd13d46db67c8cc927b1fb8be06cffaaca74233d15f0d",
         by="high_alt image_proc/__init__.py:113 via runner/serve.py:365 (serve)",
         note="neuron-pruned Restormer (README); byte-identical to low_alt/thermal/restormer_thermal_merged.pth"),
    dict(rel="low_alt/thermal/restormer_thermal_merged.pth", need="yes", size=92293343, pin="pinned",
         sha="3ae8c1d16c9a1230700fd13d46db67c8cc927b1fb8be06cffaaca74233d15f0d",
         by="low_alt locate.py:149 -> prep_v2.py:320-333 (D); b_index.py:56 (B worker, serve and preprocess)",
         note="duplicate of the high_alt copy: 92 MB counted twice in storage until the code reads one path"),
    dict(rel="low_alt/samf_d1/D1bestmodel.pth", need="yes", size=598910745, pin="reference",
         sha="b761b3b556a9a6bc86d6009978050096171abd906eeb4f56275b8f3e45988299",
         by="low_alt samf_embed.py:151 (D, f2.json samf=d1; serve + preprocess q02_tiles); b_index.py:51 (B)"),
    dict(rel="low_alt/configA/ckpt_best.pth", need="yes", size=9360338, pin="reference",
         sha="8020d54fa82ba09d3fa084ddabe4c85d8082f09c3acca5800ab39526bb995a14",
         by="low_alt locate.py:151 + configa_dinov2_embed.py (D); preprocess.py:56; b_index.py:55 (B)"),
    dict(rel="low_alt/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth", need="yes", size=346378731, pin="reference",
         sha="0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73",
         by="DINOv2 hubconf (pretrained=True) under TORCH_HOME=<models>/low_alt/torch: locate.py:150, preprocess.py:56, "
            "b_index.py:63; base of Config A"),
    dict(rel="low_alt/minima/weights/minima/minima_eloftr.ckpt", need="yes", size=64369865, pin="reference",
         sha="535dabbe4f8c89640526bcf0253b9ccf0941d268f0c9afc1084aa3dd8a26dc64",
         by="low_alt matchers/minima_eloftr.py:17,31 (X3 matcher, constants.json x3.matcher; serve)"),
    dict(rel="low_alt/samf/samf_best_model.pth", need="legacy", size=355953728, pin="pinned",
         sha="61c7d1c3e0be47f76a9c64579212e478ab6d703cbfe4d34099048eb6948229b7",
         by="low_alt samf_embed.py:108 (paper SAMF): only GEOLOC_LOW_MODE=legacy; F'' (f2.json samf=d1) uses D1",
         note="pinned prefix 61c7d1c3e0be47f7 (third_party/VENDORED.md:40); 356 MB of storage if shipped"),
    dict(rel="low_alt/samf/tad_x2_epoch13.pth", need="opt", size=None, pin=None, sha=None,
         by="low_alt uav_query.py:76: only with GEOLOC_TAD on (f2.json and constants.json set it off)"),
)
# Folders checked by their marker files (code checkouts; their bytes are not pinned).
MODEL_DIRS = (
    dict(rel="low_alt/torch/hub/facebookresearch_dinov2_main", need="yes",
         markers=("hubconf.py", "dinov2/hub/backbones.py", "dinov2/hub/cell_dino", "dinov2/hub/xray_dino",
                  "dinov2/hub/dinotxt.py", "dinov2/layers/attention.py"),
         by="configa_dinov2_embed.py:41-44 and b_backend/.../embedders.py:139-142: torch.hub.load(<dir>, source='local'); "
            "hubconf.py imports every dinov2.hub submodule, so keep dinov2/ whole",
         unless=CODE_DINOV2_HUB),
    dict(rel="low_alt/minima/repos/EfficientLoFTR", need="yes",
         markers=("src/loftr/__init__.py", "src/loftr/loftr.py", "src/loftr/utils/full_config.py"),
         contains=("src/loftr/__init__.py", ("full_default_cfg", "reparameter")),
         by="matchers/minima_eloftr.py:16,25-26: sys.path + `from src.loftr import LoFTR, full_default_cfg, reparameter` "
            "(upstream zju3dv/EfficientLoFTR at ffd4a46, Apache-2.0)"),
)
DEM_DIR = "dem"   # high_alt runner/serve.py:239-246 find_dem, low_alt config.py:29 + locate.py:157-161; optional


class Report:
    def __init__(self):
        self.errors, self.warnings = [], []

    def err(self, msg):
        self.errors.append(msg)
        print("ERROR  ", msg)

    def warn(self, msg):
        self.warnings.append(msg)
        print("WARNING", msg)

    @staticmethod
    def ok(msg):
        print("ok     ", msg)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def is_stray(name, is_dir):
    if is_dir:
        return name in STRAY_DIRS
    return name in STRAY_FILES or name.endswith(STRAY_SUFFIXES)


def walk_files(root, excludes=()):
    """Return ([(relative path, real path)] of the files to stage under root, [skipped relative paths]).

    Symlinks are followed and resolved; strays and --exclude matches are skipped."""
    seen = set()
    skipped = []
    out = []
    for dirpath, dirs, names in os.walk(root, followlinks=True):
        real = os.path.realpath(dirpath)
        if real in seen:            # symlink loop
            dirs[:] = []
            continue
        seen.add(real)
        rel_dir = os.path.relpath(dirpath, root)
        keep = []
        for d in sorted(dirs):
            rel = os.path.normpath(os.path.join(rel_dir, d))
            if is_stray(d, True) or any(fnmatch.fnmatch(rel, p) for p in excludes):
                skipped.append(rel + "/")
            else:
                keep.append(d)
        dirs[:] = keep
        for n in sorted(names):
            rel = os.path.normpath(os.path.join(rel_dir, n))
            src = os.path.join(dirpath, n)
            if is_stray(n, False) or any(fnmatch.fnmatch(rel, p) for p in excludes):
                skipped.append(rel)
                continue
            if not os.path.exists(src):
                skipped.append(rel + " (broken symlink)")
                continue
            out.append((rel, os.path.realpath(src)))
    return out, skipped


def check_code(code, rep):
    print(f"\n== code/  {code}")
    if not os.path.isdir(code):
        rep.err(f"code folder {code} not found")
        return
    for name in EXECUTABLES:
        p = os.path.join(code, name)
        if not os.path.isfile(p):
            rep.err(f"code/{name} not found (SPEC 1: entry point `run`; SPEC 4: `preprocess`)")
            continue
        with open(p, "rb") as f:
            shebang = f.readline().strip()
        if not shebang.startswith(b"#!"):
            rep.err(f"code/{name} has no #! line")
        if not os.access(p, os.X_OK):
            rep.err(f"code/{name} is not executable (git keeps 100755; restore with `git checkout -- code/{name}`)")
        else:
            rep.ok(f"code/{name} executable, {shebang.decode(errors='replace')}")
    missing = [r for r in CODE_REQUIRED if not os.path.exists(os.path.join(code, r))]
    for r in missing:
        rep.err(f"code/{r} missing")
    if not missing:
        rep.ok(f"{len(CODE_REQUIRED)} required code files and folders present")
    for dirpath, dirs, names in os.walk(code):
        for n in names:
            if n.endswith(".json"):
                p = os.path.join(dirpath, n)
                try:
                    with open(p, encoding="utf-8") as f:
                        json.load(f)
                except (OSError, ValueError) as e:
                    rep.err(f"{os.path.relpath(p, code)} does not parse as JSON: {e}")
            if n.endswith(ENGINE_SUFFIXES):
                rep.err(f"TensorRT engine in code/: {os.path.relpath(os.path.join(dirpath, n), code)}")
        for d in dirs:
            if d in STRAY_DIRS:
                rep.ok(f"skipped when staging: {os.path.relpath(os.path.join(dirpath, d), code)}/")


def check_models(models, code, rep, do_hash, strict, excludes):
    print(f"\n== models/  {models}")
    if not os.path.isdir(models):
        rep.err(f"models folder {models} not found")
        return
    excluded = lambda rel: any(fnmatch.fnmatch(rel, p) for p in excludes)   # noqa: E731
    for m in MODEL_FILES:
        rel, need = m["rel"], m["need"]
        p = os.path.join(models, rel)
        if excluded(rel):
            (rep.err if need == "yes" else rep.ok)(f"{rel}: excluded by --exclude ({need})")
            continue
        if not os.path.isfile(p):
            if need == "yes":
                rep.err(f"{rel} missing (required; {m['by']})")
            else:
                rep.ok(f"{rel} absent ({'legacy mode only' if need == 'legacy' else 'optional'}; {m['by']})")
            continue
        size = os.path.getsize(p)
        bad = rep.err if (m["pin"] == "pinned" or strict) else rep.warn
        if m["size"] is not None and size != m["size"]:
            bad(f"{rel}: size {size} != {m['size']} ({m['pin']})")
        digest = sha256(p) if (do_hash and m["sha"]) else None
        if digest and digest != m["sha"]:
            bad(f"{rel}: sha256 {digest} != {m['pin']} {m['sha']}")
        elif digest or m["sha"] is None or not do_hash:
            tag = f"sha256 {digest[:16]}... {m['pin']} match" if digest else ("size only (--no-hash)" if m["sha"] else "no hash")
            rep.ok(f"{rel}: {size / 1e6:.1f} MB, {tag} [{need}]")
    for m in MODEL_DIRS:
        rel = m["rel"]
        d = os.path.join(models, rel)
        if m.get("unless") and os.path.exists(os.path.join(code, m["unless"])):
            rep.ok(f"{rel}/ not needed: the code vendors {m['unless']}")
            continue
        if excluded(rel):
            rep.err(f"{rel}/: excluded by --exclude (required)")
            continue
        miss = [x for x in m["markers"] if not os.path.exists(os.path.join(d, x))]
        if miss:
            rep.err(f"{rel}/ incomplete or missing: {', '.join(miss)} ({m['by']})")
            continue
        if m.get("contains"):
            f, words = m["contains"]
            with open(os.path.join(d, f), encoding="utf-8", errors="replace") as fh:
                text = fh.read()
            absent = [w for w in words if w not in text]
            if absent:
                rep.err(f"{rel}/{f} does not define {', '.join(absent)} (wrong EfficientLoFTR revision?)")
                continue
        n = sum(len(fs) for _, _, fs in os.walk(d))
        rep.ok(f"{rel}/: {n} files, markers present [{m['need']}]")
    dem = os.path.join(models, DEM_DIR)
    tiles = sorted(f for f in (os.listdir(dem) if os.path.isdir(dem) else []) if f.lower().endswith((".tif", ".tiff")))
    if tiles:
        rep.ok(f"dem/: {len(tiles)} tile(s): {', '.join(tiles)} -- they must cover the RELEASED map region "
               "(tools/map_preprocessing/preprocess_map.py --map <map> --no-cache, before the freeze)")
    else:
        rep.warn("dem/ has no .tif tiles: both pipelines then run without the DEM gate (optional, but measured with it)")
    for dirpath, dirs, names in os.walk(models, followlinks=True):
        for n in names:
            if n.endswith(ENGINE_SUFFIXES):
                rep.err(f"TensorRT engine in models/: {os.path.relpath(os.path.join(dirpath, n), models)} "
                        "(none is used; engines belong under /tmp at start-up)")
        for d in dirs:
            if d in STRAY_DIRS:
                rep.warn(f"models/{os.path.relpath(os.path.join(dirpath, d), models)}/ is a cache or VCS folder: "
                         "skipped when staging, but freeze.py would pack it from an unstaged folder")


def inside(a, b):
    """True if real path a is b or below b."""
    a, b = os.path.realpath(a), os.path.realpath(b)
    return a == b or a.startswith(b.rstrip(os.sep) + os.sep)


def stage(code, models, out, link, dry, limit, force, excludes, rep):
    print(f"\n== stage -> {out}{'  (dry run: nothing is written)' if dry else ''}")
    for src in (code, models):
        if inside(out, src) or inside(src, out):
            rep.err(f"--out {out} overlaps the source folder {src}: choose a separate team folder")
            return None
    if os.path.isdir(os.path.join(out, "preprocess")):
        rep.err(f"{out}/preprocess exists: preprocess/ is never handed over (SPEC 4); move it out of the team folder")
    if os.path.exists(os.path.join(out, "frozen")):
        rep.warn(f"{out}/frozen exists: freeze.py refuses to overwrite it; move it aside (for example to frozen_6dec/)")
    for sub in ("code", "models"):
        d = os.path.join(out, sub)
        if os.path.lexists(d) and (os.path.islink(d) or os.listdir(d)):
            if not force:
                rep.err(f"{d} already exists and is not empty: give --force to replace it, or another --out")
            elif not dry:
                print(f"--force: removing the earlier staged {d}")
                os.unlink(d) if os.path.islink(d) else shutil.rmtree(d)
    if rep.errors:
        return None
    code_files, code_skipped = walk_files(code)
    model_files, model_skipped = walk_files(models, excludes)
    for rel in code_skipped:
        print(f"skip   code/{rel}")
    for rel in model_skipped:
        print(f"skip   models/{rel}")
    if limit is not None:
        model_files = sorted(model_files, key=lambda x: os.path.getsize(x[1]))[:limit]
        rep.warn(f"--limit {limit}: only {len(model_files)} model files are staged; this team folder is NOT freezable")
    linked = copied = 0
    sizes = {"code": 0, "models": 0}
    first_fallback = None
    for top, files in (("code", code_files), ("models", model_files)):
        for rel, src in files:
            sizes[top] += os.path.getsize(src)
            if dry:
                continue
            dst = os.path.join(out, top, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if link:
                try:
                    os.link(src, dst)
                    linked += 1
                    continue
                except OSError as e:
                    first_fallback = first_fallback or f"{e.strerror} ({src})"
            shutil.copy2(src, dst)                  # copy2 keeps the mode bits, so run/preprocess stay executable
            copied += 1
    if dry:
        same_fs = None
        if link:
            probe = out if os.path.isdir(out) else os.path.dirname(os.path.abspath(out))
            same_fs = all(os.stat(probe).st_dev == os.stat(s).st_dev for s in (code, models))
        rep.ok(f"plan: {len(code_files)} code files, {len(model_files)} model files"
               + ("" if not link else f"; hard links {'possible' if same_fs else 'NOT possible (other file system): files would be copied'}"))
    else:
        rep.ok(f"staged: {linked} hard-linked, {copied} copied")
        if link and first_fallback:
            rep.warn(f"--link fell back to copying (first: {first_fallback})")
        for name in EXECUTABLES:
            p = os.path.join(out, "code", name)
            if not os.access(p, os.X_OK):
                rep.err(f"staged code/{name} is not executable (the team folder's file system drops mode bits? use ext4)")
        man = dict(staged=time.strftime("%Y-%m-%dT%H:%M:%S%z"), code=os.path.realpath(code), models=os.path.realpath(models),
                   link=link, limit=limit, excludes=list(excludes), bytes=sizes,
                   files={f"{t}/{r}": os.path.getsize(s) for t, fl in (("code", code_files), ("models", model_files)) for r, s in fl})
        with open(os.path.join(out, "stage_manifest.json"), "w", encoding="utf-8") as f:   # team root: not frozen
            json.dump(man, f, indent=1, sort_keys=True)
        if limit is not None:
            with open(os.path.join(out, "STAGED_PARTIAL.txt"), "w", encoding="utf-8") as f:
                f.write(f"Staged with --limit {limit}: models/ is incomplete. Do not freeze this folder.\n")
    return sizes, model_files


def size_report(sizes, model_files, out):
    total = sizes["code"] + sizes["models"]
    print("\n== size (the files of solution.tar)")
    print(f"code/ {sizes['code'] / 1e6:.1f} MB | models/ {sizes['models'] / GB:.2f} GB | total {total / GB:.2f} GB")
    for rel, src in sorted(model_files, key=lambda x: -os.path.getsize(x[1]))[:6]:
        print(f"   {os.path.getsize(src) / 1e6:8.1f} MB  models/{rel}")
    print("freeze.py applies no size limit. Storage (tie-breaker 2, SPEC 5) = Jetson image layers above the base "
          "+ code/ + models/ + the organisers' preprocess output; the GPU-server image does not count.")
    if out:
        probe = out if os.path.isdir(out) else os.path.dirname(os.path.abspath(out))
        if os.path.isdir(probe):
            free = shutil.disk_usage(probe).free
            print(f"free space at {probe}: {free / GB:.1f} GB (freeze writes solution.tar + a full `docker save` of each image "
                  "into <team>/frozen/ before it strips the base layers: see build_and_freeze_jetson.sh)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", required=True, help="models folder to verify / stage (read only)")
    ap.add_argument("--out", help="team folder to write: <out>/code, <out>/models")
    ap.add_argument("--code", default=DEFAULT_CODE, help=f"code folder (default {DEFAULT_CODE})")
    ap.add_argument("--link", action="store_true", help="hard-link instead of copying (falls back to a copy per file)")
    ap.add_argument("--check-only", action="store_true", help="verify code/ and the models folder; write nothing")
    ap.add_argument("--dry-run", action="store_true", help="all checks and the staging plan; write nothing")
    ap.add_argument("--exclude", action="append", default=[], metavar="GLOB",
                    help="leave out paths under models/ matching GLOB (fnmatch on the relative path), repeatable")
    ap.add_argument("--no-hash", action="store_true", help="check sizes only (fast)")
    ap.add_argument("--strict", action="store_true", help="a reference-hash or size mismatch is an error")
    ap.add_argument("--limit", type=int, help="stage only the N smallest model files (copy-path test; not freezable)")
    ap.add_argument("--force", action="store_true", help="replace an earlier <out>/code and <out>/models")
    a = ap.parse_args()
    if not a.check_only and not a.out:
        ap.error("give --out (or --check-only)")
    code, models = os.path.abspath(a.code), os.path.abspath(a.models)
    rep = Report()
    check_code(code, rep)
    check_models(models, code, rep, not a.no_hash, a.strict, a.exclude)
    if a.check_only:
        files, _ = walk_files(models, a.exclude)
        cfiles, _ = walk_files(code)
        size_report({"code": sum(os.path.getsize(s) for _, s in cfiles),
                     "models": sum(os.path.getsize(s) for _, s in files)}, files, None)
    elif not rep.errors or a.dry_run:
        res = stage(code, models, os.path.abspath(a.out), a.link, a.dry_run, a.limit, a.force, a.exclude, rep)
        if res:
            size_report(res[0], res[1], os.path.abspath(a.out))
    else:
        print("\nnot staged: fix the errors above first")
    print(f"\n{'CHECK' if a.check_only else 'DRY RUN' if a.dry_run else 'STAGE'} "
          f"{'FAILED' if rep.errors else 'OK'}: {len(rep.errors)} error(s), {len(rep.warnings)} warning(s)")
    if not rep.errors and not a.check_only and not a.dry_run and a.limit is None:
        print(f"next: python3 <kit>/tools/freeze.py {a.out} --image team5624-jetson:<tag> --image-x86 team5624-gpu:<tag> "
              "--team 5624 --public-datasets \"...\"")
    return 1 if rep.errors else 0


if __name__ == "__main__":
    sys.exit(main())
