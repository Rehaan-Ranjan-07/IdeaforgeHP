#!/usr/bin/env python3
"""Freeze your submission before the evaluation (after the map release).

    python3 freeze.py myteam/ --image myteam:final --team 42 [--preprocess-image myteam:prep] \\
        [--public-datasets "Copernicus DEM GLO-30; OSM"] [--preprocess-hardware "1x RTX 4090, 64 GB RAM"]
    python3 freeze.py myteam/ --check [FREEZE_VALUE]
    python3 freeze.py --check-base [IMAGE]

The first form writes myteam/frozen/:
    solution.tar           code/, models/ and preprocess/ (symlinks stored as the files they point to)
    image.tar              docker save of --image
    preprocess_image.tar   docker save of --preprocess-image, only if it is a different image
    freeze.json            the sha256 of solution.tar, the digest of each image, the storage
                           and your declarations
Then it prints the freeze value: the sha256 of freeze.json. Submit this
value before the freeze deadline.

frozen/ is your complete submission. Do not change it. Back it up (copy
the folder to a second disk). You cannot make it again, because a rebuilt
image almost always gets a different digest. Test it with
    python3 harness/evaluate.py --submission myteam/ --map map/ --dataset dataset/
Then hand over frozen/.

--check makes sure that frozen/ is complete and unchanged. If you give a
value, it also compares frozen/ with this value. The evaluation does the
same check.

--check-base makes sure that IMAGE (default: the base tag) is the
published base, or is built FROM it. Run it after `docker load` of the
base tar. Your team image must be built FROM the published base
(base/published.json): the freeze and the evaluation check its layers.

The image digest is the digest of the image config in image.tar. It is the
same on all machines and in all Docker image stores. Also, `docker load`
refuses a tar whose layers do not match this digest. The storage counts
the uncompressed size of the layers above the base, which is also the same
in all image stores. The script uses only the standard library. The first
form and --check-base need the docker CLI.
"""
import argparse
import gzip
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import time

DEFAULT_BASE = "uav-geoloc-base:jp6-arm64"
PUBLISHED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "base", "published.json")
FROZEN = "frozen"
SOLUTION = "solution.tar"
FOLDERS = ("code", "models", "preprocess")
EXECUTABLES = ("code/run", "code/preprocess")
IMAGE_TARS = (("image_digest", "image.tar"), ("preprocess_image_digest", "preprocess_image.tar"))
STRAY = {"__pycache__", ".git", ".ipynb_checkpoints", ".pytest_cache", ".DS_Store", "Thumbs.db"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tar_digest(path):
    """Image digest (config digest) of a `docker save` tar."""
    with tarfile.open(path) as t:
        cfg = json.loads(t.extractfile("manifest.json").read())[0]["Config"]
    # "blobs/sha256/<hex>" (Docker 25+) or "<hex>.json" (older)
    return "sha256:" + os.path.basename(cfg).split(".")[0]


# ---- The published base (base/published.json)
# The base is identified by its content, not by a tag or an image ID: the
# chain ID of its layer diff_ids. A diff_id is the sha256 of the uncompressed
# layer tar, so it is the same in `docker image inspect` and in `docker save`,
# on the classic and on the containerd image store. A base that you build
# yourself has different layers (Docker records build times).

def chain_id(diff_ids):
    """OCI chain ID of a list of layer diff_ids."""
    chain = diff_ids[0]
    for d in diff_ids[1:]:
        chain = "sha256:" + hashlib.sha256(f"{chain} {d}".encode()).hexdigest()
    return chain


def load_published():
    with open(PUBLISHED, encoding="utf-8") as f:
        return json.load(f)


def on_published_base(diff_ids, pub=None):
    """(True if the image with these diff_ids is built FROM the published base,
    number of base layers)."""
    pub = pub or load_published()
    n = pub["layers"]
    return len(diff_ids) >= n > 0 and chain_id(diff_ids[:n]) == pub["chain_id"], n


def not_on_base_msg(what, pub):
    return (f"{what} is not built FROM the published base (base/published.json). Load {pub['file']} "
            f"with docker load and build FROM {pub['image']}. A base that you build yourself has "
            "different layers.")


# ---- Layers of a `docker save` tar

GZIP_MAGIC, ZSTD_MAGIC = b"\x1f\x8b", b"\x28\xb5\x2f\xfd"


def _manifest(t):
    man = json.loads(t.extractfile("manifest.json").read())[0]
    diff_ids = json.loads(t.extractfile(man["Config"]).read())["rootfs"]["diff_ids"]
    return man, diff_ids


def image_diff_ids(path):
    """Layer diff_ids of the image in a `docker save` tar, base first."""
    with tarfile.open(path) as t:
        return _manifest(t)[1]


def layer_sizes(path, start=0):
    """[(diff_id, uncompressed bytes)] of the layers from index `start` of a
    `docker save` tar. The classic image store saves plain layer tars, the
    containerd store saves gzip blobs. Both are measured as the uncompressed
    tar, so the size is the same on every store. Each layer is also checked
    against its diff_id."""
    out = []
    with tarfile.open(path) as t:
        man, diff_ids = _manifest(t)
        for d, layer in list(zip(diff_ids, man["Layers"]))[start:]:
            f = t.extractfile(layer)
            head = f.read(4)
            f.seek(0)
            if head == ZSTD_MAGIC:
                raise ValueError(f"layer {layer} is zstd-compressed, which this script cannot read. "
                                 "Build and save the image with Docker's default (gzip) compression.")
            src = gzip.GzipFile(fileobj=f) if head[:2] == GZIP_MAGIC else f
            h, n = hashlib.sha256(), 0
            for chunk in iter(lambda: src.read(1 << 20), b""):
                h.update(chunk)
                n += len(chunk)
            if "sha256:" + h.hexdigest() != d:
                raise ValueError(f"layer {layer} in {path} does not match its diff_id {d}")
            out.append((d, n))
    return out


def inspect(image, fmt):
    r = subprocess.run(["docker", "image", "inspect", image, "--format", fmt], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def verify(frozen_dir, expect=None):
    """(freeze.json contents, freeze value, [errors]) for a frozen/ folder."""
    path = os.path.join(frozen_dir, "freeze.json")
    if not os.path.isfile(path):
        return None, None, [f"{path} not found"]
    value = sha256(path)
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    errors = []
    if expect and value != expect.strip().lower():
        errors.append(f"freeze value {value} differs from the submitted {expect.strip()}")
    tar = os.path.join(frozen_dir, SOLUTION)
    if not os.path.isfile(tar):
        errors.append(f"{tar} not found")
    elif sha256(tar) != meta.get("solution_sha256"):
        errors.append(f"{SOLUTION} changed after the freeze")
    for key, name in IMAGE_TARS:
        if not meta.get(key):
            continue
        tar = os.path.join(frozen_dir, name)
        if not os.path.isfile(tar):
            errors.append(f"{tar} not found")
        elif tar_digest(tar) != meta[key]:
            errors.append(f"{name} changed after the freeze")
        elif key == "image_digest":
            pub = load_published()
            if not on_published_base(image_diff_ids(tar), pub)[0]:
                errors.append(not_on_base_msg(name, pub))
    return meta, value, errors


def extract(tar_path, dest):
    """Unpack solution.tar into dest, refusing anything outside it."""
    with tarfile.open(tar_path) as t:
        for m in t.getmembers():
            parts = m.name.replace("\\", "/").split("/")
            if m.name.startswith("/") or ".." in parts or parts[0] not in FOLDERS or not (m.isfile() or m.isdir()):
                raise ValueError(f"unexpected entry in {tar_path}: {m.name}")
        t.extractall(dest)


def _member(info):
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    if info.isfile() and info.name in EXECUTABLES:
        info.mode |= 0o755   # a tar made on Windows has no execute bits
    return info


def gb(n):
    return f"{n / 1e9:.2f} GB"


def freeze(root, image, pre_image, declared):
    errors, warnings = [], []
    if not os.path.isfile(os.path.join(root, "code", "run")):
        errors.append("code/run not found: code/ must contain the entry point `run`")
    elif os.name == "posix" and not os.access(os.path.join(root, "code", "run"), os.X_OK):
        errors.append("code/run is not executable (chmod +x code/run)")
    pre_out = os.path.join(root, "preprocess")
    if os.path.isfile(os.path.join(root, "code", "preprocess")) and not (
            os.path.isdir(pre_out) and os.listdir(pre_out)):
        warnings.append("code/preprocess exists but preprocess/ is empty or missing: did you run it?")
    for top in FOLDERS:
        for dirpath, dirs, names in os.walk(os.path.join(root, top), followlinks=True):
            for n in sorted(dirs + names):
                if n in STRAY:
                    warnings.append(f"{os.path.relpath(os.path.join(dirpath, n), root)} will also be frozen. "
                                    "If you do not need it, delete it first.")

    pub = load_published()
    image_id = inspect(image, "{{.Id}}")
    if not image_id:
        errors.append(f"image {image} not found")
    else:
        arch = inspect(image, "{{.Os}}/{{.Architecture}}")
        if arch != "linux/arm64":
            errors.append(f"image {image} is {arch}, must be linux/arm64")
        layers = json.loads(inspect(image, "{{json .RootFS.Layers}}") or "[]")
        if not on_published_base(layers, pub)[0]:
            errors.append(not_on_base_msg(f"image {image}", pub))
    if pre_image:
        pre_id = inspect(pre_image, "{{.Id}}")
        if not pre_id:
            errors.append(f"preprocess image {pre_image} not found")
        elif pre_id == image_id:   # .Id differs between image stores, but not on one machine
            pre_image = None

    for w in warnings:
        print("WARNING", w, file=sys.stderr)
    if errors:
        for e in errors:
            print("ERROR", e, file=sys.stderr)
        return None, None
    out = os.path.join(root, FROZEN)
    if os.path.exists(out):
        print(f"ERROR {out} exists: you already did a freeze. Delete it only if you did not submit "
              "its freeze value.", file=sys.stderr)
        return None, None
    os.makedirs(out)

    print(f"writing {FROZEN}/{SOLUTION}", file=sys.stderr)
    solution = os.path.join(out, SOLUTION)
    with tarfile.open(solution, "w", dereference=True) as t:
        for top in FOLDERS:
            if os.path.isdir(os.path.join(root, top)):
                t.add(os.path.join(root, top), arcname=top, filter=_member)
    meta = dict(declared)
    meta["created"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    meta["base_chain_id"] = pub["chain_id"]
    meta["solution_sha256"] = sha256(solution)
    for (key, name), img in zip(IMAGE_TARS, (image, pre_image)):
        if img:
            print(f"docker save {img} -> {FROZEN}/{name}", file=sys.stderr)
            subprocess.run(["docker", "save", img, "-o", os.path.join(out, name)], check=True)
            meta[key] = tar_digest(os.path.join(out, name))
            meta[key.replace("_digest", "_tag")] = img

    # Storage: the uncompressed layers that the team image adds to the
    # published base + the files in solution.tar.
    storage = {"image_above_base": sum(n for _, n in layer_sizes(os.path.join(out, "image.tar"), pub["layers"]))}
    with tarfile.open(solution) as t:
        for top in FOLDERS:
            storage[top] = sum(m.size for m in t.getmembers() if m.isfile() and m.name.split("/")[0] == top)
    storage["total"] = sum(storage.values())
    meta["storage_bytes"] = storage

    with open(os.path.join(out, "freeze.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, indent=1, sort_keys=True)
        f.write("\n")
    return sha256(os.path.join(out, "freeze.json")), storage


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", help="your team folder (holds code/, optionally models/ and preprocess/)")
    ap.add_argument("--image", help="your team image (linux/arm64, FROM the published base image)")
    ap.add_argument("--preprocess-image", help="the image that runs code/preprocess, if it is not --image")
    ap.add_argument("--team", help="your team ID (required to freeze)")
    ap.add_argument("--public-datasets", default="", help="the public datasets that you used, as given in your report")
    ap.add_argument("--preprocess-hardware", default="", help="the machine that ran code/preprocess")
    ap.add_argument("--check", nargs="?", const="", metavar="FREEZE_VALUE",
                    help="check frozen/ and do not freeze (if FREEZE_VALUE is given, also compare with it)")
    ap.add_argument("--check-base", nargs="?", const="", metavar="IMAGE",
                    help="check that IMAGE is the published base or is built FROM it "
                         "(default: the published base tag, after docker load)")
    args = ap.parse_args()

    if args.check_base is not None:
        pub = load_published()
        img = args.check_base or pub["image"]
        layers = inspect(img, "{{json .RootFS.Layers}}")
        if not layers:
            print(f"ERROR image {img} not found. Load the base with: docker load -i {pub['file']}")
            return 1
        layers = json.loads(layers)
        if not on_published_base(layers, pub)[0]:
            print("ERROR " + not_on_base_msg(f"image {img}", pub))
            return 1
        extra = len(layers) - pub["layers"]
        print(f"BASE OK: {img} " + ("is the published base" if extra == 0 else
                                    f"is built FROM the published base (+{extra} layers)")
              + f" (chain ID {pub['chain_id']})")
        return 0
    if not args.root:
        ap.error("give your team folder (or --check-base)")
    root = os.path.abspath(args.root)

    if args.check is not None:
        _, value, errors = verify(os.path.join(root, FROZEN), args.check or None)
        for e in errors:
            print("ERROR", e)
        print(f"FREEZE {'OK' if not errors else 'BROKEN'}: {value}")
        return 0 if not errors else 1
    if not (args.image and args.team):
        ap.error("give --image and --team (to freeze) or --check (to check)")
    declared = {"team": args.team, "public_datasets": args.public_datasets,
                "preprocess_hardware": args.preprocess_hardware}
    value, storage = freeze(root, args.image, args.preprocess_image, declared)
    if not value:
        return 1
    print("storage      " + ", ".join(f"{k} {gb(v)}" for k, v in storage.items()))
    print(f"freeze value {value}")
    print(f"Submit this value before the freeze deadline. Back up {os.path.join(args.root, FROZEN)}. "
          "Do not change it. Then hand over frozen/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
