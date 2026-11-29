#!/usr/bin/env bash
# vast.ai setup, run once on a fresh instance (PyTorch + CUDA 12 image, e.g. pytorch/pytorch:*-cuda12*-runtime):
#   cd /workspace && unzip -q ideaforge_vastai_both_pipelines.zip && cd ideaforge_vastai/code && bash vastai/setup.sh
# 1. installs the requirements (keeps the image's CUDA torch; headless OpenCV); SKIP_PIP=1 skips this
# 2. checks the uploaded DATA_*.zip in $UPLOAD (default /workspace/upload) against vastai/zip_manifest.json (size + sha256)
# 3. unpacks them into $INPUTS (default /workspace/inputs), skipping files already there (same name + size)
# 4. checks every frame / map / DEM of every dataset, then runs verify_edge + the test suite
set -euo pipefail
cd "$(dirname "$0")/.."
UPLOAD=${UPLOAD:-/workspace/upload}
INPUTS=${INPUTS:-/workspace/inputs}
export KMP_DUPLICATE_LIB_OK=TRUE

if [ "${SKIP_PIP:-0}" != "1" ]; then     # SKIP_PIP=1: the environment already has the requirements
    python -m pip install --upgrade pip
    grep -v -E '^(torch|opencv-python)==' requirements.txt > /tmp/req_vastai.txt
    python -m pip install -r /tmp/req_vastai.txt opencv-python-headless==5.0.0.93
    if python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
        echo "torch with CUDA already installed: $(python -c 'import torch; print(torch.__version__, torch.version.cuda)')"
    else
        python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
    fi
fi

python - "$UPLOAD" "$INPUTS" <<'EOF'
import hashlib, json, sys, zipfile
from pathlib import Path
upload, inputs = Path(sys.argv[1]), Path(sys.argv[2])
man = json.loads(Path("vastai/zip_manifest.json").read_text())["data"]
inputs.mkdir(parents=True, exist_ok=True)
bad = []
for name, m in man.items():
    z = upload / name
    if not z.is_file():
        bad.append(f"missing {z}")
        continue
    if z.stat().st_size != m["bytes"]:
        bad.append(f"{name}: size {z.stat().st_size} != {m['bytes']} (incomplete upload?)")
        continue
    with zipfile.ZipFile(z) as zz:
        entries = [i for i in zz.infolist() if not i.is_dir()]
    if all((inputs / i.filename).is_file() and (inputs / i.filename).stat().st_size == i.file_size for i in entries):
        print(f"already unpacked: {name} ({len(entries)} files)")
        continue
    h = hashlib.sha256()
    with open(z, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    if h.hexdigest() != m["sha256"]:
        bad.append(f"{name}: sha256 mismatch (corrupt upload)")
        continue
    print(f"unpacking {name} -> {inputs}", flush=True)
    with zipfile.ZipFile(z) as zz:
        zz.extractall(inputs)
if bad:
    sys.exit("DATA CHECK FAILED:\n  " + "\n  ".join(bad))
print("data zips OK")
EOF

INPUTS="$INPUTS" python - <<'EOF'
import os, sys
from pathlib import Path
sys.path.insert(0, "vastai")
import run_all
d = run_all.check_inputs(Path(os.environ["INPUTS"]), list(run_all.DATASETS))
print("inputs OK:", {k: v["frames"] for k, v in d.items()})
EOF

python - <<'EOF'
import torch, cv2, rasterio, pyproj, numpy, scipy, pandas
print("torch", torch.__version__, "| CUDA", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU")
print("cv2", cv2.__version__, "| rasterio", rasterio.__version__, "| numpy", numpy.__version__)
EOF
python tools/verify_edge.py
python -m pytest tests -q -p no:cacheprovider
echo "setup done. Next:  nohup bash vastai/run_all.sh > /workspace/runner_console.log 2>&1 &"
