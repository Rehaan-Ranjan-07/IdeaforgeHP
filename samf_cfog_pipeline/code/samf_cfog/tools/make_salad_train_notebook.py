"""Writes D:\\ideaforge\\train_salad_colab.ipynb: train SAMF-D1's recipe with a SALAD head instead of NetVLAD on the
thermal-uav-paired dataset (SAMF-work/SAMF/train.py --head salad), after a baseline evaluation of D1 with the same code.

    python tools/make_salad_train_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT.parent / "train_salad_colab.ipynb"
cells = []


def md(s):
    cells.append(dict(cell_type="markdown", metadata={}, source=s.strip("\n").splitlines(True)))


def code(s):
    cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip("\n").splitlines(True)))


md("""
# SAMF with a SALAD head (instead of NetVLAD): training on thermal-uav-paired

The released recipe (SAMF-work/SAMF/train.py) is kept as it is: DINOv2-B/14 with the **last 4 blocks trainable**, DSEM + MARM,
triplet loss with hard-negative mining (10 negatives per query), 252 px input, Adam lr 3e-5, 30 epochs of 10,000 queries.
Only the aggregation head changes: **`--head salad`** replaces NetVLAD (64 clusters x 128 = 8192-d) with the SALAD head
(Sinkhorn assignment with a dustbin, a global token; 256 + 64 x 128 = 8448-d). No k-means initialisation is needed.

| step | what | time (A100) |
|---|---|---|
| 6 | baseline: D1 evaluated on the dataset's test split with this code (R@1/5/10/20) | ~2 min |
| 7 | **`MODE = "pilot"`: 3 epochs** - does the loss go down, does validation recall track D1's early epochs? | ~20 min (~4 units) |
| 7 | **`MODE = "full"`: 30 epochs** (continues from the pilot, nothing is wasted) | ~3-3.5 h (~36-45 units) |
| 8 | results next to D1's | seconds |

**On a T4** (fp16 + loss scaling is used automatically; my estimates, not measured): the pilot takes ~1.5-2 h, the full run ~12-15 h,
which means 2-3 sessions - it resumes from `last_model.pth` each time. The T4 costs fewer units per hour, so the total is similar to the
A100's. To shorten an epoch set `QPE = 5000` in the settings (half the queries per epoch). Watch the first epoch's loss: if it is `nan`,
fp16 is overflowing - tell me and I will change the head to fp32 or switch to `--amp none`.

Run the pilot first. Checkpoints (`last_model.pth`, `best_model.pth`) are written to Drive after every epoch; after a
disconnect run cells 1-7 again and it resumes. Needs on Drive: `samf_cfog_code.zip` (the new one), the dataset
`samf-colab/datasets/thermal-uav-paired`, `samf-colab/weights/dinov2-base`, the D1 checkpoint.
""")

md("## 1. Settings")
code("""
MODE      = "pilot"           # "pilot" = 3 epochs, "full" = 30 epochs (continues the pilot's run)
HEAD      = "salad"

CODE_ZIP  = "/content/drive/MyDrive/newdataet1/samf_cfog_code.zip"
DATASETS  = "/content/drive/MyDrive/samf-colab/datasets"
DATASET   = "thermal-uav-paired"
DINOV2    = "/content/drive/MyDrive/samf-colab/weights/dinov2-base"
RUNS      = "/content/drive/MyDrive/samf-colab/runs"
D1_CKPT   = f"{RUNS}/D1/{DATASET}/best_model.pth"

RUN_ID    = f"SALAD1"
RUN_DIR   = f"{RUNS}/{RUN_ID}/{DATASET}"
EPOCHS    = {"pilot": 3, "full": 30}[MODE]
QPE       = 10000             # queries per epoch (the recipe's value). Must be divisible by 200. On a T4, 5000 halves an epoch.
LOCAL_DS  = "/content/datasets"
""")

md("## 2. Drive, GPU, inputs")
code("""
from google.colab import drive
drive.mount("/content/drive")
import os, subprocess, json, glob
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
print("GPU:", gpu)
import torch
assert torch.cuda.is_available(), "no GPU: training needs one (T4 or better)"
cap = torch.cuda.get_device_capability()
AMP = "bf16" if cap[0] >= 8 else "fp16"          # Ampere or newer (A100, L4, G4, ...): bf16; T4 and older: fp16 with loss scaling
print("compute capability", cap, "-> amp:", AMP, "" if AMP == "bf16" else "(T4: fp16 autocast + loss scaling; roughly 4x slower than an A100, see the time table above)")
for f in [CODE_ZIP, D1_CKPT, DINOV2 + "/config.json"] + [f"{DATASETS}/{DATASET}/{s}_{k}.h5" for s in ("train", "val", "test") for k in ("queries", "database")]:
    print(("OK      " if os.path.exists(f) else "MISSING ") + f)
""")

md("## 3. Libraries")
code("""
!pip -q install timm==1.0.22 faiss-cpu einops h5py googledrivedownloader tqdm torchscan pyyaml "transformers>=4.56"
""")

md("## 4. Code and dataset to the local disk (reading the .h5 files from Drive during training would be slow)")
code("""
import zipfile, time, shutil
zipfile.ZipFile(CODE_ZIP).extractall("/content")
os.makedirs(LOCAL_DS, exist_ok=True)
t = time.time()
if not os.path.isdir(f"{LOCAL_DS}/{DATASET}") or len(os.listdir(f"{LOCAL_DS}/{DATASET}")) < 6:
    shutil.copytree(f"{DATASETS}/{DATASET}", f"{LOCAL_DS}/{DATASET}", dirs_exist_ok=True)
print("dataset on the local disk:", sorted(os.listdir(f"{LOCAL_DS}/{DATASET}")), f"({time.time()-t:.0f} s)")
os.chdir("/content/samf_cfog/SAMF-work/SAMF")
COMMON = (f"--datasets_folder {LOCAL_DS} --dataset_name {DATASET} --backbone dinov2 --dinov2_path {DINOV2} "
          f"--resize 252 252 --amp {AMP}")
""")

md("## 5. D1 for reference: its own training log, if it is still in the run folder")
code("""
log = f"{RUNS}/D1/{DATASET}/info.log"
if os.path.exists(log):
    !grep -E "Finished epoch|Validation recalls|Test recalls|Train set|Validation set" {log} | head -12
    !grep -E "Finished epoch" {log} | tail -2
    !ls -la {RUNS}/D1/{DATASET}/
else:
    print("no info.log in", RUNS + "/D1/" + DATASET)
""")

md("## 6. Baseline: D1 (NetVLAD) on the test split, with exactly this code and data")
code("""
!python train.py {COMMON} --head netvlad --eval_ckpt {D1_CKPT} --run_dir /content/eval_D1 --infer_batch_size 64 2>&1 | grep -E "Test recalls|Results|Error|Traceback|error"
""")

md("## 7. Train (resumes after a disconnect; the pilot's epochs count towards the full run)")
code("""
done = f"{RUN_DIR}/DONE"
if MODE == "full" and os.path.exists(done):
    os.remove(done)                      # the pilot finished with DONE; continue the same run to 30 epochs
os.makedirs(RUNS, exist_ok=True)
!python train.py {COMMON} --head {HEAD} --epochs_num {EPOCHS} --queries_per_epoch {QPE} --run_dir {RUN_DIR} --run_id {RUN_ID} --summary_csv {RUNS}/summary.csv 2>&1 | grep -E "Start training|Finished epoch|Validation recalls|New best|Test recalls|Params|Resumed|Error|Traceback|error|Warning: "
""")

md("## 8. Compare with D1")
code("""
import json
def show(path, name):
    if os.path.exists(path):
        r = json.load(open(path)); print(f"{name:22s}", {k: r.get(k) for k in ("R@1", "R@5", "R@10", "R@20", "best_epoch", "epochs_run", "epoch_time_s")})
    else:
        print(name, "- no results yet")
show("/content/eval_D1/results.json", "D1 (NetVLAD), test")
show(f"{RUN_DIR}/results.json", f"{RUN_ID} ({HEAD}), test")
!grep -E "Finished epoch|Validation recalls" {RUN_DIR}/info.log | tail -12
""")

md("""
## Reading it
- **Pilot (3 epochs):** `Finished epoch` loss should fall; validation R@1/R@5 should rise from epoch to epoch. Compare with D1's early
  epochs in cell 5 if its log is there. If the loss does not move or recall stays at chance, stop and tell me what the log says.
- **Full run:** the test row in cell 8 against D1's. A clear gain (a few points of R@1 / R@5) means it is worth re-embedding our tiles
  (head-to-head on our two sites first); no clear gain means we stop here.
- The new descriptor is 8448-d, not 8192-d: using it in the pipeline needs the embedder and the index loader updated (not done yet).
- The training recipe uses no augmentation; this run changes only the head.
""")

nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                     language_info=dict(name="python"), accelerator="GPU", colab=dict(provenance=[], gpuType="A100")),
          nbformat=4, nbformat_minor=5)
json.dump(nb, open(NB, "w", encoding="utf-8"), indent=1)
print("written", NB, len(cells), "cells")
