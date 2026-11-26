# UAV Visual Geo-Localisation Challenge: team kit (draft)

The target platform is the NVIDIA Jetson Orin NX 16 GB.

You can develop directly on a Jetson Orin. If you prefer, you can develop
on an x86 PC with an NVIDIA GPU and cross-build the Jetson image there.
In both cases, test the final image on a Jetson Orin.

**A submission has these parts:**
- One team image: your environment, built `FROM` the base image
- A `code/` folder with an executable file named `run`
- Optional: a `models/` folder and a `preprocess/` folder.

The contract is in `interface/SPEC.md`. It gives the folders, a line
protocol on stdin and stdout, and the CSV row for each answer. You can use
any programming language.

## What is in the kit

| Folder | Use it for |
|---|---|
| `interface/` | **The contract** (`SPEC.md`), the metadata columns, and the validator for `results.csv`. |
| `base/` | The Dockerfiles of the base images: `jp6-arm64` for your submission, and `x86-twin` for development on a PC. They hold only the system stack (CUDA, cuDNN, TensorRT, Python 3.10, `nvcc` and headers). They hold no ML or vision libraries. For the versions, see `docs/platform.md`. |
| `starter/` | An optional starter team image with PyTorch 2.8.0, torchvision 0.23.0 and OpenCV for the Jetson GPU. `starter/code/run` is a Python template of the serve loop. It answers `no_match`. `starter/code/preprocess` is a template for preprocessing. |
| `examples/shell/` | The smallest valid solution, in 8 lines of shell. |
| `harness/` | `evaluate.py` runs a submission exactly as the evaluation does: offline, one image at a time, 30 s for each image. Then it validates and scores the results. `score.py` is the official scoring. `make_sample_data.py` writes a synthetic test set. |
| `tools/` | `freeze.py` freezes `code/`, `models/`, `preprocess/` and your team image into `frozen/`, your submission, before the evaluation. |
| `docs/` | `how_it_works.md` is a one-page overview. `platform.md` gives the versions, the base image, and facts about PyTorch and TensorRT on the Jetson. |

## Get started

1. Read `interface/SPEC.md`.
2. Copy `starter/` to your team folder:
   ```
   myteam/
     Dockerfile, requirements.txt, gpu_check.py   your environment
     code/run                                    your entry point
     code/preprocess                             optional
     models/                                     optional: weights
   ```
3. Load the base image that we give you with the kit,
   `uav-geoloc-base_jp6-arm64.tar.gz` (approximately 2.4 GB). Its
   checksum is in `base/published.json`. Run these commands from the kit
   root:
   ```
   sha256sum uav-geoloc-base_jp6-arm64.tar.gz    # compare with file_sha256 in base/published.json
   docker load -i uav-geoloc-base_jp6-arm64.tar.gz
   python3 tools/freeze.py --check-base           # prints BASE OK
   ```
   Build your team image `FROM` this image, `uav-geoloc-base:jp6-arm64`.
   Do not build the arm64 base yourself. A rebuilt base gets different
   layers, and `tools/freeze.py` refuses a team image that is not built
   `FROM` the published base. `base/Dockerfile.jp6-base` shows how we
   built it.

Your team image holds only your environment. The harness mounts `code/` and
`models/` at run time. Thus, rebuild the image only when your
dependencies change.

## Build and test on a Jetson Orin

Only a Jetson Orin can test the GPU, TensorRT, the speed and the memory.

1. Build your team image. Run this command from the kit root:
   ```
   docker build -t myteam:dev myteam
   ```
   This needs Docker with the buildx plugin (BuildKit). To check, run
   `docker buildx version`. The build needs approximately 4 GB of free
   disk.
2. Run the harness:
   ```
   python3 harness/make_sample_data.py sample/
   python3 harness/evaluate.py --image myteam:dev --code myteam/code --models myteam/models \
       --map sample/map --dataset sample/dataset
   ```
   To use the development set, give its folder with `--dataset`. Then the
   harness also scores the run.

## Develop on a PC (optional)

```
x86 PC + GPU                     your PC (QEMU)                                          Jetson Orin
develop in x86 twin image  ──►  cross-build arm64 image  ──►  smoke test  ──►  load image, then test
(same pinned versions)          (base/BUILD_WITHOUT_JETSON.md)  (harness/evaluate.py)
```

Do the one-time setup in `base/BUILD_WITHOUT_JETSON.md`. Then build the
x86 twin of the base with `base/build.sh x86`. Your NVIDIA driver must
support CUDA 12.6 (driver 560 or later).

1. Develop in the x86 build of your environment. It uses the same pinned
   versions (`base/versions.env`) as the Jetson build. The harness runs
   it on your GPU:
   ```
   base/build.sh starter-x86 --context myteam --tag myteam:x86
   python3 harness/evaluate.py --image myteam:x86 --code myteam/code --models myteam/models \
       --map sample/map --dataset sample/dataset
   ```
   Your GPU is much faster than the Orin and has its own memory. Thus, a
   solution that is fast on your PC can be too slow or use too much
   memory on the Orin. Only a test on the Orin shows the speed and the
   memory.
2. Cross-build the image for the Jetson:
   ```
   base/build.sh starter-arm64 --context myteam --tag myteam:dev
   ```
3. Do a smoke test on your PC (on the CPU, under QEMU):
   ```
   python3 harness/make_sample_data.py sample/
   python3 harness/evaluate.py --image myteam:dev --code myteam/code --models myteam/models \
       --map sample/map --dataset sample/dataset --platform linux/arm64 --cpu
   ```
   This test does not test the GPU or the speed. It also finds packages
   that have an x86 wheel but no arm64 wheel.
4. Move the image to the Orin (`base/BUILD_WITHOUT_JETSON.md` section 5).
   Then run the harness as in "Build and test on a Jetson Orin", step 2.

## Final evaluation

We release the map 24–48 hours before the evaluation. After the release,
you can continue your work and preprocess the map. Freeze your solution
before the evaluation. For the timeline, see `docs/how_it_works.md`. For
the exact steps, see `interface/SPEC.md` section 5.

## Rules (draft)

The rules are in `interface/SPEC.md`. The platform versions, and facts
about PyTorch and TensorRT on the Jetson, are in `docs/platform.md`.
