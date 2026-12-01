# Building the Jetson image without a Jetson

You can build the arm64 (Jetson) image on a standard x86 PC. Docker buildx
runs the arm64 build steps under QEMU emulation. This method works because
no build step needs a GPU. With this method, you cannot test the GPU, the
speed or the memory. To test them, use a Jetson Orin (see section 5).

## 1. One-time setup

**Linux:** install Docker Engine 24 or later. Then go to section 2.

**Windows:** use WSL 2 (Ubuntu 22.04).

1. Install Docker Desktop with the WSL 2 backend, or install Docker Engine in the WSL distribution.
2. Give WSL sufficient resources. An emulated build is slow and uses much memory. Put this text in `%UserProfile%\.wslconfig`:
   ```
   [wsl2]
   memory=16GB
   swap=16GB
   ```
3. In PowerShell, run `wsl --shutdown`. Then open the WSL shell again.
4. Keep the build context in the WSL file system (for example, `~/kit`), not on `/mnt/c`. Builds from `/mnt/c` are much slower.
5. Keep a minimum of 40 GB free on the Windows drive that holds the WSL
   disk (`ext4.vhdx`). The disk becomes larger as you build. When the
   Windows drive is full, Linux gets I/O errors. Then a build can
   "succeed" with damaged files. If this occurs, make free space on the
   drive. Then run `wsl --shutdown`, and rebuild without the cache.

**NVIDIA GPU (optional):** to use your NVIDIA GPU in the x86 images
(`docker run --gpus all`), also install the NVIDIA Container Toolkit.
Then register it with Docker, on Linux or in WSL:

```bash
# after adding NVIDIA's apt repo, see the NVIDIA Container Toolkit install guide
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Without the toolkit, `--gpus all` fails with "could not select device
driver" or "failed to discover GPU vendor from CDI". On Docker Desktop for
Windows, the GPU works by default with the WSL 2 backend.

## 2. Enable arm64 emulation

Do this one time. It registers the emulator and creates the builder:

```bash
docker run --privileged --rm tonistiigi/binfmt --install arm64
docker buildx create --name armbuilder --driver docker-container --use
docker buildx inspect --bootstrap | grep -i platforms   # must list linux/arm64
```

After each reboot, and after each WSL restart, register the emulator
again and select the builder:

```bash
docker run --privileged --rm tonistiigi/binfmt --install arm64
docker buildx use armbuilder
```

WSL stops automatically approximately one minute after its last shell or
process closes. On Docker Desktop, arm64 emulation is included. Thus, do
not run the `binfmt` command.

Make sure that emulation works:

```bash
docker run --rm --platform linux/arm64 ubuntu:22.04 uname -m   # prints aarch64
```

If an arm64 container fails with `exec format error`, emulation is not
registered. Run the `binfmt` command again.

## 3. Build

You build your team image `FROM` the base image that we provide
(`uav-geoloc-base:jp6-arm64`). Load it on your PC as in `README.md`,
"Get started", step 3. For the x86 build, also build the x86 twin of the
base one time (`base/build.sh x86`, below). To build your team image,
copy `starter/` to your own folder (here `myteam/`). Then run these
commands from the kit root:

```bash
base/build.sh starter-arm64 --context myteam --tag myteam:dev   # for the Orin
base/build.sh starter-x86   --context myteam --tag myteam:x86   # for development on your PC
base/build.sh starter-arm64 --context myteam --tag myteam:dev --export   # also writes myteam_dev.tar
```

`build.sh` gives the pinned versions from `base/versions.env` to the
build. Build the x86 twin of the base one time:

```bash
base/build.sh x86     # uav-geoloc-base:x86-twin
```

The x86 twin is only for development. Do not build the arm64 base
yourself: always load the published one. A rebuilt base gets different
layers, and `tools/freeze.py` refuses a team image that is not built
`FROM` the published base (`base/published.json`).

An emulated build is slow. On our test PC, the arm64 starter took
approximately 7 minutes, and the x86 twin base approximately 45 minutes
(mostly downloads). The x86 starter uses approximately 17 GB of disk,
because x86 PyTorch installs its own CUDA libraries.

To keep rebuilds fast, install pip packages from wheels. Do not use
packages that compile from source, because an emulated compile can take
hours.

Do not put GPU steps (TensorRT engine builds, `torch.cuda` calls) in the
Dockerfile. The build has no GPU. Do them in your `serve` start-up (see
`interface/SPEC.md` section 3).

## 4. Do a smoke test of the arm64 image on your PC

This test runs on the CPU and is slow. Thus, use 3 sample images:

```bash
python3 harness/make_sample_data.py sample/ --images 3
python3 harness/evaluate.py --image myteam:dev --code myteam/code --map sample/map --dataset sample/dataset --platform linux/arm64 --cpu
```

The test shows that:
- The image starts.
- The image runs offline.
- The entry point works.
- `results.csv` is valid.

The test does not prove that CUDA or TensorRT work. It also does not
measure speed. Under emulation, even `import tensorrt` fails, because it
needs Tegra libraries that only the Jetson supplies at run time. For these
tests, use a Jetson Orin (see section 5).

## 5. Move the image to a Jetson

```bash
docker save myteam:dev -o myteam.tar     # or: build with --export
# copy it to the device, then:
docker load -i myteam.tar
docker run --rm --runtime nvidia --entrypoint python3 myteam:dev /opt/base/first_boot_check.py   # CUDA, cuDNN, TensorRT, nvcc
docker run --rm --runtime nvidia --entrypoint python3 myteam:dev /opt/starter/gpu_check.py       # PyTorch on the GPU
```

With network access to the device, you can stream the image without a
tar file: `docker save myteam:dev | ssh <user>@<device> docker load`.
The device user must be in the `docker` group.

Then run the harness on the Orin (`README.md`, "Build and test on a
Jetson Orin", step 2).
