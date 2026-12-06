"""GPU check for the image. Run on the device, never during a build.

    docker run --rm --gpus all --entrypoint python3 <image> /opt/env/gpu_check.py [--scan]

Runs real cuDNN, cuBLAS and plain CUDA kernels: is_available() alone can pass while the first convolution fails on a
cuDNN version mismatch. Exit code is non-zero on failure.

The torch arch list is always checked against both this device and the evaluation server's GPU (TARGET, Blackwell
sm_120, as in the kit's starter/gpu_check.py), so a run on an older card still fails a torch build without sm_120.

--scan also proves that every installed package has GPU code for this device and for TARGET:
  1. torch's compiled arch list covers the device and TARGET (an sm_12x cubin, or PTX the driver can JIT);
  2. the kernels the pipeline uses run (torchvision ops, fp16 conv, attention, grid_sample, cuFFT, cuSOLVER);
  3. every shared library under site-packages that embeds CUDA code (cuobjdump) has a cubin for this device or PTX.
A package that fails 3 works on an older card but gives "no kernel image is available" on the server.
Some NVIDIA libraries keep their kernels in a private format that cuobjdump cannot list (cuFFT 11 shows a single
sm_52 helper cubin). Those are listed in HIDDEN_KERNELS and must pass a runtime test on this device instead; that
runtime test proves sm_120 only when this device is sm_120 (otherwise the scan says so).
"""
import glob
import os
import re
import shutil
import subprocess
import sys
import sysconfig

import torch

# The GPU of the evaluation server (kit starter/gpu_check.py TARGET["x86_64"]): NVIDIA Blackwell, compute capability 12.0
TARGET = (12, 0)


def basic():
    print("torch", torch.__version__, "| cuda", torch.version.cuda, "| cudnn", torch.backends.cudnn.version())
    if not torch.cuda.is_available():
        print("FAIL: torch.cuda.is_available() is False. PyTorch runs only on the CPU. "
              "Look for a pip install that replaced the GPU wheel. Also make sure that "
              "the container started with --gpus all.")
        return 1
    cc = torch.cuda.get_device_capability(0)
    print("device:", torch.cuda.get_device_name(0), f"(sm_{cc[0]}{cc[1]})")
    if check_torch_arch(cc):
        return 1
    with torch.no_grad():
        x = torch.randn(1, 3, 64, 64, device="cuda")
        y = torch.nn.Conv2d(3, 8, 3).cuda()(x)  # cuDNN
        a = torch.randn(256, 256, device="cuda")
        (a @ a).sum().item()  # cuBLAS
        torch.nn.functional.interpolate(x, scale_factor=0.5)  # plain CUDA kernel
    torch.cuda.synchronize()
    if not torch.isfinite(y).all():
        print("FAIL: convolution produced non-finite values")
        return 1
    free, total = torch.cuda.mem_get_info()
    print(f"GPU OK | memory free {free / 2**30:.1f} / {total / 2**30:.1f} GiB")
    return 0


def covers(archs, cc):
    """True if cubins sm_XY / PTX compute_XY in archs can run on compute capability cc=(major, minor).

    A cubin runs on the same major with an equal or higher minor ('a'/'f' variants only on the exact one);
    PTX is JIT-compiled by the driver for any equal or newer device."""
    for a in archs:
        m = re.fullmatch(r"(sm|compute)_(\d+?)(\d)([af]?)", a)
        if not m:
            continue
        kind, major, minor, suffix = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
        if kind == "compute" and (major, minor) <= cc:
            return True
        if kind == "sm" and major == cc[0] and (minor == cc[1] if suffix else minor <= cc[1]):
            return True
    return False


def check_torch_arch(cc):
    """Fail if torch has no code for this device or for the evaluation GPU (TARGET)."""
    archs = torch.cuda.get_arch_list()
    print("torch arch list:", " ".join(archs))
    rc = 0
    for cap, what in ((cc, "this device"), (TARGET, "the evaluation GPU")):
        if not covers(archs, cap):
            print(f"FAIL: torch has no code for {what} (sm_{cap[0]}{cap[1]}); install the cu128 wheels as in the Dockerfile")
            rc = 1
    return rc


def check_kernels():
    """The kernel families the pipeline uses (high_alt FFT search, SAMF Swin-T, DINOv2, EfficientLoFTR, kornia)."""
    import torch.nn.functional as F
    import torchvision

    tests = {
        "torchvision.ops.nms": lambda: torchvision.ops.nms(
            torch.tensor([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=torch.float32, device="cuda"),
            torch.tensor([0.9, 0.8], device="cuda"), 0.5),
        "torchvision.ops.roi_align": lambda: torchvision.ops.roi_align(
            torch.randn(1, 4, 32, 32, device="cuda"), [torch.tensor([[0, 0, 16, 16.]], device="cuda")], 7),
        "fp16 conv (cuDNN)": lambda: torch.nn.Conv2d(8, 16, 3).cuda().half()(
            torch.randn(1, 8, 64, 64, device="cuda", dtype=torch.half)),
        "bf16 matmul (cuBLASLt)": lambda: torch.randn(512, 512, device="cuda", dtype=torch.bfloat16) @
                                          torch.randn(512, 512, device="cuda", dtype=torch.bfloat16),
        "scaled_dot_product_attention": lambda: F.scaled_dot_product_attention(
            *(torch.randn(1, 12, 257, 64, device="cuda", dtype=torch.half) for _ in range(3))),
        "grid_sample": lambda: F.grid_sample(torch.randn(1, 1, 32, 32, device="cuda"),
                                             torch.rand(1, 8, 8, 2, device="cuda") * 2 - 1, align_corners=False),
        "cuFFT": lambda: torch.fft.irfft2(torch.fft.rfft2(torch.randn(256, 256, device="cuda"))),
        "cuSOLVER svd": lambda: torch.linalg.svd(torch.randn(64, 64, device="cuda")),
        "topk / cdist": lambda: torch.cdist(torch.randn(100, 32, device="cuda"),
                                            torch.randn(200, 32, device="cuda")).topk(5, dim=1),
    }
    rc = 0
    for name, fn in tests.items():
        try:
            with torch.no_grad():
                fn()
            torch.cuda.synchronize()
            print(f"  ok    {name}")
        except Exception as e:  # report every failure, not just the first
            print(f"  FAIL  {name}: {str(e).splitlines()[0]}")
            rc = 1
    return rc


def _fft_shapes():
    for n in (256, 97, 1000, 4096):                    # power of 2, prime, mixed radix, large
        torch.fft.fft(torch.randn(8, n, device="cuda", dtype=torch.complex64))
    torch.fft.rfft2(torch.randn(4, 1, 320, 256, device="cuda"))                 # batched 2-D, frame size
    torch.fft.fft(torch.randn(1024, device="cuda", dtype=torch.complex128))     # double precision
    torch.fft.fft(torch.randn(256, device="cuda", dtype=torch.half))            # half precision


# library basename prefix -> runtime test that runs its kernels on this device
HIDDEN_KERNELS = {"libcufft": _fft_shapes}


def fatbin_archs(cuobjdump, path):
    """Set of sm_XY / compute_XY embedded in a shared library, or None if it holds no CUDA code."""
    archs = set()
    for flag, kind in (("--list-elf", "sm"), ("--list-ptx", "compute")):
        out = subprocess.run([cuobjdump, flag, path], capture_output=True, text=True).stdout
        archs |= {f"{kind}_{a}" for a in re.findall(r"\.sm_(\d+[af]?)\.", out)}
    return archs or None


def check_libraries(cc):
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if not os.path.exists(cuobjdump):
        print("FAIL: cuobjdump not found (the base image ships it in /usr/local/cuda/bin)")
        return 1
    site = sysconfig.get_paths()["purelib"]
    libs = sorted({os.path.realpath(p) for p in glob.glob(os.path.join(site, "**", "*.so*"), recursive=True)})
    rc, n_cuda = 0, 0
    for lib in libs:
        archs = fatbin_archs(cuobjdump, lib)
        if archs is None:
            continue
        n_cuda += 1
        rel = os.path.relpath(lib, site)
        hidden = next((fn for k, fn in HIDDEN_KERNELS.items() if os.path.basename(lib).startswith(k)), None)
        if covers(archs, cc) and covers(archs, TARGET):
            print(f"  ok    {rel}")
        elif hidden is not None:
            try:
                hidden()
                torch.cuda.synchronize()
                note = "" if cc == TARGET else f" on sm_{cc[0]}{cc[1]} only (not proven for sm_{TARGET[0]}{TARGET[1]})"
                print(f"  ok    {rel}: cuobjdump lists only {' '.join(sorted(archs))}, kernels are packed; runtime test passed{note}")
            except Exception as e:
                print(f"  FAIL  {rel}: runtime test failed: {str(e).splitlines()[0]}")
                rc = 1
        else:
            print(f"  FAIL  {rel}: only {' '.join(sorted(archs))} (needs sm_{cc[0]}{cc[1]} and sm_{TARGET[0]}{TARGET[1]})")
            rc = 1
    print(f"{n_cuda} of {len(libs)} shared libraries under {site} hold CUDA code")
    return rc


def scan():
    cc = torch.cuda.get_device_capability(0)
    print(f"--scan for compute capability {cc[0]}.{cc[1]} and the evaluation GPU {TARGET[0]}.{TARGET[1]}")
    if cc != TARGET:
        print(f"NOTE: this device is not sm_{TARGET[0]}{TARGET[1]}: the kernel tests below run on this device only; the arch"
              " checks still cover the evaluation GPU")
    rc = 0
    print("kernels:")
    rc |= check_kernels()
    print("shared libraries:")
    rc |= check_libraries(cc)
    print("SCAN OK" if rc == 0 else "SCAN FAILED")
    return rc


def main():
    rc = basic()
    if rc == 0 and "--scan" in sys.argv[1:]:
        rc = scan()
    return rc


if __name__ == "__main__":
    sys.exit(main())
