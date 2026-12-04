"""GPU check for the image. Run on the device, never during a build.

    docker run --rm --runtime nvidia --entrypoint python3 <image> /opt/env/gpu_check.py

Runs real cuDNN, cuBLAS and plain CUDA kernels: is_available() alone can pass while the first convolution fails on a
cuDNN version mismatch. Exit code is non-zero on failure.
"""
import sys

import torch


def main():
    print("torch", torch.__version__, "| cuda", torch.version.cuda, "| cudnn", torch.backends.cudnn.version())
    if not torch.cuda.is_available():
        print("FAIL: torch.cuda.is_available() is False. PyTorch runs only on the CPU. "
              "Look for a pip install that replaced the GPU wheel. Also make sure that "
              "the container started with --runtime nvidia.")
        return 1
    print("device:", torch.cuda.get_device_name(0))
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


if __name__ == "__main__":
    sys.exit(main())
