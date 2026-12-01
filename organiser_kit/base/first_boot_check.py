"""GPU check of the system stack in the base image and in each team image.

Run it on a device with a GPU. Do not run it during a build, because a
build has no GPU. On a Jetson:

    docker run --rm --runtime nvidia --entrypoint python3 <image> /opt/base/first_boot_check.py

On a PC with the x86 twin, use --gpus all instead of --runtime nvidia.

The checks:
  - CUDA finds the GPU.
  - cuDNN runs a convolution. Loading the library is not sufficient.
  - TensorRT builds an engine on this GPU and runs it.
  - nvcc compiles a kernel, and the kernel runs on this GPU.
The script uses only the system stack (ctypes, the TensorRT Python
bindings), because the base image has no ML libraries. If a check fails,
the exit code is not zero. To check PyTorch, use starter/gpu_check.py.
"""
import ctypes
import os
import subprocess
import sys
import tempfile

H2D, D2H = 1, 2


class Fail(Exception):
    pass


def load(name):
    try:
        return ctypes.CDLL(name)
    except OSError as e:
        raise Fail(f"cannot load {name}: {e}")


cudart = load("libcudart.so.12")
cudart.cudaGetErrorString.restype = ctypes.c_char_p


def cuda(call, *args):
    rc = getattr(cudart, call)(*args)
    if rc != 0:
        raise Fail(f"{call}: {cudart.cudaGetErrorString(rc).decode()}")


def floats(values):
    return (ctypes.c_float * len(values))(*values)


def to_device(host):
    ptr = ctypes.c_void_p()
    cuda("cudaMalloc", ctypes.byref(ptr), ctypes.c_size_t(ctypes.sizeof(host)))
    cuda("cudaMemcpy", ptr, host, ctypes.c_size_t(ctypes.sizeof(host)), H2D)
    return ptr


def to_host(ptr, n):
    host = (ctypes.c_float * n)()
    cuda("cudaMemcpy", host, ptr, ctypes.c_size_t(ctypes.sizeof(host)), D2H)
    return list(host)


def check_cuda():
    rt, drv, count = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    cuda("cudaRuntimeGetVersion", ctypes.byref(rt))
    cuda("cudaDriverGetVersion", ctypes.byref(drv))
    cuda("cudaGetDeviceCount", ctypes.byref(count))
    if count.value < 1:
        raise Fail("no CUDA device")
    major, minor = ctypes.c_int(), ctypes.c_int()
    cuda("cudaDeviceGetAttribute", ctypes.byref(major), 75, 0)  # compute capability
    cuda("cudaDeviceGetAttribute", ctypes.byref(minor), 76, 0)
    free, total = ctypes.c_size_t(), ctypes.c_size_t()
    cuda("cudaMemGetInfo", ctypes.byref(free), ctypes.byref(total))
    print(f"CUDA runtime {rt.value} | driver {drv.value} | sm_{major.value}{minor.value} | "
          f"memory free {free.value / 2**30:.1f} / {total.value / 2**30:.1f} GiB")
    return f"{major.value}{minor.value}"


def check_cudnn():
    lib = load("libcudnn.so.9")
    lib.cudnnGetVersion.restype = ctypes.c_size_t
    lib.cudnnGetErrorString.restype = ctypes.c_char_p

    def dnn(call, *args):
        rc = getattr(lib, call)(*args)
        if rc != 0:
            raise Fail(f"{call}: {lib.cudnnGetErrorString(rc).decode()}")

    # 1x2x5x5 input of ones, one 2x3x3 filter of ones, no padding: every
    # output value is 2*3*3 = 18.
    n, c, h, w, k, r = 1, 2, 5, 5, 1, 3
    oh = ow = h - r + 1
    handle, xd, yd, wd, cd = (ctypes.c_void_p() for _ in range(5))
    dnn("cudnnCreate", ctypes.byref(handle))
    dnn("cudnnCreateTensorDescriptor", ctypes.byref(xd))
    dnn("cudnnCreateTensorDescriptor", ctypes.byref(yd))
    dnn("cudnnCreateFilterDescriptor", ctypes.byref(wd))
    dnn("cudnnCreateConvolutionDescriptor", ctypes.byref(cd))
    nchw, f32 = 0, 0
    dnn("cudnnSetTensor4dDescriptor", xd, nchw, f32, n, c, h, w)
    dnn("cudnnSetTensor4dDescriptor", yd, nchw, f32, n, k, oh, ow)
    dnn("cudnnSetFilter4dDescriptor", wd, f32, nchw, k, c, r, r)
    dnn("cudnnSetConvolution2dDescriptor", cd, 0, 0, 1, 1, 1, 1, 1, f32)  # cross-correlation
    algo = 0  # IMPLICIT_GEMM: needs no workspace
    x = to_device(floats([1.0] * (n * c * h * w)))
    wt = to_device(floats([1.0] * (k * c * r * r)))
    y = to_device(floats([0.0] * (n * k * oh * ow)))
    alpha, beta = ctypes.c_float(1.0), ctypes.c_float(0.0)
    dnn("cudnnConvolutionForward", handle, ctypes.byref(alpha), xd, x, wd, wt, cd, algo,
        None, ctypes.c_size_t(0), ctypes.byref(beta), yd, y)
    cuda("cudaDeviceSynchronize")
    out = to_host(y, n * k * oh * ow)
    if any(abs(v - c * r * r) > 1e-3 for v in out):
        raise Fail(f"cuDNN convolution gave {out[:4]}..., expected {c * r * r}")
    for p in (x, wt, y):
        cuda("cudaFree", p)
    dnn("cudnnDestroy", handle)
    print(f"cuDNN {lib.cudnnGetVersion()} | convolution OK")


def check_tensorrt():
    try:
        import tensorrt as trt
    except ImportError as e:
        raise Fail(f"cannot import tensorrt: {e}")
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(0)
    x = net.add_input("x", trt.float32, (1, 4))
    relu = net.add_activation(x, trt.ActivationType.RELU)
    total = net.add_elementwise(relu.get_output(0), relu.get_output(0), trt.ElementWiseOperation.SUM)
    total.get_output(0).name = "y"
    net.mark_output(total.get_output(0))
    plan = builder.build_serialized_network(net, builder.create_builder_config())
    if plan is None:
        raise Fail("TensorRT could not build an engine")
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    ctx = engine.create_execution_context()
    xin = to_device(floats([-1.0, 2.0, -3.0, 4.0]))
    yout = to_device(floats([0.0] * 4))
    ctx.set_tensor_address("x", xin.value)
    ctx.set_tensor_address("y", yout.value)
    stream = ctypes.c_void_p()
    cuda("cudaStreamCreate", ctypes.byref(stream))
    if not ctx.execute_async_v3(stream.value or 0):
        raise Fail("TensorRT engine did not run")
    cuda("cudaStreamSynchronize", stream)
    cuda("cudaStreamDestroy", stream)
    out = to_host(yout, 4)
    if out != [0.0, 4.0, 0.0, 8.0]:
        raise Fail(f"TensorRT engine gave {out}, expected [0, 4, 0, 8]")
    cuda("cudaFree", xin)
    cuda("cudaFree", yout)
    print(f"TensorRT {trt.__version__} | engine built on this device and ran OK")


KERNEL = r"""
#include <cstdio>
__global__ void add_one(float *x) { x[threadIdx.x] += 1.0f; }
int main() {
    float h[32] = {0}, *d;
    if (cudaMalloc(&d, sizeof h) != cudaSuccess) return 1;
    cudaMemcpy(d, h, sizeof h, cudaMemcpyHostToDevice);
    add_one<<<1, 32>>>(d);
    if (cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
    float s = 0; for (float v : h) s += v;
    printf("%g\n", s);
    return s == 32.0f ? 0 : 1;
}
"""


def check_nvcc(sm):
    with tempfile.TemporaryDirectory() as tmp:
        src, exe = os.path.join(tmp, "k.cu"), os.path.join(tmp, "k")
        with open(src, "w") as f:
            f.write(KERNEL)
        build = subprocess.run(["nvcc", f"-arch=sm_{sm}", src, "-o", exe], capture_output=True, text=True)
        if build.returncode != 0:
            raise Fail(f"nvcc failed: {build.stderr.strip()}")
        run = subprocess.run([exe], capture_output=True, text=True)
        if run.returncode != 0:
            raise Fail(f"compiled kernel failed: {run.stdout.strip()} {run.stderr.strip()}")
    print(f"nvcc | kernel compiled for sm_{sm} and ran OK")


def main():
    try:
        sm = check_cuda()
        check_cudnn()
        check_tensorrt()
        check_nvcc(sm)
    except (Fail, FileNotFoundError) as e:
        print(f"FAIL: {e}")
        return 1
    print("BASE OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
