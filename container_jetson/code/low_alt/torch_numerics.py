# low_alt 1.1.0 (2026-12-04). Copy of high_alt/image_proc/tirpp/torch_numerics.py; only the imports differ (test_low_alt_copies_in_sync).
"""NumPy replicas of the torch 2.8.0 CPU kernels MaDCoW's optimiser uses, rounding included.

Goal: the NumPy MaDCoW gets the same float64 bits as torch on the target (Jetson Orin, aarch64), so its L-BFGS takes
the same path. Each replica follows the torch v2.8.0 source; the comments cite the file.

sum (aten/src/ATen/native/cpu/SumKernel.cpp, cascade_sum):
  Contiguous inner reduction of n doubles, V = Vectorized<double>::size() lanes:
    vec_size = n // V vectors; row_sum over them with ilp_factor = 4 (4 interleaved vector accumulators), each fed
    by multi_row_sum: blocks of 2**level_power (16 for n < 2**18) rows summed into acc[0] from 0, then cascaded into
    acc[1..3] (acc[j] += acc[j-1] until (i & mask << j*level_power) != 0), leftover rows into acc[0],
    acc[0] += acc[1] += acc[2] += acc[3]; leftover vectors (< 4) into partial[0]; partial[0] += partial[1..3];
    then final = 0, += scalar tail (n % V elements), += lanes 0..V-1.
  n < V: the same row_sum on scalars (ilp 4, cascade), no lanes.
  V: AVX2 4, AVX512 8, aarch64 without SVE 2 (vec_base.h VECTOR_WIDTH 16; the Jetson's torch has no SVE kernels).

dot (aten/src/ATen/native/BlasKernel.cpp dot_impl -> ddot_): the BLAS torch links. The Jetson wheel links the
  system libopenblas.so.0 (Dockerfile: apt libopenblas0), so blas_ddot() calls that same function through ctypes.

p.add_(d, alpha=t) (aten/src/ATen/native/ufunc/add.h): vec::fmadd(d, t, p) -> one rounding (fma below).

Version 7.1.0 (2026-12-04). Target: Python 3.10, numpy 1.26.4.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import platform

import numpy as np

from .lbfgs_np import fma  # noqa: F401  (re-exported: correctly rounded a*b+c)


def default_lanes() -> int:
    """Vectorized<double>::size() of the torch build this replicates (Jetson: aarch64, no SVE -> 2)."""
    m = platform.machine().lower()
    return 2 if m in ("aarch64", "arm64") else 4


# ---------------------------------------------------------------------------------------------- cascade sum
def _ceil_log2(x: int) -> int:                          # ATen/native/cpu/utils.h CeilLog2
    return 1 if x <= 2 else int(x - 1).bit_length()


def _multi_row_sum(R: np.ndarray) -> np.ndarray:
    """multi_row_sum over the rows of R (size, k): k independent accumulators, torch's 4-level cascade."""
    size, k = R.shape
    power = max(4, _ceil_log2(size) // 4)
    step = 1 << power
    mask = step - 1
    nfull = size // step
    acc1 = acc2 = acc3 = np.zeros(k)
    if nfull:
        # each block: acc[0] = ((0 + r0) + r1) + ... ; cumsum is the same left-to-right running sum
        B = np.cumsum(R[:nfull * step].reshape(nfull, step, k), axis=1)[:, -1]
        if nfull < 16 and power == 4:                    # acc[1] collects every block; levels 2, 3 stay 0
            acc1 = np.cumsum(B, axis=0)[-1]
        else:
            i = 0
            for b in range(nfull):
                i += step
                acc1 = acc1 + B[b]
                if i & (mask << power):
                    continue
                acc2 = acc2 + acc1; acc1 = np.zeros(k)
                if i & (mask << (2 * power)):
                    continue
                acc3 = acc3 + acc2; acc2 = np.zeros(k)
    rest = R[nfull * step:]
    acc0 = np.cumsum(rest, axis=0)[-1] if len(rest) else np.zeros(k)
    return ((acc0 + acc1) + acc2) + acc3


def _row_sum(X: np.ndarray) -> np.ndarray:
    """row_sum with ilp_factor 4 over the rows of X (n, w) (w = lanes, or 1 for scalars) -> (w,)."""
    n, w = X.shape
    s_ilp = n // 4
    if s_ilp:
        part = _multi_row_sum(X[:4 * s_ilp].reshape(s_ilp, 4 * w)).reshape(4, w)
    else:
        part = np.zeros((4, w))
    p0 = part[0]
    for r in range(4 * s_ilp, n):
        p0 = p0 + X[r]
    return ((p0 + part[1]) + part[2]) + part[3]


def tsum(x, lanes: int | None = None) -> float:
    """torch.sum(x) of a contiguous float64 array (all elements, C order), bit for bit."""
    V = default_lanes() if lanes is None else lanes
    x = np.ascontiguousarray(x, np.float64).ravel()
    n = x.size
    if n >= V:                                            # vectorized_inner_sum
        nv = n // V
        vec = _row_sum(x[:nv * V].reshape(nv, V))
        f = 0.0
        for k in range(nv * V, n):
            f = f + float(x[k])
        for v in vec:
            f = f + float(v)
        return f
    return float(_row_sum(x.reshape(n, 1))[0])             # scalar row_sum


def _tsum_any(x, V: int):
    """tsum on any dtype (used with symbolic values to compile sum plans)."""
    n = x.size
    if n >= V:
        nv = n // V
        vec = _row_sum(x[:nv * V].reshape(nv, V))
        f = 0.0
        for k in range(nv * V, n):
            f = f + x[k]
        for v in vec:
            f = f + v
        return f
    return _row_sum(x.reshape(n, 1))[0]


class _Sym:
    """Symbolic addend: a support element (leaf j) or the sum of two nodes. Adding an exact 0.0 returns the
    other operand, which is what IEEE addition does (x + 0 = x), so the tree records only real additions."""
    __slots__ = ("leaf", "a", "b")

    def __init__(self, leaf=None, a=None, b=None):
        self.leaf, self.a, self.b = leaf, a, b

    def __add__(self, o):
        if not isinstance(o, _Sym):
            if o == 0:
                return self
            raise ValueError("non-zero constant in a sparse sum plan")
        return _Sym(a=self, b=o)

    __radd__ = __add__


class SumPlan:
    """torch's cascade sum of an n-vector that is zero outside `support`, compiled to the additions it performs on the
    support values (bit-identical to the dense torch sum, apart from the sign of an exactly-zero result).

    kind: "contiguous" (torch.sum of a contiguous tensor, `lanes`) or "rowsum" (scalar row_sum with ilp 4: sums of
    strided views and the per-column sums of an outer reduction)."""

    def __init__(self, n: int, support, kind: str = "contiguous", lanes: int | None = None):
        V = default_lanes() if lanes is None else lanes
        support = np.asarray(support)
        x = np.zeros(n, dtype=object)
        for j, i in enumerate(support):
            x[i] = _Sym(leaf=j)
        root = _tsum_any(x, V) if kind == "contiguous" else _row_sum(x.reshape(n, 1))[0]
        self.m = len(support)
        self.ops, self.out = [], None
        if isinstance(root, _Sym):
            reg = {}
            stack = [(root, False)]
            while stack:                                  # iterative post-order: registers m, m+1, ...
                node, done = stack.pop()
                if node.leaf is not None:
                    reg[id(node)] = node.leaf
                elif done:
                    self.ops.append((reg[id(node.a)], reg[id(node.b)]))
                    reg[id(node)] = self.m + len(self.ops) - 1
                else:
                    stack.append((node, True)); stack.append((node.b, False)); stack.append((node.a, False))
            self.out = reg[id(root)]

    def __call__(self, vals) -> float:
        r = list(vals)
        for a, b in self.ops:
            r.append(r[a] + r[b])
        return 0.0 if self.out is None else float(r[self.out])


def tsum_strided(x) -> float:
    """torch.sum of a NON-contiguous 1-D-coalescable view (e.g. grad[..., 0] of a stacked (..., 2) tensor): the
    inner stride is not sizeof(double), so cascade_sum takes the scalar row_sum path (ilp 4, no vector lanes)."""
    x = np.asarray(x, np.float64).ravel()
    return float(_row_sum(x.reshape(-1, 1))[0])


# ---------------------------------------------------------------------------------------------- batched sums
def _multi_row_sum_b(R: np.ndarray) -> np.ndarray:
    """_multi_row_sum over axis -2 of R (..., size, k), batched over the leading axes."""
    size, k = R.shape[-2:]
    lead = R.shape[:-2]
    power = max(4, _ceil_log2(size) // 4)
    step = 1 << power
    mask = step - 1
    nfull = size // step
    z = np.zeros(lead + (k,))
    acc1 = acc2 = acc3 = z
    if nfull:
        B = np.cumsum(R[..., :nfull * step, :].reshape(lead + (nfull, step, k)), axis=-2)[..., -1, :]
        if nfull < 16 and power == 4:
            acc1 = np.cumsum(B, axis=-2)[..., -1, :]
        else:
            i = 0
            for b in range(nfull):
                i += step
                acc1 = acc1 + B[..., b, :]
                if i & (mask << power):
                    continue
                acc2 = acc2 + acc1; acc1 = z
                if i & (mask << (2 * power)):
                    continue
                acc3 = acc3 + acc2; acc2 = z
    rest = R[..., nfull * step:, :]
    acc0 = np.cumsum(rest, axis=-2)[..., -1, :] if rest.shape[-2] else z
    return ((acc0 + acc1) + acc2) + acc3


def _row_sum_b(X: np.ndarray) -> np.ndarray:
    """row_sum (ilp 4) over axis -2 of X (..., n, w) -> (..., w)."""
    n, w = X.shape[-2:]
    lead = X.shape[:-2]
    s_ilp = n // 4
    if s_ilp:
        part = _multi_row_sum_b(X[..., :4 * s_ilp, :].reshape(lead + (s_ilp, 4 * w))).reshape(lead + (4, w))
    else:
        part = np.zeros(lead + (4, w))
    p0 = part[..., 0, :]
    for r in range(4 * s_ilp, n):
        p0 = p0 + X[..., r, :]
    return ((p0 + part[..., 1, :]) + part[..., 2, :]) + part[..., 3, :]


def tsum_inner(X, lanes: int | None = None) -> np.ndarray:
    """torch X.sum(-1) for C-contiguous X (..., n): one cascade per row (vectorized_inner_sum / scalar row_sum)."""
    V = default_lanes() if lanes is None else lanes
    X = np.asarray(X, np.float64)
    n = X.shape[-1]
    lead = X.shape[:-1]
    if n >= V:
        nv = n // V
        vec = _row_sum_b(X[..., :nv * V].reshape(lead + (nv, V)))
        f = np.zeros(lead)
        for k in range(nv * V, n):
            f = f + X[..., k]
        for lane in range(V):
            f = f + vec[..., lane]
        return f
    return _row_sum_b(X[..., None])[..., 0]


def tsum_outer(X, lanes: int | None = None) -> np.ndarray:
    """torch reduction over axis -2 of C-contiguous X (..., n, k) with the k axis contiguous and kept
    (vectorized_outer_sum when k >= V, else scalar_outer_sum). Also torch's sum_to over broadcast leading dims:
    reshape those dims into n first."""
    V = default_lanes() if lanes is None else lanes
    X = np.asarray(X, np.float64)
    n, k = X.shape[-2:]
    out = np.empty(X.shape[:-2] + (k,))
    j = 0
    if k >= V:
        while j + 4 * V <= k:
            out[..., j:j + 4 * V] = _multi_row_sum_b(X[..., j:j + 4 * V]); j += 4 * V
        while j + V <= k:
            out[..., j:j + V] = _row_sum_b(X[..., j:j + V]); j += V
    else:
        while j + 4 <= k:
            out[..., j:j + 4] = _multi_row_sum_b(X[..., j:j + 4]); j += 4
    while j < k:
        out[..., j] = _row_sum_b(X[..., j:j + 1])[..., 0]; j += 1
    return out


# ---------------------------------------------------------------------------------------------- BLAS (ctypes)
class Blas:
    """ddot_ and daxpy_ of one BLAS library through ctypes (no copies, ~1 us per call).

    ddot_  is what torch.dot calls (BlasKernel.cpp dot_impl), so with the same library the bits are the same.
    daxpy_ (y += a*x) is computed with fused multiply-adds by OpenBLAS's kernels (ARMv8 FMLA/FMADD, Haswell+ FMA3),
           i.e. fma(x, a, y) = torch's y.add_(x, alpha=a); check_axpy_fused() verifies that on the running machine.
    The Jetson's torch links the system libopenblas.so.0 (LP64: int32 n, plain symbols). NumPy's wheel bundles an
    ILP64 OpenBLAS (int64 n, symbols suffixed _64_), used for tests on x86."""

    def __init__(self, path: str | None = None, ilp64: bool | None = None):
        if path is None:
            path = ctypes.util.find_library("openblas") or "libopenblas.so.0"
        self.path = path
        self.lib = ctypes.CDLL(path)
        if ilp64 is None:
            ilp64 = not hasattr(self.lib, "ddot_") and hasattr(self.lib, "ddot_64_")
        sfx = "_64_" if ilp64 else "_"
        it = ctypes.c_int64 if ilp64 else ctypes.c_int
        vp = ctypes.c_void_p
        self._ddot = getattr(self.lib, "ddot" + sfx)
        self._ddot.restype = ctypes.c_double
        self._ddot.argtypes = [vp, vp, vp, vp, vp]
        self._daxpy = getattr(self.lib, "daxpy" + sfx)
        self._daxpy.restype = None
        self._daxpy.argtypes = [vp, vp, vp, vp, vp, vp]
        self._n, self._one, self._a = it(0), it(1), ctypes.c_double(0.0)
        self._pn, self._pone, self._pa = (ctypes.addressof(self._n), ctypes.addressof(self._one),
                                          ctypes.addressof(self._a))

    def dot(self, x: np.ndarray, y: np.ndarray) -> float:
        self._n.value = x.size
        return self._ddot(self._pn, x.ctypes.data, self._pone, y.ctypes.data, self._pone)

    def dot_p(self, n: int, px: int, py: int) -> float:
        """ddot_ on raw addresses (contiguous float64)."""
        self._n.value = n
        return self._ddot(self._pn, px, self._pone, py, self._pone)

    def axpy_p(self, n: int, a: float, px: int, py: int) -> None:
        """y += a*x in place on raw addresses (contiguous float64)."""
        self._n.value = n
        self._a.value = a
        self._daxpy(self._pn, self._pa, px, self._pone, py, self._pone)

    def axpy(self, p: np.ndarray, d: np.ndarray, t) -> np.ndarray:
        """p + t*d with one rounding per element (new array)."""
        out = np.array(p, np.float64, copy=True)
        self._n.value = out.size
        self._a.value = float(t)
        self._daxpy(self._pn, self._pa, d.ctypes.data, self._pone, out.ctypes.data, self._pone)
        return out


def numpy_bundled_openblas() -> str | None:
    """Path of the OpenBLAS inside the NumPy wheel (x86 tests)."""
    import glob
    import os
    d = os.path.join(os.path.dirname(os.path.dirname(np.__file__)), "numpy.libs")
    hits = glob.glob(os.path.join(d, "libopenblas*.so*"))
    return hits[0] if hits else None


def check_axpy_fused(axpy, sizes=(1, 2, 3, 5, 15, 16, 17, 33, 4099), trials: int = 8) -> bool:
    """True if axpy(p, d, t) equals the correctly rounded fma(d, t, p) on random data of several lengths."""
    rng = np.random.default_rng(12345)
    for n in sizes:
        for _ in range(trials):
            p = rng.normal(size=n) * 10.0 ** rng.uniform(-4, 4, n)
            d = rng.normal(size=n) * 10.0 ** rng.uniform(-4, 4, n)
            t = float(rng.normal() * 10.0 ** rng.uniform(-3, 3))
            if not np.array_equal(axpy(p, d, t), fma(d, t, p)):
                return False
    return True


def fused_axpy(blas: Blas | None):
    """The fastest exact p.add(d, alpha=t) available: BLAS daxpy if fully fused; daxpy on 16-element blocks + exact
    fma emulation on the remainder if only the kernel's scalar tail is unfused (x86 OpenBLAS Haswell); else emulation."""
    def emulated(p, d, t):
        return fma(d, float(t), p)
    if blas is None:
        return emulated, "emulated"
    if check_axpy_fused(blas.axpy):
        return blas.axpy, "blas"

    def hybrid(p, d, t):
        n = p.size
        m = n & ~15
        out = blas.axpy(p, d, t) if m == n else np.concatenate([blas.axpy(p[:m], d[:m], t), fma(d[m:], float(t), p[m:])])
        return out
    if check_axpy_fused(hybrid):
        return hybrid, "blas+emulated tail"
    return emulated, "emulated"


# ---------------------------------------------------------------------------------------------- per-build choices
class TorchNumerics:
    """The rounding choices of one torch build, as measured (see the probe scripts / tests).

    Defaults = the Jetson's torch 2.8.0 wheel (jetson-ai-lab cu126, aarch64, CPU capability DEFAULT, system
    OpenBLAS 0.3.20 armv8), probed under qemu cortex-a78ae: lanes 2, dot/axpy = libopenblas.so.0 (daxpy fully fused),
    cos/sin/sqrt = libm, cross fused, norm not fused, (R,C,3).sum(-1) = (x2 + x0) + x1 (follows from lanes 2).

    lanes  Vectorized<double>::size()
    dot    torch.dot on 1-D float64 = the linked BLAS ddot_
    sum    torch.sum = cascade sum with `lanes`
    cos, sin  torch.cos / torch.sin of a 0-d float64 tensor (x86 AVX2: SLEEF u10; generic aarch64: libm)
    sqrt   torch.sqrt (x86: MKL VML, not always correctly rounded; generic aarch64: IEEE)
    cross_fused  CrossKernel's a_i*b_j - a_j*b_i compiled as fma(a_i, b_j, -(a_j*b_i)) (GCC contraction)
    norm_fused   2-norm reduce acc + x*x compiled as fma(x, x, acc)
    """

    def __init__(self, lanes=None, dot=None, cos=None, sin=None, sqrt=None, cross_fused=True, norm_fused=None,
                 blas=None, axpy=None):
        import math
        self.sqrt = sqrt or np.sqrt                     # the torch.sqrt op on a 0-d tensor (x86: MKL VML)
        self.lanes = default_lanes() if lanes is None else lanes
        self.blas = blas if blas is not None else (Blas() if dot is None or axpy is None else None)
        self.dot = dot if dot is not None else self.blas.dot
        if axpy is None:                                 # torch's p.add_(d, alpha=t): one rounding per element
            axpy, self.axpy_mode = fused_axpy(self.blas)
        else:
            self.axpy_mode = "given"
        self.axpy = axpy
        self.cos = cos or math.cos
        self.sin = sin or math.sin
        self.cross_fused = cross_fused
        if norm_fused is None:                           # measured: x86 AVX2 build contracts, Jetson aarch64 does not
            norm_fused = default_lanes() != 2
        self.norm_fused = norm_fused

    def sum(self, x) -> float:
        return tsum(x, self.lanes)

    def norm2(self, a, b):
        """torch.linalg.vector_norm over a last dim of size 2: sqrt((0 + a*a) + b*b), contracted or not."""
        # NormTwoOps::project is std::sqrt inside the reduction (correctly rounded), not the torch.sqrt op
        return np.sqrt(fma(b, b, a * a)) if self.norm_fused else np.sqrt(a * a + b * b)

    def cross(self, a, b):
        """torch.cross of two 3-vectors (CrossKernel.cpp: r_k = a_i b_j - a_j b_i)."""
        out = np.empty(3)
        for k, (i, j) in enumerate(((1, 2), (2, 0), (0, 1))):
            out[k] = float(fma(a[i], b[j], -(a[j] * b[i]))) if self.cross_fused else a[i] * b[j] - a[j] * b[i]
        return out
