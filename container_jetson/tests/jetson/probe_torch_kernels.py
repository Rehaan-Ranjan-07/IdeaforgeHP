"""Probe the torch build's CPU kernels that madcow_np replicates (run inside the Jetson image, on the Jetson or under
qemu cortex-a78ae). Expected on the Jetson (torch 2.8.0 jetson-ai-lab cu126, measured under qemu 2026-12-04):
  capability DEFAULT; sum lanes=2 mismatches []; axis/strided sums True; (R,C,3).sum(-1) tail-first True;
  torch.dot == ctypes ddot True; add_ ==fma 1.0000; daxpy fully fused True; norm plain 1.000;
  cross fma(ai,bj,-ajbi) 1.000; cos/sin/sqrt == libm 1.0000; index backward == bincount True.
Any other line means TorchNumerics' defaults must be updated for this build.

Version 7.1.0-draft (2026-12-04), branch madcow_optimization."""
import math
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "code"))
import numpy as np
import torch

from high_alt.image_proc.tirpp.lbfgs_np import fma
from high_alt.image_proc.tirpp.torch_numerics import (Blas, check_axpy_fused, tsum, tsum_inner, tsum_outer,
                                                     tsum_strided)

torch.set_num_threads(1)
rng = np.random.default_rng(0)


def r(*s):
    return rng.normal(size=s) * 10.0 ** rng.uniform(-3, 3, s)


print("capability", torch.backends.cpu.get_cpu_capability(), "threads", torch.get_num_threads())
V = 2
bad = [n for n in list(range(0, 70)) + [127, 128, 129, 1938, 1887, 2028, 4060, 5000] if torch.tensor(x := r(n)).sum().item() != tsum(x, V)]
print("sum (lanes=2) mismatching sizes:", bad)
ok = True
for shape, axis in [((40, 12, 2), 1), ((2028, 3), 0), ((40, 12), 1), ((300, 3), 1), ((300, 48), 1), ((500, 4, 2), 1)]:
    X = r(*shape); t = torch.tensor(X).sum(axis).numpy()
    m = tsum_inner(X, V) if axis == X.ndim - 1 else tsum_outer(X, V)
    ok &= np.array_equal(t, m)
print("axis sums equal:", ok)
X = r(39, 52, 2); print("strided sum equal:", torch.tensor(X)[..., 0].sum().item() == tsum_strided(X[..., 0]))
X = r(39, 52, 3); print("(R,C,3).sum(-1) sequential", np.array_equal(torch.tensor(X).sum(-1).numpy(), (X[..., 0] + X[..., 1]) + X[..., 2]),
                       "tail-first", np.array_equal(torch.tensor(X).sum(-1).numpy(), (X[..., 2] + X[..., 0]) + X[..., 1]))
b = Blas()                                                     # the libopenblas.so.0 torch links
import ctypes
f = b.lib.openblas_get_config; f.restype = ctypes.c_char_p; print("openblas:", f())
xs, ys = r(4060), r(4060)
print("torch.dot == ctypes ddot (same lib):", all(torch.tensor(a).dot(torch.tensor(c)).item() == b.dot(a, c) for a, c in [(r(n), r(n)) for n in (3, 6, 17, 4060, 4061)]))
p, d = r(4003), r(4003) * 1e-3
for t in (0.37311, -1.7e-3):
    tt = torch.tensor(p).add_(torch.tensor(d), alpha=t).numpy()
    print(f"add_(alpha={t}): ==fma {np.mean(tt == fma(d, t, p)):.4f}  ==plain {np.mean(tt == p + t * d):.4f}")
print("BLAS daxpy fully fused:", check_axpy_fused(b.axpy))
D = r(500, 2); tn = torch.tensor(D).norm(dim=-1).numpy()
print(f"norm(dim=-1): fused {np.mean(tn == np.sqrt(fma(D[:, 1], D[:, 1], D[:, 0] * D[:, 0]))):.3f} plain {np.mean(tn == np.sqrt(D[:, 0] * D[:, 0] + D[:, 1] * D[:, 1])):.3f}")
A, B = r(400, 3), r(400, 3)
tc = np.stack([torch.cross(torch.tensor(a), torch.tensor(c), dim=0).numpy() for a, c in zip(A, B)])
for k, (i, j) in enumerate([(1, 2), (2, 0), (0, 1)]):
    print(f"cross[{k}]: plain {np.mean(tc[:, k] == A[:, i] * B[:, j] - A[:, j] * B[:, i]):.3f} fma(ai,bj,-ajbi) {np.mean(tc[:, k] == fma(A[:, i], B[:, j], -(A[:, j] * B[:, i]))):.3f} fma(-aj,bi,aibj) {np.mean(tc[:, k] == fma(-A[:, j], B[:, i], A[:, i] * B[:, j])):.3f}")
xs = rng.uniform(-3, 3, 1500)
for name, tf, mf in (("cos", torch.cos, math.cos), ("sin", torch.sin, math.sin), ("sqrt", torch.sqrt, math.sqrt)):
    v = np.abs(xs) if name == "sqrt" else xs
    t0 = np.array([tf(torch.tensor(u, dtype=torch.float64)).item() for u in v])
    tv = tf(torch.tensor(v)).numpy()
    print(f"0-d {name} == libm {np.mean(t0 == np.array([mf(u) for u in v])):.4f} | vector {name} == libm {np.mean(tv == np.array([mf(u) for u in v])):.4f}")
N = 300; idx = rng.integers(0, N, size=(40, 12, 4)); g = r(40, 12, 4, 2)
fl = torch.zeros(N, 2, dtype=torch.float64, requires_grad=True); fl[torch.tensor(idx)].backward(torch.tensor(g))
print("index backward == bincount:", np.array_equal(fl.grad.numpy(), np.stack([np.bincount(idx.ravel(), g[..., k].ravel(), N) for k in (0, 1)], 1)))
