# low_alt 1.1.0 (2026-12-04). Copy of high_alt/image_proc/tirpp/lbfgs_np.py; only the imports differ (test_low_alt_copies_in_sync).
"""NumPy port of torch.optim.LBFGS(line_search_fn="strong_wolfe") (torch 2.8.0, torch/optim/lbfgs.py), for one flat
float64 parameter vector and a function that returns (loss, gradient).

The control flow, the constants and the order of the scalar operations are copied line by line from torch, so the
optimiser takes the same decisions (number of iterations, line-search brackets, stopping tests). What cannot be copied
is the low-order bits of the vector reductions: torch's dot/sum (MKL or OpenBLAS, cascade sums) and NumPy's
(OpenBLAS ddot, pairwise sums) add in a different order. Those differ in the last bit (~1e-16 relative).

torch's `p.add_(d, alpha=t)` is a fused multiply-add (one rounding: checked bit-exact against exact rational arithmetic
on torch 2.8.0 CPU, vector body and scalar tail). With `exact_fma=True` the same updates use fma() below, which
reproduces that single rounding in NumPy; with False they use p + t * d (two roundings, last-bit difference on ~0.2 % of
elements, ~10x cheaper).

Version 7.1.0 (2026-12-04). Target: Python 3.10, numpy 1.26.4.
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------------------------- fused multiply-add
# fma(a, b, c) = RN(a * b + c) with ONE rounding, from round-to-nearest float64 operations only:
#   ExactMult (Dekker 1971, Veltkamp splitting): a * b = uh + ul exactly
#   TwoSum (Knuth / Moller):                     c + uh = th + tl exactly
#   v = RO(tl + ul)  (round-to-odd, from TwoSum + one nextafter), result = RN(th + v)
# Boldo & Melquiond, "Emulation of FMA and correctly rounded sums: proved algorithms using rounding to odd",
# IEEE Trans. Computers 57(4), 2008, Algorithm 5. Exact for binary64 without overflow / underflow (|a*b| > ~1e-290);
# every input in this solver is far from both. NumPy ufuncs are never contracted into hardware FMAs, so each line
# below is one IEEE operation.
_SPLIT = 134217729.0                                  # 2**27 + 1


def _split(a):
    g = _SPLIT * a
    hi = g - (g - a)
    return hi, a - hi


def _two_prod(a, b):
    p = a * b
    ah, al = _split(a)
    bh, bl = _split(b)
    return p, al * bl - (((p - ah * bh) - al * bh) - ah * bl)


def _two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def _round_odd_sum(a, b):
    s, e = _two_sum(a, b)
    even = (np.asarray(s).view(np.int64) & 1) == 0
    fix = (e != 0) & even                              # inexact and s has an even last bit: take the odd neighbour
    return np.where(fix, np.nextafter(s, np.where(e > 0, np.inf, -np.inf)), s)


def fma(a, b, c):
    """Correctly rounded a * b + c, elementwise, float64."""
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64); c = np.asarray(c, np.float64)
    uh, ul = _two_prod(a, b)
    th, tl = _two_sum(c, uh)
    return th + _round_odd_sum(tl, ul)


def _axpy_fma(p, d, t):                                # torch: p.add(d, alpha=t)
    return fma(d, float(t), p)


def _axpy_plain(p, d, t):
    return p + float(t) * d


def _axpy_plain_(p, d, t, buf):
    """In place: p += t * d (same two roundings as p + t * d)."""
    np.multiply(d, t, out=buf)
    p += buf
    return p


# ---------------------------------------------------------------------------------------------- 0-d tensors
class T0:
    """A float64 value that behaves like torch's 0-d float64 tensor in Python arithmetic.

    torch/_tensor.py implements `number / tensor` as `tensor.reciprocal() * number` (two roundings), while
    `tensor / number`, `+`, `-`, `*` and `**2` are single IEEE operations. torch's LBFGS mixes Python floats with
    0-d tensors (dot products, sums, steps derived from them), e.g. `3 * (f1 - f2) / (x1 - x2)` in
    _cubic_interpolate, so which values are tensors changes the rounding. Wrapping exactly the values that are
    tensors in torch reproduces it."""
    __slots__ = ("v",)

    def __init__(self, v):
        self.v = float(v.v if isinstance(v, T0) else v)

    @staticmethod
    def _f(o):
        return o.v if isinstance(o, T0) else o

    def __float__(self): return self.v
    def __repr__(self): return f"T0({self.v!r})"
    def __add__(self, o): return T0(self.v + T0._f(o))
    def __radd__(self, o): return T0(T0._f(o) + self.v)
    def __sub__(self, o): return T0(self.v - T0._f(o))
    def __rsub__(self, o): return T0(T0._f(o) - self.v)
    def __mul__(self, o): return T0(self.v * T0._f(o))
    def __rmul__(self, o): return T0(T0._f(o) * self.v)
    def __truediv__(self, o): return T0(self.v / T0._f(o))
    def __rtruediv__(self, o): return T0((1.0 / self.v) * T0._f(o))          # reciprocal() * other
    def __neg__(self): return T0(-self.v)
    def __abs__(self): return T0(abs(self.v))
    def __pow__(self, p): return T0(self.v * self.v) if p == 2 else T0(self.v ** p)
    def __lt__(self, o): return self.v < T0._f(o)
    def __le__(self, o): return self.v <= T0._f(o)
    def __gt__(self, o): return self.v > T0._f(o)
    def __ge__(self, o): return self.v >= T0._f(o)
    def __eq__(self, o): return self.v == T0._f(o)
    def __hash__(self): return hash(self.v)


def _sqrt(x, sqrt=np.sqrt):
    return T0(sqrt(x.v)) if isinstance(x, T0) else np.sqrt(x)


# ---------------------------------------------------------------------------------------------- strong Wolfe
def _cubic_interpolate(x1, f1, g1, x2, f2, g2, bounds=None, sqrt=np.sqrt):
    if bounds is not None:
        xmin_bound, xmax_bound = bounds
    else:
        xmin_bound, xmax_bound = (x1, x2) if x1 <= x2 else (x2, x1)
    d1 = g1 + g2 - 3 * (f1 - f2) / (x1 - x2)
    d2_square = d1 ** 2 - g1 * g2
    if d2_square >= 0:
        d2 = _sqrt(d2_square, sqrt)
        if x1 <= x2:
            min_pos = x2 - (x2 - x1) * ((g2 + d2 - d1) / (g2 - g1 + 2 * d2))
        else:
            min_pos = x1 - (x1 - x2) * ((g1 + d2 - d1) / (g1 - g2 + 2 * d2))
        return min(max(min_pos, xmin_bound), xmax_bound)
    return (xmin_bound + xmax_bound) / 2.0


def _strong_wolfe(obj_func, x, t, d, f, g, gtd, c1=1e-4, c2=0.9, tolerance_change=1e-9, max_ls=25, dot=np.dot,
                  sqrt=np.sqrt):
    d_norm = np.abs(d).max()
    g = g.copy()
    f_new, g_new = obj_func(x, t, d)
    ls_func_evals = 1
    gtd_new = dot(g_new, d)
    t_prev, f_prev, g_prev, gtd_prev = 0, f, g, gtd
    done = False
    ls_iter = 0
    while ls_iter < max_ls:
        if f_new > (f + c1 * t * gtd) or (ls_iter > 1 and f_new >= f_prev):
            bracket, bracket_f, bracket_g, bracket_gtd = [t_prev, t], [f_prev, f_new], [g_prev, g_new.copy()], [gtd_prev, gtd_new]
            break
        if abs(gtd_new) <= -c2 * gtd:
            bracket, bracket_f, bracket_g = [t], [f_new], [g_new]
            done = True
            break
        if gtd_new >= 0:
            bracket, bracket_f, bracket_g, bracket_gtd = [t_prev, t], [f_prev, f_new], [g_prev, g_new.copy()], [gtd_prev, gtd_new]
            break
        min_step = t + 0.01 * (t - t_prev)
        max_step = t * 10
        tmp = t
        t = _cubic_interpolate(t_prev, f_prev, gtd_prev, t, f_new, gtd_new, bounds=(min_step, max_step), sqrt=sqrt)
        t_prev, f_prev, g_prev, gtd_prev = tmp, f_new, g_new.copy(), gtd_new
        f_new, g_new = obj_func(x, t, d)
        ls_func_evals += 1
        gtd_new = dot(g_new, d)
        ls_iter += 1
    if ls_iter == max_ls:
        bracket, bracket_f, bracket_g = [0, t], [f, f_new], [g, g_new]

    insuf_progress = False
    low_pos, high_pos = (0, 1) if bracket_f[0] <= bracket_f[-1] else (1, 0)
    while not done and ls_iter < max_ls:
        if abs(bracket[1] - bracket[0]) * d_norm < tolerance_change:
            break
        t = _cubic_interpolate(bracket[0], bracket_f[0], bracket_gtd[0], bracket[1], bracket_f[1], bracket_gtd[1],
                               sqrt=sqrt)
        eps = 0.1 * (max(bracket) - min(bracket))
        if min(max(bracket) - t, t - min(bracket)) < eps:
            if insuf_progress or t >= max(bracket) or t <= min(bracket):
                if abs(t - max(bracket)) < abs(t - min(bracket)):
                    t = max(bracket) - eps
                else:
                    t = min(bracket) + eps
                insuf_progress = False
            else:
                insuf_progress = True
        else:
            insuf_progress = False
        f_new, g_new = obj_func(x, t, d)
        ls_func_evals += 1
        gtd_new = dot(g_new, d)
        ls_iter += 1
        if f_new > (f + c1 * t * gtd) or f_new >= bracket_f[low_pos]:
            bracket[high_pos], bracket_f[high_pos] = t, f_new
            bracket_g[high_pos], bracket_gtd[high_pos] = g_new.copy(), gtd_new
            low_pos, high_pos = (0, 1) if bracket_f[0] <= bracket_f[1] else (1, 0)
        else:
            if abs(gtd_new) <= -c2 * gtd:
                done = True
            elif gtd_new * (bracket[high_pos] - bracket[low_pos]) >= 0:
                bracket[high_pos], bracket_f[high_pos] = bracket[low_pos], bracket_f[low_pos]
                bracket_g[high_pos], bracket_gtd[high_pos] = bracket_g[low_pos], bracket_gtd[low_pos]
            bracket[low_pos], bracket_f[low_pos] = t, f_new
            bracket_g[low_pos], bracket_gtd[low_pos] = g_new.copy(), gtd_new
    return bracket_f[low_pos], bracket_g[low_pos], bracket[low_pos], ls_func_evals


# ---------------------------------------------------------------------------------------------- L-BFGS
def lbfgs(fg, x0, lr=1.0, max_iter=20, max_eval=None, tolerance_grad=1e-7, tolerance_change=1e-9, history_size=100,
          exact_fma=False, nm=None):
    """One torch.optim.LBFGS(...).step(closure) with line_search_fn="strong_wolfe", from a fresh optimiser.

    fg(x) -> (loss: float, grad: float64 array like x). Returns (x, n_evals).
    nm: torch-exact numerics (torch_numerics.TorchNumerics): torch's dot (the same BLAS ddot_), torch's cascade sum
    for abs().sum() and fused add_(alpha); every vector operation then rounds as in torch. None: NumPy's own."""
    if nm is not None:                                  # values that are 0-d tensors in torch become T0
        exact_fma = True
        dot, asum = (lambda a, b: T0(nm.dot(a, b))), (lambda a: T0(nm.sum(np.abs(a))))
        axpy = nm.axpy
    else:
        dot, asum = np.dot, (lambda a: np.abs(a).sum())
        axpy = _axpy_fma if exact_fma else _axpy_plain
    if max_eval is None:
        max_eval = max_iter * 5 // 4
    x = np.array(x0, np.float64, copy=True)
    loss, flat_grad = fg(x)
    loss = float(loss)
    current_evals = 1
    if np.abs(flat_grad).max() <= tolerance_grad:
        return x, current_evals

    d = t = old_dirs = old_stps = ro = H_diag = prev_flat_grad = None
    al = [None] * history_size
    blas = getattr(nm, "blas", None)
    fast_blas = nm is not None and blas is not None and getattr(nm, "axpy_mode", "") == "blas"
    dptr, sptr = [], []
    n_iter = 0
    while n_iter < max_iter:
        n_iter += 1
        if n_iter == 1:
            d = -flat_grad
            old_dirs, old_stps, ro = [], [], []
            H_diag = 1
        else:
            y = flat_grad - prev_flat_grad
            s = d * float(t)
            ys = dot(y, s)
            if ys > 1e-10:
                if len(old_dirs) == history_size:
                    old_dirs.pop(0); old_stps.pop(0); ro.pop(0)
                    if fast_blas:
                        dptr.pop(0); sptr.pop(0)
                old_dirs.append(y); old_stps.append(s); ro.append(1.0 / ys)
                if fast_blas:                              # addresses of the (immutable) history vectors
                    dptr.append(y.ctypes.data); sptr.append(s.ctypes.data)
                H_diag = ys / dot(y, y)
            num_old = len(old_dirs)
            q = -flat_grad
            if fast_blas:                                  # same arithmetic, in place on cached addresses
                n = q.size
                qp = q.ctypes.data
                for i in range(num_old - 1, -1, -1):
                    al[i] = T0(blas.dot_p(n, sptr[i], qp)) * ro[i]
                    blas.axpy_p(n, float(-al[i]), dptr[i], qp)
                r = q * float(H_diag)
                rp = r.ctypes.data
                for i in range(num_old):
                    be_i = T0(blas.dot_p(n, dptr[i], rp)) * ro[i]
                    blas.axpy_p(n, float(al[i] - be_i), sptr[i], rp)
            elif exact_fma:
                for i in range(num_old - 1, -1, -1):
                    al[i] = dot(old_stps[i], q) * ro[i]
                    q = axpy(q, old_dirs[i], -al[i])
                r = q * float(H_diag)
                for i in range(num_old):
                    be_i = dot(old_dirs[i], r) * ro[i]
                    r = axpy(r, old_stps[i], al[i] - be_i)
            else:                                              # same arithmetic, no temporaries
                buf = np.empty_like(q)
                for i in range(num_old - 1, -1, -1):
                    al[i] = old_stps[i].dot(q) * ro[i]
                    _axpy_plain_(q, old_dirs[i], -al[i], buf)
                r = q * H_diag
                for i in range(num_old):
                    be_i = old_dirs[i].dot(r) * ro[i]
                    _axpy_plain_(r, old_stps[i], al[i] - be_i, buf)
            d = r
        prev_flat_grad = flat_grad.copy()
        prev_loss = loss
        t = (min(1.0, 1.0 / asum(flat_grad)) * lr) if n_iter == 1 else lr
        gtd = dot(flat_grad, d)
        if gtd > -tolerance_change:
            break

        def obj_func(x_, t_, d_):
            f_, g_ = fg(axpy(x_, d_, t_))
            return float(f_), g_

        loss, flat_grad, t, ls_func_evals = _strong_wolfe(obj_func, x, t, d, loss, flat_grad, gtd, dot=dot,
                                                          sqrt=(nm.sqrt if nm is not None else np.sqrt))
        x = axpy(x, d, t)
        opt_cond = np.abs(flat_grad).max() <= tolerance_grad
        current_evals += ls_func_evals
        if n_iter == max_iter or current_evals >= max_eval or opt_cond:
            break
        if np.abs(d * float(t)).max() <= tolerance_change:
            break
        if abs(loss - prev_loss) < tolerance_change:
            break
    return x, current_evals
