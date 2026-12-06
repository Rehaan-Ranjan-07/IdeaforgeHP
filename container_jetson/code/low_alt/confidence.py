"""Vendored verbatim from final_low_jet/code/final/confidence.py (6 Dec 2026 package, low_alt 2.2.0); the original docstring follows.

Confidence of an F'' answer: a-contrario posterior over the distinct places the verifiers found. No fitted numbers.

The problem statement's confidence column is optional and not scored ("a confident wrong answer is treated as worse than no answer"),
so it is built to be honest rather than tuned: every input is a count the verifiers already produce, and every constant is one the
pipeline already uses.

1. Evidence of one verified place = 1 / NFA (number of false alarms: how many matches this good are expected by chance among
   all the tests made, if the place were wrong; Moisan & Stival 2004, ORSA / AC-RANSAC).
   - D (MINIMA + RANSAC similarity on a 512 x 512 px crop): n putative matches, k inliers within eps = REPROJ_PX px.
     Under the null a match lands within eps of the model by chance with p = pi eps^2 / A (A = crop area).
     NFA_D = N_tests * (n - s) * C(n, k) * C(k, s) * p^(k - s), s = 2 points per similarity, N_tests = candidates matched.
   - B (block test): it reports sig = -log10 P(block agreement by chance) and answers iff sig >= thr = log10(N / (1/3));
     NFA_B = N * 10^-sig with N = 10^thr / 3 (= its places), so B answers exactly when NFA_B <= 1/3.
2. Places closer than 2 sigma (the E0 agreement radius) are one place; a place's evidence is the MAX of its verifiers' evidence
   (D and B see the same image pair, so multiplying would over-claim).
3. Equal prior over places (the start offset is uniform, problem statement) + a "none of them" hypothesis of weight 1
   (the a-contrario unit: NFA = 1 is evidence 1):
       confidence = w_answer / (1 + sum_j w_j),   w = 1 / NFA
   It falls when the evidence is weak (NFA near 1) and when a second distinct place is about as good (repeated structure).

It measures "is this the right PLACE", not the precision within it (a right place can still be > 1 sigma off, e.g. Pokaran's
timing shift at low altitude). Refusals get no confidence (empty).
"""
import math

CROP_PX = 512           # 320 px frame x CROP_SCALE 1.6 (x3_rerank.py); matched at full size (WORK_MAX 640 > 512)
EPS_PX = 4.0            # x3_rerank.REPROJ_PX: the RANSAC inlier radius
S_MIN = 2               # points that fix a similarity (estimateAffinePartial2D)
LOG10_P = math.log10(math.pi * EPS_PX ** 2 / CROP_PX ** 2)


def _log10_comb(n, k):
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) / math.log(10)


def log10_nfa_d(matches, inliers, n_tests):
    """log10 NFA of one X3 fit (n putative matches, k inliers), among n_tests matched candidates."""
    n, k = int(matches), int(inliers)
    if k <= S_MIN or n < k:
        return 0.0
    return (math.log10(max(n_tests, 1)) + math.log10(max(n - S_MIN, 1)) + _log10_comb(n, k) + _log10_comb(k, S_MIN)
            + (k - S_MIN) * LOG10_P)


def log10_nfa_d_frame(inliers, null_inliers, n_tests):
    """log10 NFA of an X3 fit against THIS frame's own null: the inlier counts the same query reached on the other (distinct,
    almost always wrong) candidate places. Distribution-free one-sided Chebyshev (Cantelli) bound, no fitted number:
        P(X >= k) <= var / (var + (k - mu)^2)   for k > mu
    Matches of a learned matcher are spatially correlated, so the uniform-independent null of log10_nfa_d is far too optimistic
    (wrong places reach 20+ inliers); this one is measured on the image itself. Needs >= 3 null samples, else None."""
    xs = [float(x) for x in null_inliers]
    if len(xs) < 3:
        return None
    mu = sum(xs) / len(xs)
    var = max(sum((x - mu) ** 2 for x in xs) / (len(xs) - 1), 1.0)     # >= 1 inlier^2: counts are integers
    k = float(inliers)
    p = 1.0 if k <= mu else var / (var + (k - mu) ** 2)
    return math.log10(max(n_tests, 1) * p)


def log10_nfa_b(sig, thr):
    """log10 NFA of B's block test: N * 10^-sig with N = 10^thr / 3."""
    return thr - math.log10(3.0) - sig


def confidence(answer_en, places, radius_m):
    """answer_en: (e, n) of the answer; places: [(e, n, log10_nfa)] for every verified place (D's valid fits, B's checked place);
    radius_m: places closer than this are one place (2 sigma). Returns the posterior of the answer's place, 0..1."""
    clusters = []                                       # [e, n, best log10 evidence]
    for e, n, lnfa in sorted(places, key=lambda p: p[2]):
        lw = -lnfa
        for c in clusters:
            if math.hypot(e - c[0], n - c[1]) <= radius_m:
                c[2] = max(c[2], lw)
                break
        else:
            clusters.append([e, n, lw])
    mine = [c for c in clusters if math.hypot(answer_en[0] - c[0], answer_en[1] - c[1]) <= radius_m]
    if not mine:
        return 0.0
    lw1 = max(c[2] for c in mine)
    others = [c[2] for c in clusters if c not in mine]
    # 1 / (1 + sum_j w_j / w_1 + 1 / w_1), in logs (evidence can be 1e40)
    tot = 10 ** (-lw1) + sum(10 ** (lw - lw1) for lw in others)
    return 1.0 / (1.0 + tot)
