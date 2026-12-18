"""Kernel temporal segmentation (KTS) with an exact dynamic program and a penalised count selection.

Final front end: per-sequence z-score -> RBF kernel (bandwidth = c / median squared distance)
-> exact DP for every segment count m = 1..M -> m* = argmin L(m) + lambda * m * log N.
"""
import numpy as np


def zscore(F):
    F = np.asarray(F, np.float64)
    mu, sd = F.mean(0), F.std(0)
    sd[sd < 1e-12] = 1.0
    return (F - mu) / sd


def sq_dists(Z):
    sq = (Z ** 2).sum(1)
    return np.maximum(sq[:, None] + sq[None, :] - 2 * Z @ Z.T, 0)


def median_gamma(Z):
    d2 = sq_dists(Z)
    v = d2[np.triu_indices(len(d2), 1)]
    v = v[v > 0]
    return 1.0 / np.median(v) if v.size else 1.0


def max_segments(N):
    return max(1, min(20, N // 2, N - 1))


def kts_all(Z, M, gamma, min_size=1):
    """Exact KTS for every m <= M. Returns {m: (cuts, L(m))}; cuts are segment start indices."""
    Z = np.asarray(Z, np.float64)
    N = len(Z)
    K = np.exp(-gamma * sq_dists(Z))
    S = np.zeros((N + 1, N + 1))
    S[1:, 1:] = K.cumsum(0).cumsum(1)
    a = np.arange(N + 1)[:, None]
    b = np.arange(N + 1)[None, :]
    block = S[b, b] - S[a, b] - S[b, a] + S[a, a]
    length = (b - a).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        C = length - block / length          # within-segment kernel scatter of [a, b)
    C[(b - a) < min_size] = np.inf
    D = np.full((M + 1, N + 1), np.inf)
    A = np.zeros((M + 1, N + 1), int)
    D[1] = C[0]
    for m in range(2, M + 1):
        T = D[m - 1][:, None] + C
        A[m] = T.argmin(0)
        D[m] = T[A[m], np.arange(N + 1)]
    out = {}
    for m in range(1, M + 1):
        if not np.isfinite(D[m, N]):
            continue
        cuts, end = [], N
        for k in range(m, 1, -1):
            end = A[k, end]
            cuts.append(int(end))
        out[m] = (sorted(cuts), float(D[m, N]))
    return out


def select_m(res, N, lam):
    return min(res, key=lambda m: (res[m][1] + lam * m * np.log(N), m))


def front_end(F, bandwidth=2.0, M=None):
    """F: (N, d) per-frame descriptors -> {m: (cuts, L(m))}."""
    Z = zscore(F)
    M = M or max_segments(len(Z))
    return kts_all(Z, M, bandwidth * median_gamma(Z))


def segment(F, lam=1.8577, bandwidth=2.0):
    """Final configuration (selected on the validation split). Returns cut indices."""
    res = front_end(F, bandwidth)
    return res[select_m(res, len(F), lam)][0]


def uniform_cuts(N, m):
    return [int(round(N * k / m)) for k in range(1, m)]


def random_cuts(N, m, rng):
    return sorted(rng.choice(np.arange(1, N), size=m - 1, replace=False).tolist()) if m > 1 else []
