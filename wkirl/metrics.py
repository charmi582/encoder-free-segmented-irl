"""Boundary F1 with one-to-one matching, group-equal means and paired bootstrap over task groups."""
import collections
import numpy as np
from scipy.optimize import linear_sum_assignment


def match_counts(pred, ref, tol):
    pred, ref = list(pred), list(ref)
    if not pred and not ref:
        return 0, 0, 0
    if not pred or not ref:
        return 0, len(pred), len(ref)
    C = np.array([[0 if abs(p - r) <= tol else 1 for r in ref] for p in pred])
    ri, ci = linear_sum_assignment(C)
    tp = int((C[ri, ci] == 0).sum())
    return tp, len(pred) - tp, len(ref) - tp


def boundary_f1(pred, ref, tol=5):
    tp, fp, fn = match_counts(pred, ref, tol)
    den = 2 * tp + fp + fn
    return 2 * tp / den if den > 0 else 1.0


def group_mean(values, groups):
    d = collections.defaultdict(list)
    for v, g in zip(values, groups):
        d[g].append(v)
    return float(np.mean([np.mean(x) for x in d.values()]))


def paired_bootstrap(a, b, groups, n=5000, seed=582):
    """Equal-group mean of (a - b) with a 95% percentile interval; task groups are resampled."""
    rng = np.random.default_rng(seed)
    d = collections.defaultdict(list)
    for x, y, g in zip(a, b, groups):
        d[g].append(x - y)
    gm = np.array([np.mean(v) for v in d.values()])
    boot = np.array([gm[rng.integers(0, len(gm), len(gm))].mean() for _ in range(n)])
    return float(gm.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
