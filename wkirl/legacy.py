"""R1 (submitted manuscript) front end, kept only to reproduce the R1 numbers:
per-sequence z-score -> PCA (<=500) -> RBF KPCA (95% variance) -> ruptures KernelCPD -> lambda = 0.25.
The final pipeline (wkirl.segmentation) drops KPCA and selects lambda on the validation split.
"""
import numpy as np
import ruptures as rpt
from sklearn.decomposition import PCA, KernelPCA

from .segmentation import zscore, median_gamma, max_segments, select_m


def kpca_coords(F, var=0.95):
    X = zscore(F)
    if X.shape[1] > 500:
        X = PCA(n_components=min(500, len(X) - 1)).fit_transform(X)
    kp = KernelPCA(kernel="rbf", gamma=median_gamma(X), eigen_solver="dense").fit(X)
    lam = kp.eigenvalues_
    lam = lam[lam > 1e-12]
    k = np.searchsorted(np.cumsum(lam) / lam.sum(), var) + 1
    return kp.transform(X)[:, :k]


def kts_ruptures(Z, M):
    algo = rpt.KernelCPD(kernel="rbf", params={"gamma": median_gamma(Z)}, min_size=1).fit(Z)
    out = {1: ([], algo.cost.error(0, len(Z)))}
    for m in range(2, M + 1):
        bk = algo.predict(n_bkps=m - 1)
        out[m] = (bk[:-1], algo.cost.sum_of_costs(bk))
    return out


def r1_segment(F, lam=0.25):
    res = kts_ruptures(kpca_coords(F), max_segments(len(F)))
    return res[select_m(res, len(F), lam)][0]
