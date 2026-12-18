"""Training-free per-frame wavelet descriptor (501-D).

Layout (index ranges into the 501-D vector):
    0:234   2D-DWT (db4, 4 levels) statistics of R, G, B
    234:312 2D-DWT statistics of the gray image
    312:438 2D-DWT (2 levels) statistics of the channel differences R-G, G-B, R-B
    438:486 16-bin histograms of R, G, B
    486:492 gradient-magnitude statistics
    492:501 colour moments (mean, std, kurtosis) of R, G, B
Each sub-band is summarised by six statistics: mean, std, max |x|, energy, entropy, kurtosis.
"""
import numpy as np
import pywt

EPS = 1e-10
WAVELET_SLICE = slice(0, 438)


def stats6(s):
    s = np.asarray(s, np.float64).ravel()
    if s.size == 0:
        return np.zeros(6)
    mu = s.mean()
    sd = np.sqrt(((s - mu) ** 2).mean())
    mx = np.abs(s).max()
    energy = (s ** 2).mean()
    kurt = (((s - mu) ** 4).mean() / sd ** 4 - 3) if sd > EPS else 0.0
    total = np.abs(s).sum()
    if total > EPS:
        p = np.abs(s) / total
        p = p[p > EPS]
        ent = -(p * np.log2(p)).sum()
    else:
        ent = 0.0
    return np.array([mu, sd, mx, energy, ent, kurt])


def wav_stats(channel, level, wavelet="db4"):
    coeffs = pywt.wavedec2(channel, wavelet, level=level)
    out = [stats6(coeffs[0])]
    for detail in coeffs[1:]:
        for band in detail:
            out.append(stats6(band))
    return np.concatenate(out)  # (1 + 3*level) * 6


def descriptor(img, wavelet="db4"):
    """img: (H, W, 3) uint8 RGB frame -> (501,) float32."""
    x = img.astype(np.float64) / 255.0
    R, G, B = x[..., 0], x[..., 1], x[..., 2]
    gray = x.mean(-1)
    f = [wav_stats(c, 4, wavelet) for c in (R, G, B)]
    f.append(wav_stats(gray, 4, wavelet))
    f += [wav_stats(a - b, 2, wavelet) for a, b in ((R, G), (G, B), (R, B))]
    for c in (R, G, B):
        f.append(np.histogram(c, bins=16, range=(0, 1))[0] / c.size)
    gy, gx = np.gradient(gray)
    f.append(stats6(np.sqrt(gx ** 2 + gy ** 2)))
    for c in (R, G, B):
        v = c.ravel()
        mu, sd = v.mean(), v.std()
        k = (((v - mu) ** 4).mean() / sd ** 4 - 3) if sd > EPS else 0.0
        f.append(np.array([mu, sd, k]))
    return np.concatenate(f).astype(np.float32)


def sequence_descriptor(frames):
    return np.stack([descriptor(f) for f in frames])
