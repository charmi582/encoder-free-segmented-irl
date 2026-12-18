"""Phase-indexed reward features and max-margin IRL over a finite policy bank.

Reward: r_W(t) = w_{q_t}^T z_t, i.e. Psi_t = e_{q_t} (x) z_t (Section 4 of the paper).
Feature expectation per trajectory, two aggregations:
    'disc': sum_t (1 - gamma) gamma^t Psi_t           (paper, Eq. feature expectation)
    'mean': per-phase average of z_t                    (pace-invariant variant)
Max-margin weights come from the dual: project mu_E onto the convex hull of the bank (Frank-Wolfe),
W = (mu_E - proj) / ||mu_E - proj|| (Abbeel & Ng, 2004).
"""
import numpy as np


def phase_index(N, cuts):
    q = np.zeros(N, int)
    for c in cuts:
        q[c:] += 1
    return q


def feature_expectation(z, cuts, n_phases, agg="mean", gamma=0.99):
    N = len(z)
    q = phase_index(N, cuts)
    P = np.zeros((n_phases, z.shape[1]))
    if agg == "disc":
        w = (1 - gamma) * gamma ** np.arange(N)
        np.add.at(P, q, w[:, None] * z)
    else:
        for j in range(n_phases):
            if (q == j).any():
                P[j] = z[q == j].mean(0)
    return P.ravel()


def max_margin_weights(mu_expert, bank, iters=3000):
    B = np.stack(bank)
    a = np.ones(len(bank)) / len(bank)
    for _ in range(iters):
        p = a @ B
        j = np.argmin(B @ (p - mu_expert))
        d = -a.copy()
        d[j] += 1
        dd = d @ B
        den = dd @ dd
        if den < 1e-18:
            break
        a += np.clip(-(p - mu_expert) @ dd / den, 0, 1) * d
    r = mu_expert - a @ B
    return r / max(np.linalg.norm(r), 1e-12), float(np.linalg.norm(r))


# ---- test-time trajectory perturbations (use reference cuts; never seen by the methods) ----
def _segments(refs, N):
    b = [0] + list(refs) + [N]
    return [(b[i], b[i + 1]) for i in range(len(b) - 1)]


def pace_change(refs, N, rng):
    """Play one subtask at 0.5x or 2x speed; order unchanged (still expert behaviour)."""
    S = _segments(refs, N)
    j = rng.integers(len(S))
    f = rng.choice([0.5, 2.0])
    idx, new_refs = [], []
    for i, (a, b) in enumerate(S):
        n = max(2, int(round((b - a) * f))) if i == j else b - a
        idx += list(np.round(np.linspace(a, b - 1, n)).astype(int))
        if i < len(S) - 1:
            new_refs.append(len(idx))
    return np.array(idx), new_refs


def order_swap(refs, N, rng):
    """Swap two adjacent subtasks: same content, wrong order (Proposition 2 cancellation case)."""
    S = _segments(refs, N)
    j = rng.integers(len(S) - 1)
    order = list(range(len(S)))
    order[j], order[j + 1] = order[j + 1], order[j]
    idx, new_refs = [], []
    for c, i in enumerate(order):
        a, b = S[i]
        idx += list(range(a, b))
        if c < len(S) - 1:
            new_refs.append(len(idx))
    return np.array(idx), new_refs
