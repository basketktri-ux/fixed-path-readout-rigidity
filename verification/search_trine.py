"""Direct multistart search for mean Helstrom success with exact targets.
No evaluation of the analytic cyclic formula is used by the optimizer.
Dependencies: numpy and scipy. A local check, never a global certificate.
"""

import json
import numpy as np
import scipy
from scipy.optimize import minimize

lam = np.exp(2j * np.pi * np.arange(3) / 3)
cases = [
    (0.75, 0.90),
    (0.75, 0.80),
    (0.75, 0.78),
    (0.50, 0.90),
    (0.80, 0.85),
    (0.90, 0.95),
    (0.95, 0.97),
    (0.98, 0.99),
    (0.99, 0.9975),
    (0.999, 0.9998),
]


def design(x, q, r, details=False, rank=None):
    u = lam * np.exp(1j * x[:3])
    T = np.stack([np.ones(3), u.real, u.imag])
    Y = np.stack([np.ones(3), r * lam.real, r * lam.imag])
    try:
        A = np.linalg.solve(T, Y)
    except np.linalg.LinAlgError:
        return 0.0
    if A.min() < 0:
        return A.min()
    # One free phase per input is removed. No basis is fixed for the reader.
    W = np.sqrt(A) * np.exp(1j * np.vstack([x[3:6], x[6:9], np.zeros(3)]))
    UW = u[:, None] * W
    D = (q * W @ W.conj().T - (1 - q) * UW @ UW.conj().T) / 3
    vals, vecs = np.linalg.eigh(D)
    score = 1 - q + vals.clip(0).sum()
    if not details:
        return score if rank is None else 1 - q + vals[-rank:].sum()
    E = vecs[:, vals > 0]
    val = q * np.sum(abs(E.conj().T @ W) ** 2, axis=0) + (1 - q) * (
        1 - np.sum(abs(E.conj().T @ UW) ** 2, axis=0)
    )
    err = float(np.max(abs(np.sum(W.conj() * UW, axis=0) - r * lam)))
    if err > 1e-10 or abs(val.mean() - score) > 1e-10:
        raise ArithmeticError
    return dict(
        q=q,
        g=float((1 + np.sqrt(1 - 4 * q * (1 - q) * r * r)) / 2),
        mean=float(score),
        min_at_same_reader=float(val.min()),
        target_error=err,
        rank=E.shape[1],
        x=x.tolist(),
    )


def run(q, g, seed, starts):
    rng = np.random.default_rng(seed)
    r = np.sqrt(g * (1 - g) / (q * (1 - q)))
    results = []
    for j in range(starts):
        x = rng.uniform(-np.pi, np.pi, 9)
        for step in range(100):
            if design(x, q, r) > 0:
                break
            x[:3] *= 0.5
        else:
            raise ValueError
        x[:3] *= rng.uniform(0.01, 1)
        # Final quarter includes symmetry-seeded random phases on the
        # triangle. The ensuing solve can leave this subfamily freely.
        if j >= 3 * starts // 4:
            x[:3] = 0
            angle = rng.uniform(-np.pi, np.pi)
            phases = np.stack(
                [np.roll([0, angle, -angle], i) for i in range(3)], axis=1
            )
            x[3:] = (phases - phases[-1])[:2].ravel()
        # Ranking the two nontrivial projectors separately avoids a
        # flat objective where the constant guess is locally optimal.
        rank = None if j < starts // 2 else (2, 1, 2, 2)[j % 4]
        opt = minimize(
            lambda v: -design(v, q, r, rank=rank),
            x,
            method="BFGS",
            options={"gtol": 1e-8, "maxiter": 280},
        )
        candidate = x if design(x, q, r, rank=rank) > -opt.fun else opt.x
        results.append(design(candidate, q, r, True))
    best = max(results, key=lambda v: v["mean"])
    best.update(
        seed=seed,
        starts=starts,
        near_best=sum(best["mean"] - v["mean"] < 1e-7 for v in results),
    )
    return best


if __name__ == "__main__":
    print(
        json.dumps(
            dict(
                numpy=np.__version__,
                scipy=scipy.__version__,
                cases=[run(q, g, 30100 + i, 64) for i, (q, g) in enumerate(cases)],
            ),
            indent=2,
        )
    )
