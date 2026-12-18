#!/usr/bin/env python3
"""Seeded consistency checks for the pair, irregular lists and calibration using NumPy only.

The checks are examples and matrix-identity tests. The analytical lower
bound on loss and uniqueness of the optimizer require the paper's proof.
"""

import json
from math import cos, pi, sin, sqrt

import numpy as np

seed = 428073
rng = np.random.default_rng(seed)
errors = {}
tol = 1e-9


def check(key, val, inequality=False):
    """Check a zero residual, or a nonpositive residual if inequality is True."""
    a = np.asarray(val)
    if not np.all(np.isfinite(a)):
        raise ArithmeticError(key)
    err = max(0.0, float(np.max(a if inequality else np.abs(a))))
    if err > tol:
        raise ArithmeticError((key, err))
    errors[key] = max(errors.get(key, 0.0), err)


def unitary(n):
    a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    u, r_mat = np.linalg.qr(a)
    return u * np.sign(np.diag(r_mat).real)


def pure(v):
    return np.outer(v, v.conj())


def eig_project(mat):
    w, v = np.linalg.eigh(mat)
    return (v * (w > 0)) @ v.conj().T


def score_matrix(u, f, q):
    return q * f + (1 - q) * u.conj().T @ (np.eye(len(u)) - f) @ u


def pairs():
    count = 0
    for q in [0.12, 0.25, 0.5, 0.58, 0.75, 0.9]:
        prior = max(q, 1 - q)
        for frac in [0.07, 0.35, 0.6, 0.97]:
            g = prior + frac * (1 - prior)
            r = sqrt(g * (1 - g) / (q * (1 - q)))
            for theta in np.linspace(pi / 180, pi / 2, 90):
                count += 1
                c = r * cos(theta)
                w = sqrt(1 - c * c)
                u = np.diag([c + 1j * w, c - 1j * w])
                v = r * sin(theta) / w
                ts = [
                    pure(np.sqrt([(1 + l * v) / 2, (1 - l * v) / 2])) for l in [1, -1]
                ]
                mean = (ts[0] + ts[1]) / 2
                f = eig_project(q * mean - (1 - q) * u @ mean @ u.conj().T)
                h = score_matrix(u, f, q)
                opt = max(
                    prior,
                    (
                        1
                        + sqrt(
                            (1 - r * r) * (1 - 4 * q * (1 - q) * c * c) / (1 - c * c)
                        )
                    )
                    / 2,
                )
                for t, sign in zip(ts, [1, -1]):
                    check(
                        "pair marginal", np.trace(u @ t) - r * np.exp(1j * sign * theta)
                    )
                    check("pair score", np.trace(h @ t) - opt)
    return count


def bound_checks():
    # Evaluate the determinant identity at distinct, irregularly spaced phases.
    # Test general effects and perturbed path compression on independent inputs.
    count = 0
    for n in range(2, 9):
        for _ in range(40):
            count += 1
            q, h = rng.uniform(0.15, 0.85), rng.uniform(0.55, 0.98)
            p, d, kappa = 1 - q, 2 * h - 1, sqrt(q * (1 - q))
            R = 2 * sqrt(h * (1 - h))
            lam = np.exp(
                2j * pi * (np.arange(n) + rng.uniform(-0.32, 0.32, size=n)) / n
            )
            weights = []
            for j, v in enumerate(lam):
                other = np.delete(lam, j)
                weights.append(np.prod(-other / (v - other)))
            weights = np.array(weights)
            L = np.sum(np.abs(weights))
            mu = np.abs(weights) / L
            u = unitary(n)
            eye = np.eye(n)
            basis = unitary(n)
            k = int(rng.integers(0, n + 1))
            proj = basis[:, :k] @ basis[:, :k].conj().T
            C = sqrt(p) * (sqrt(h) * proj + sqrt(1 - h) * (eye - proj))
            E = sqrt(q) * (sqrt(1 - h) * proj + sqrt(h) * (eye - proj))
            Qs = [C @ u - l * E for l in lam]
            lhs = weights @ np.linalg.det(Qs)
            a = np.sqrt(p**n * h ** np.arange(n + 1) * (1 - h) ** np.arange(n, -1, -1))
            b = np.sqrt(q**n * (1 - h) ** np.arange(n + 1) * h ** np.arange(n, -1, -1))
            check(
                "interpolation", lhs - (a[k] * np.linalg.det(u) - b[k] * np.prod(lam))
            )
            check("contraction", np.linalg.svd(Qs, compute_uv=False) - 1, True)
            F = (basis * rng.uniform(size=n)) @ basis.conj().T
            H = score_matrix(u, F, q)
            eps = 0.002
            c0 = q + rng.uniform(-eps, eps, size=n)
            A, B = np.diag(np.sqrt(c0)), u @ np.diag(np.sqrt(1 - c0))
            V = np.vstack((A, B))
            ideal = np.vstack((sqrt(q) * eye, sqrt(p) * u))
            eta = eps * sqrt(sum((sqrt(x) + sqrt(x - eps)) ** (-2) for x in [q, p]))
            check("isometry perturbation", np.linalg.norm(V - ideal, ord=2) - eta, True)
            losses, measured = [], []
            for l, Q in zip(lam, Qs):
                t = unitary(n)[:, 0]
                w = np.vdot(t, u @ t)
                gamma = np.vdot(t, H @ t).real
                losses.append(h - d * gamma - kappa * R * (l.conjugate() * w).real)
                projscore = np.vdot(t, score_matrix(u, proj, q) @ t)
                check(
                    "projective loss",
                    np.linalg.norm(Q @ t) ** 2
                    - h
                    + d * projscore
                    + kappa * R * (l.conjugate() * w).real,
                )
                phi, chi = A @ t, B @ t
                score = (np.vdot(phi, F @ phi) + np.vdot(chi, (eye - F) @ chi)).real
                measured.append(
                    h - d * score - R * (l.conjugate() * np.vdot(phi, chi)).real
                )
            floor = np.min((a - b) ** 2) / L**2
            check("weighted loss", floor - mu @ losses, True)
            check("loss perturbation", np.abs(np.array(measured) - losses) - eta, True)
            check("calibrated loss", floor - eta - mu @ measured, True)
    return count


def counterexample():
    q, g = 0.75, 0.90
    r = sqrt(g * (1 - g) / (q * (1 - q)))
    a = np.array([1.0, 0.0])
    b = np.array([r, sqrt(1 - r * r)])
    f = eig_project(q * pure(a) - (1 - q) * pure(b))
    for l in np.exp(2j * pi * np.arange(100) / 100):
        phi, chi = sqrt(q) * a, l * sqrt(1 - q) * b
        check("counterexample coherence", np.vdot(phi, chi) / sqrt(q * (1 - q)) - r * l)
        check(
            "counterexample score",
            np.vdot(phi, f @ phi) + np.vdot(chi, (np.eye(2) - f) @ chi) - g,
        )
    return 100


if __name__ == "__main__":
    data = {
        "seed": seed,
        "pairs": pairs(),
        "irregular_lists": bound_checks(),
        "without_scalar_compression": counterexample(),
        "tolerance": tol,
        "maximum_errors_or_positive_violations": errors,
    }
    print(json.dumps(data, indent=2, allow_nan=False))
