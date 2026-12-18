"""Construct prescribed phases and test the fixed-reader theorem in the main text."""

import json
import math

import numpy as np

rng = np.random.default_rng(48123)
worst = {}
tolerance = 1e-8


def check(label, a, b):
    diff = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
    worst[label] = max(worst.get(label, 0), diff)
    if not np.isfinite(diff) or diff > tolerance:
        raise ArithmeticError((label, diff))


def frame(v):
    # Complete the given unit vector without changing its phase.
    w = np.linalg.svd(v.conj()[None, :], full_matrices=True)[2].conj().T[:, 1:]
    return np.column_stack([v, w])


def left_unitary(h, mu):
    n = len(h)
    if n == 1:
        return np.array([[mu[0] * np.conj(h[0, 0]) / abs(h[0, 0])]])
    _, s, vh = np.linalg.svd(h)
    if s[0] - s[-1] < 1e-11:
        v = vh[0].conj()
    else:
        p = np.clip((1 - s[-1] ** 2) / (s[0] ** 2 - s[-1] ** 2), 0, 1)
        v = np.sqrt(p) * vh[0].conj() + np.sqrt(1 - p) * vh[-1].conj()
    x = h @ v
    check("inductive unit norm", np.linalg.norm(x), 1)
    Q = frame(v)
    W0 = frame(mu[0] * v) @ frame(x / np.linalg.norm(x)).conj().T
    tail = (Q.conj().T @ W0 @ h @ Q)[1:, 1:]
    step = np.eye(n, dtype=complex)
    step[1:, 1:] = left_unitary(tail, mu[1:])
    return Q @ step @ Q.conj().T @ W0


def create(n, m, q, g, phases):
    a = math.sqrt(q * (1 - g) / ((1 - q) * g))
    b = math.sqrt(q * g / ((1 - q) * (1 - g)))
    nu = n * math.log(b) / math.log(b / a)
    k = round(nu)
    A = np.eye(m, n, dtype=complex)
    mask = np.zeros(m)
    if abs(nu - k) < 1e-10:
        mask[:k] = 1
    else:
        if m < n + 1:
            raise ValueError("insufficient memory")
        k = math.floor(nu)
        t = 1 / (a**k * b ** (n - 1 - k))
        p = (b * b - t * t) / (b * b - a * a)
        mask[:k] = 1
        mask[n - 1] = 1
        A[n - 1, -1] = math.sqrt(p)
        A[n, -1] = math.sqrt(1 - p)
    DA = (a * mask + b * (1 - mask))[:, None] * A
    lengths = np.linalg.norm(DA, axis=0)
    check("volume", np.prod(lengths), 1)
    J = DA / lengths
    W = left_unitary(np.diag(lengths), phases.conj())
    B = J @ W.conj().T
    return A, B, np.diag(mask)


def test(ell, m, q, g, n, endpoints=None):
    if n == 0:
        if endpoints is None and (ell != 1 or m != 1):
            raise ValueError("bad empty case")
        return
    # Distinct, irregularly spaced phases. Each instance uses one fixed reader.
    phases = np.exp(2j * np.pi * (np.arange(n) + rng.uniform(-0.33, 0.33, n)) / n)
    A, B, F = create(n, m, q, g, phases)
    if endpoints is not None:
        # Keep both images of the selected n-plane in the sharp eigenspaces.
        # Fill any unused marker dimensions with the required eigenvalues.
        k, h = endpoints
        needed = n + int(abs(n * delta(q, g) - round(n * delta(q, g))) > 1e-10)
        ones = int(F.diagonal()[:needed].sum())
        if ones > k or needed - ones > h:
            raise ValueError("endpoint budget")
        extra = (
            [1.0] * (k - ones) + [0.0] * (h - (needed - ones)) + [0.42] * (m - k - h)
        )
        F = np.diag(list(F.diagonal()[:needed]) + extra)
        W = np.linalg.qr(rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m)))[0]
        A, B, F = W @ A, W @ B, W @ F @ W.conj().T
        check(
            "spectrum",
            np.linalg.eigvalsh(F),
            sorted([1.0] * k + [0.0] * h + [0.42] * (m - k - h)),
        )
    if n < ell:
        A = np.column_stack([A, np.linalg.svd(A.conj().T)[2].conj().T[:, n:ell]])
        B = np.column_stack([B, np.linalg.svd(B.conj().T)[2].conj().T[:, n:ell]])
    for M in (A, B):
        check("isometry", M.conj().T @ M, np.eye(ell))
    V = np.vstack([math.sqrt(q) * A, math.sqrt(1 - q) * B])
    check("path compression", V[:m].conj().T @ V[:m], q * np.eye(ell))
    # Solve the stacked conditional equations using an SVD, then evaluate
    # the joint pure state directly without using the reduced-state bound.
    beta = math.sqrt(q / (1 - q))
    D = beta * (math.sqrt((1 - g) / g) * F + math.sqrt(g / (1 - g)) * (np.eye(m) - F))
    for lam in phases:
        psi = np.zeros(ell, dtype=complex)
        psi[:n] = np.linalg.svd((B - lam * D @ A)[:, :n], full_matrices=False)[2][
            -1
        ].conj()
        check("phase equation", B @ psi, lam * D @ A @ psi)
        out = (V @ psi).reshape(2, m)
        rho = out @ out.conj().T
        check("marginal coherence", rho[1, 0], math.sqrt(g * (1 - g)) * lam)
        check(
            "success",
            np.vdot(out[0], F @ out[0]) + np.vdot(out[1], (np.eye(m) - F) @ out[1]),
            g,
        )


def delta(q, g):
    return 0.5 * (1 + math.log(q / (1 - q)) / math.log(g / (1 - g)))


def main():
    count = 0
    total = 0
    for ell in range(1, 9):
        for q, g in [
            (0.5, 0.8),
            (0.75, 0.90),
            (0.25, 0.90),
            (0.61, 0.79),
            (0.37, 0.765),
        ]:
            d = delta(q, g)
            for m in range(ell, 2 * ell + 1):
                n = ell - int(m == ell and abs(ell * d - round(ell * d)) > 1e-10)
                test(ell, m, q, g, n)
                total += n
                count += 1
    preset = 0
    nonempty = 0
    for ell in range(1, 7):
        for m in range(ell, ell + 3):
            for k in range(m + 1):
                for h in range(m - k + 1):
                    # q=3/4,g=9/10 gives exactly delta=3/4.
                    n = min(ell, 4 * k // 3, 4 * h)
                    test(ell, m, 0.75, 0.9, n, (k, h))
                    preset += 1
                    nonempty += int(n > 0)
                    total += n
    print(
        json.dumps(
            dict(
                free_cases=count,
                prescribed_cases=preset,
                nonempty_prescribed=nonempty,
                phases=total,
                errors=worst,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
