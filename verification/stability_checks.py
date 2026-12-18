#!/usr/bin/env python3
"""Controlled perturbations of the three-phase optimizer, using NumPy only.

Checks the example giving the lower bound on the stability exponent.
These checks do not certify an upper bound over all device realizations.
"""

import json
import numpy as np


def require(ok, label):
    if not ok:
        raise ArithmeticError(label)


def projector(v):
    return np.outer(v, v.conj())


def main():
    q, g = 0.75, 0.90
    r = np.sqrt(g * (1 - g) / (q * (1 - q)))

    def vector(t):
        u = 1 / np.array([t, t - (1 - q), t + q])
        return u / np.linalg.norm(u), 1 / u.sum()

    low, high = 0.4, 0.8
    for _ in range(64):
        t = (low + high) / 2
        v, b = vector(t)
        if (v.sum() ** 2 - 1) / 2 < r:
            low = t
        else:
            high = t
    t = (low + high) / 2
    v, b = vector(t)
    u = np.roll(np.eye(3), 1, axis=0)
    f = np.diag([1.0, 1.0, 0.0])
    identity = np.eye(3)
    h = q * f + (1 - q) * u.T @ (identity - f) @ u
    mat = (q + t - b) * identity - h - b * (u + u.T)
    pi = np.ones((3, 3)) / 3
    require(np.linalg.norm(mat @ v) < 2e-14, "cyclic kernel")
    require(np.linalg.eigvalsh(mat)[1] > 0.1, "simple kernel")
    gamma = v @ h @ v
    require(abs(gamma - (q + t - b - 2 * b * r)) < 1e-14, "score")
    omega = np.exp(2j * np.pi / 3)
    other = v * np.conj(omega) ** np.arange(3)
    require(abs(other.conj() @ u @ other - r * omega) < 1e-14, "second phase")
    coeff = v @ pi @ mat @ pi @ v / 3
    deriv = v.sum() * abs(np.prod([v[0] - v[1], v[1] - v[2], v[0] - v[2]])) / np.sqrt(3)
    require(coeff > 0 and deriv > 0, "strict constants")

    def rotate(angle):
        return v + np.expm1(1j * angle) * (pi @ v)

    def overlap(angle):
        return abs(np.vdot(rotate(angle), other)) ** 2

    step = 1e-5
    diff = abs(overlap(step) - overlap(-step)) / (2 * step)
    require(abs(deriv - diff) < 1e-9, "overlap derivative")
    rows = []
    for angle in (0.1, 0.01, 0.001, 0.0001):
        w = rotate(angle)
        require(abs(np.vdot(w, w) - 1) < 1e-14, "unit input")
        require(abs(np.vdot(w, u @ w) - r) < 1e-14, "fixed marginal")
        deficit = (gamma - np.vdot(w, h @ w).real) / 3
        predicted = coeff * abs(np.expm1(1j * angle)) ** 2
        require(abs(deficit - predicted) < 1e-14 and deficit > 0, "score deficit")
        lower = abs(overlap(angle) - overlap(0)) / 2
        require(lower > angle * deriv / 4, "first order change")
        rows.append(
            dict(
                angle=angle,
                mean_deficit=deficit,
                input_distance_lower_bound=lower,
                lower_over_sqrt_deficit=lower / np.sqrt(predicted),
            )
        )

    # Check the direct spectral estimate with unsharp effects of known spectrum.
    for weight in np.linspace(0, 1, 101):
        for p in (np.zeros((3, 3)), projector(np.eye(3)[1]), identity):
            effect = (1 - weight) * f + weight * p
            e = np.linalg.eigvalsh(effect)
            distance = max(1 - e[1], e[0])
            h2 = q * effect + (1 - q) * u.T @ (identity - effect) @ u
            deficit = gamma - v @ h2 @ v
            require(0.019 * distance <= deficit + 1e-14, "rank-two projection estimate")
    print(
        json.dumps(
            dict(
                gamma=gamma,
                loss_coefficient=coeff,
                absolute_overlap_derivative=deriv,
                limiting_ratio=deriv / (2 * np.sqrt(coeff)),
                perturbations=rows,
                spectral_examples=303,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
