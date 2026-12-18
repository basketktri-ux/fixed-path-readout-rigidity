"""Numerical stress checks of the shifted three-phase matrix argument.

All expressions on the left are computed directly from 3x3 matrices.
No sampled test is used for the continuum certificate.
"""

import numpy as np


def run(N=4000):
    rng = np.random.default_rng(827204)
    errs = {}

    def check(key, a, b=0, inequality=False):
        err = np.real(a - b) if inequality else np.abs(a - b)
        if not np.isfinite(err).all():
            raise ArithmeticError(key)
        errs[key] = max(errs.get(key, 0.0), float(np.max(err)))
        if errs[key] > 3.0e-9:
            raise ArithmeticError((key, errs[key]))

    lam = np.exp(2j * np.pi * np.arange(3) / 3)
    I = np.eye(3)
    D = np.diag([0, 0, 1])
    for i in range(N):
        q = rng.uniform(0.35, 0.99999)
        p = 1 - q
        z = q - p
        u = rng.uniform(0.004, 0.997)
        if i % 2:
            u = min(u, np.sqrt(p / q))
        alpha = u / (p + q * u)
        b = u / (1 - u) / (1 + alpha + u)
        s = p + b * (alpha + u)
        t = 0.0 if q <= 0.5 else rng.uniform(0, 0.45)
        U = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))[0]
        U = U * np.exp(2j * np.pi * rng.random(3))
        x = np.trace(U)
        y = U[2, 2]
        eta = np.linalg.det(U)
        H = t * eta * y.conjugate()
        a = lam + H * lam.conjugate()
        S = s * I + q * D - p * U.conj().T @ D @ U
        M = np.array([S - b * (v * U.conj().T + v.conjugate() * U) for v in a])
        e = np.linalg.eigvalsh(M)
        G = (e.sum(axis=1) ** 2 - (e * e).sum(axis=1)) / 2
        T = 3 * s + z
        c = s + z
        d = 2 * s + z
        k = p * q
        X = abs(x)
        Y = abs(y)
        cross = x.conjugate() * y
        W = c * X**2 - 2 * z * cross.real
        g0 = 3 * s * s + 2 * s * z - k - 3 * b * b
        mbar = (
            g0
            + k * Y**2
            + b
            * b
            * (X**2 + abs(H) ** 2 * (X**2 - 3) + 4 * (H * eta.conjugate() * x).real)
        )
        check("second mean", G.mean(), mbar)
        check("second floor", g0 - 7 * t * t * b * b, G.mean(), True)
        v = np.array([x, y])
        f = np.array([-d, z])
        w = np.array([b, -3 * b * t])
        Z = (
            (f + eta.conjugate() * w) @ v
            + H * (f @ v).conjugate()
            + b * H.conjugate() ** 2 * eta * x.conjugate()
            + b * H.conjugate() * X**2
        )
        check("second harmonic", G - mbar, 2 * b * (lam.conjugate() * Z).real)
        lhs = np.linalg.det(M).mean()
        cp = 2 * b**3 * (1 - eta.real)
        A = s * k / b**2
        m1 = (H * eta.conjugate() * (s * x + z * y)).real
        m2 = (
            eta.conjugate()
            * (H**3 + (H.conjugate() + H**2) * (x * x - 2 * eta * x.conjugate()))
        ).real
        check(
            "determinant mean",
            (lhs - cp) / (1 + b**3),
            b
            * b
            * (W + A * Y**2 + abs(H) ** 2 * (W - T) + 4 * m1 - 2 * b * m2)
            / (1 + b**3),
        )
        p12 = -z + 2 * t * s + 2 * b * t * eta.conjugate()
        P = np.array(
            [
                [c - 2 * b * t, p12],
                [
                    p12.conjugate(),
                    A
                    + 4 * t * z
                    - t * t * (T + z**2 / c)
                    - 2 * b * t * t * (t + X * (X + 2)),
                ],
            ]
        )
        check(
            "determinant lower",
            (b * b * (v.conj() @ P @ v) + cp - lhs) / (1 + b**3),
            0,
            True,
        )
        B = b * t * (t + X)
        a1 = f + eta.conjugate() * w
        R = (1 + t + B) * (
            np.outer(a1.conj(), a1) + t * np.outer(f, f) + np.diag([B, 0])
        )
        check(
            "oscillation upper", (abs(Z) ** 2 - v.conj() @ R @ v) / (1 + b**2), 0, True
        )
        # Compare each matrix entry to the affine + sine implementation
        ell = 1 + s
        K = (1 + t + B) / (2 * ell)
        m = P - R / (2 * ell)
        v0 = f + w
        j11 = c - 2 * b * t - K * (v0[0] ** 2 + t * f[0] ** 2 + B)
        j12 = -z + 2 * t * (s + b) - K * (v0[0] * v0[1] + t * f[0] * f[1])
        j22 = P[1, 1] - K * (v0[1] ** 2 + t * f[1] ** 2)
        n11 = 2 * K * f[0] * w[0]
        n22 = 2 * K * f[1] * w[1]
        n12 = K * (f[0] * w[1] + f[1] * w[0]) - 2 * b * t
        m12 = 2 * b * t - K * (f[0] * w[1] - f[1] * w[0])
        h = 1 - eta.real
        check(
            "matrix entries",
            [m[0, 0], m[0, 1], m[1, 1]],
            np.array(
                [j11 + h * n11, j12 + h * n12 - 1j * eta.imag * m12, j22 + h * n22]
            ),
        )
    print(N, "independent 3 by 3 evaluations")
    for name, err in errs.items():
        print(name, format(err, ".4g"))


if __name__ == "__main__":
    run()
