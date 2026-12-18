"""Rescore stored designs, compare to the piecewise formula, and
check randomly sampled three-phase moment identities. This is a
numerical cross-check. It is not used for interval certification.
"""

import argparse
from pathlib import Path
from math import sqrt
import json
import numpy as np
from search_trine import cases as expected_cases, design, lam


def cyclic(q, r):
    p = 1 - q
    l, h = 0.0, 1.0
    for i in range(60):
        u = (l + h) / 2
        alpha = u / (p + q * u)
        N = 1 + alpha**2 + u**2
        if (alpha + u + alpha * u) / N < r:
            l = u
        else:
            h = u
    b = u / (1 + u + alpha) / (1 - u)
    s = p + u / (1 - u) - b
    C = (q * alpha**2 + 1) / N
    if abs(C - q - s + 2 * b * r) > 1e-10:
        raise ArithmeticError
    return C, s, b


def check_search(filename):
    cases = json.loads(filename.read_text())["cases"]
    if len(cases) != len(expected_cases):
        raise ArithmeticError("unexpected case count")
    for i, (a, target) in enumerate(zip(cases, expected_cases)):
        if a["seed"] != 30100 + i or a["starts"] != 64:
            raise ArithmeticError("unexpected search settings")
        if not all(
            np.isfinite(a[k])
            for k in ("mean", "min_at_same_reader", "target_error", "q", "g")
        ):
            raise ArithmeticError("nonfinite data")
        q, g = a["q"], a["g"]
        if max(abs(q - target[0]), abs(g - target[1])) > 1e-12:
            raise ArithmeticError("unexpected q or g")
        if np.shape(a["x"]) != (9,) or not np.isfinite(a["x"]).all():
            raise ArithmeticError("invalid design vector")
        if not 0 <= a["target_error"] <= 1e-10:
            raise ArithmeticError("coherence error")
        r = sqrt(g * (1 - g) / (q * (1 - q)))
        out = design(np.array(a["x"]), q, r, True)
        formula = max(q, cyclic(q, r)[0])
        dif = max(abs(out[k] - formula) for k in ["mean", "min_at_same_reader"])
        if not np.isfinite(dif) or dif > 1e-7:
            raise ArithmeticError("score discrepancy")
        if (
            max(
                abs(out[key] - a[key])
                for key in ("mean", "min_at_same_reader", "target_error")
            )
            > 1e-9
        ):
            raise ArithmeticError("inconsistent stored design")
        if out["rank"] != a["rank"]:
            raise ArithmeticError("inconsistent reported rank")
        print(f"q={q:.4f} g={g:.4f} formula={formula:.12f} worst discrepancy={dif:.3g}")


def check_moments():
    rng = np.random.default_rng(15531)
    Id = np.eye(3)
    D = np.diag([0, 0, 1])
    err = 0.0
    for _ in range(500):
        U = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))[0]
        U = U * np.exp(1j * rng.uniform(-np.pi, np.pi, 3))
        q = rng.uniform(0.35, 0.9)
        p = 1 - q
        z = q - p
        _, s, b = cyclic(q, rng.uniform(0.01, 0.99))
        x, y, t = np.trace(U), U[-1, -1], np.linalg.det(U)
        Z = b * (-(2 * s + z - b * t.conjugate()) * x + z * y)
        Q = (
            b * b * ((s + z) * abs(x) ** 2 - 2 * z * (x.conjugate() * y).real)
            + s * q * p * abs(y) ** 2
        )
        G0 = (
            3 * s * s
            + 2 * s * z
            - p * q
            - 3 * b * b
            + p * q * abs(y) ** 2
            + b * b * abs(x) ** 2
        )
        mat = np.array(
            [
                s * Id
                + q * D
                - p * U.conj().T @ D @ U
                - b * (a * U.conj().T + a.conjugate() * U)
                for a in lam
            ]
        )
        e = np.linalg.eigvalsh(mat)
        G = (e.sum(axis=1) ** 2 - (e * e).sum(axis=1)) / 2
        err = max(
            err,
            np.max(abs(G - G0 - 2 * (lam.conj() * Z).real)),
            abs(np.linalg.det(mat).mean() - 2 * b**3 * (1 - t.real) - Q),
        )
    if err > 1e-9:
        raise ArithmeticError
    print("500 moment checks, max numerical residual", err)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "file",
        type=Path,
        nargs="?",
        default=Path(__file__).with_name("search_results.json"),
    )
    check_search(ap.parse_args().file)
    check_moments()
