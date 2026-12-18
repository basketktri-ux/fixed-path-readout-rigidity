"""Calibrating a qutrit compression with four bases. Standard library only."""

from math import sqrt, exp, log
from cmath import exp as cexp
from math import pi, comb


def require(ok):
    if not ok:
        raise ArithmeticError


def design():
    B = [[[float(i == j) for j in range(3)] for i in range(3)]]
    w = cexp(2j * pi / 3)
    for b in range(3):
        B.append(
            [[w ** (b * i * i + k * i) / sqrt(3) for i in range(3)] for k in range(3)]
        )
    for j, X in enumerate(B):
        for k, Y in enumerate(B):
            for a, x in enumerate(X):
                for b, y in enumerate(Y):
                    ref = 1 / 3 if j != k else float(a == b)
                    require(
                        abs(
                            abs(sum(u.conjugate() * v for u, v in zip(x, y))) ** 2 - ref
                        )
                        < 1e-13
                    )
    # Map C -> sum tr(C P) (P-I/4) checked on matrix units.
    for i in range(3):
        for j in range(3):
            for m in range(3):
                for n in range(3):
                    v = sum(
                        x[i].conjugate()
                        * x[j]
                        * (x[m] * x[n].conjugate() - (m == n) / 4)
                        for X in B
                        for x in X
                    )
                    require(abs(v - float(i == m and j == n)) < 1e-13)
    print("Four qutrit bases and reconstruction checked")
    M = 6700
    a = 0.033
    t = 4 * M * a * a
    bad = exp(-2 * M * (0.05 - a) ** 2 / 0.75)
    ideal = exp(-(t - 9 - 9 * log(t / 9)) / 2)
    require(bad < 0.00573 and t > 9 and ideal < 0.00825)
    print(
        "calibration trials",
        12 * M,
        "bad pass upper",
        bad,
        "ideal calibration rejection upper",
        ideal,
    )
    h = 0.9
    lo, hi = 0.70, 0.80
    gaps = []
    for i in range(4):

        def diff(v):
            return (1 - v) ** 1.5 * h ** (i / 2) * (1 - h) ** (
                (3 - i) / 2
            ) - v**1.5 * h ** ((3 - i) / 2) * (1 - h) ** (i / 2)

        require(diff(lo) * diff(hi) > 0)
        gaps.append(min(diff(lo) ** 2, diff(hi) ** 2))
    b = min(gaps)
    require((1 - b) ** 41608 < 0.04 <= (1 - b) ** 41607)
    print("B_J", b, "worst-case trial budget", 12 * M + 41608)

    def lower_tail(n, c, p):
        return sum(comb(n, t) * p**t * (1 - p) ** (n - t) for t in range(c + 1))

    for n, c, limit, power in [(41608, 0, 0.04, 0.654), (120000, 3, 0.0174, 0.958)]:
        size = lower_tail(n, c, b)
        alternative = 0.99175 * lower_tail(n, c, 1e-5)
        require(size < limit and alternative > power and size + bad < 0.05)
        print("N", n, "cutoff", c, "conditional tail", size, "power lower", alternative)


if __name__ == "__main__":
    design()
