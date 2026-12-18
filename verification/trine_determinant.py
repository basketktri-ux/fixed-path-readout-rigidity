#!/usr/bin/env python3
"""Rational checks for the trine determinant estimate in Appendix C.

No third-party dependencies. All inequalities operate on rational bounds,
including in optimized mode. Decimals printed at the end are illustrative.
"""

from fractions import Fraction as F
from math import isqrt


def positive(test):
    if not test:
        raise ArithmeticError("certificate failed")


def sqrt_bounds(value):
    base = 10**27
    lo = isqrt((value.numerator * base**2) // value.denominator)
    positive(lo**2 <= value * base**2 < (lo + 1) ** 2)
    return F(lo, base), F(lo + 1, base)


def check(h, d_floor, y_ref):
    q = F(3, 4)
    p = 1 - q
    g = F(9, 10)
    d = 2 * h - 1
    y0 = (
        3 * (h - d * q) ** 2
        + 2 * d * (h - d * q) * (q - p)
        - (d * d + 3 * h * (1 - h)) * q * p
    )
    positive(y0 == y_ref)
    m = []
    for rank in range(4):
        a2 = p**3 * h**rank * (1 - h) ** (3 - rank)
        b2 = q**3 * h ** (3 - rank) * (1 - h) ** rank
        # Lower bounds for (sqrt(a2) - sqrt(b2))**2
        m.append(a2 + b2 - 2 * sqrt_bounds(a2 * b2)[1])
    for rank in (0, 1, 3):
        positive(m[rank] > d_floor)
    positive(0 < m[2] < d_floor)
    # At the candidate floor the increasing polynomial is still negative.
    # Substituting a lower bound for m gives an upper bound on the polynomial.
    positive(y0 - m[2] / p > 0)
    positive(d_floor * (y0 + (d_floor - m[2]) / p) < m[2])
    corr = 2 * sqrt_bounds(h * (1 - h) * g * (1 - g))[0]
    upper = (h - corr - d_floor) / d

    print("Checked h =", h, "with D >", d_floor)
    return upper


if __name__ == "__main__":
    u = check(F(221, 250), F("0.00305685803059"), F("0.352863"))
    positive(u < F("0.896885664"))
    from values import bracket

    opt_floor = F("0.89674440075276393")
    g = F(9, 10)
    positive(opt_floor < bracket(F(3, 4), g)[0])
    positive((g - u) / (g - opt_floor) > F("0.9566"))
    print("Common score < 0.896885664, more than 95.66% of the loss certified")
    witness = F("0.00196857732163")
    u = check(g, witness, F("0.339375"))
    positive(u < F("0.897539279"))
    eps = F(1, 1000)
    sq_eta = eps**2 * sum(
        1 / (sqrt_bounds(x)[0] + sqrt_bounds(x - eps)[0]) ** 2
        for x in [F(3, 4), F(1, 4)]
    )
    diff = sqrt_bounds(witness)[0] - sqrt_bounds(sq_eta)[1]
    positive(diff > 0)
    positive(diff**2 > F("0.001867"))
    print("At h = 0.9, calibration error <= 0.001 implies actual failure > 0.001867")
