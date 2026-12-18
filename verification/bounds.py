#!/usr/bin/env python3
"""Independent exact interval check for the three-phase extension.
Run with Python 3.9 or newer. No package dependencies. No floating-point
arithmetic is used in any comparison. All arithmetic rounds outwards.
"""

from math import isqrt
from fractions import Fraction as Q

S = 10**16


class I:
    __slots__ = ("a", "b")

    def __init__(self, a, b=None):
        self.a, self.b = a, a if b is None else b
        if self.a > self.b:
            raise ArithmeticError("invalid interval")

    def __add__(self, y):
        y = box(y)
        return I(self.a + y.a, self.b + y.b)

    __radd__ = __add__

    def __neg__(self):
        return I(-self.b, -self.a)

    def __sub__(self, y):
        return self + (-y)

    def __rsub__(self, y):
        return (-self) + y

    def __mul__(self, y):
        if type(y) == int:
            if y >= 0:
                return I(self.a * y, self.b * y)
            return I(self.b * y, self.a * y)
        y = box(y)
        v = (self.a * y.a, self.a * y.b, self.b * y.a, self.b * y.b)
        return I(min(v) // S, -((-max(v)) // S))

    __rmul__ = __mul__

    def sq(self):
        l = 0 if self.a <= 0 <= self.b else min(self.a * self.a, self.b * self.b)
        u = max(self.a * self.a, self.b * self.b)
        return I(l // S, -((-u) // S))

    def __truediv__(self, y):
        y = box(y)
        if y.a <= 0:
            raise ZeroDivisionError
        return self * I(S * S // y.b, -((-S * S) // y.a))

    def sqrt(self):
        if self.a < 0:
            raise ValueError
        return I(isqrt(self.a * S), isqrt(self.b * S) + 1)

    def half(self):
        m = (self.a + self.b) // 2
        if not self.a < m < self.b:
            raise ArithmeticError("cannot subdivide")
        return I(self.a, m), I(m, self.b)

    def __repr__(self):
        return f"[{self.a}/{S}, {self.b}/{S}]"


def box(x):
    if isinstance(x, I):
        return x
    v = Q(x) * S
    if v.denominator != 1:
        raise ValueError
    return I(v.numerator)


def span(a, b):
    return I(box(a).a, box(b).b)


def cut(x, lo, hi):
    return I(max(x.a, box(lo).a), min(x.b, box(hi).b))


def k2(q):
    # q*(1-q) on [0,1]
    return box("0.25") - (q - box("0.5")).sq()


def radial(q, u):
    # alpha=u/(1-q+q*u) increases in q,u.
    def alpha(x, y):
        return y / (1 - x * (1 - y))

    a = I(alpha(I(q.a), I(u.a)).a, alpha(I(q.b), I(u.b)).b)
    # r increases in u. For intervals crossing u=1, retain r<=1.
    r = cut((a + u + a * u) / (1 + a.sq() + u.sq()), 0, 1)
    return a, r


def check2(q, u, reverse=False):
    p = 1 - q
    if not reverse and (q * u.sq()).a > p.b:
        return "outside"
    a, r = radial(q, u)
    if reverse and r.b < box(".9").a:
        return "outside"
    z = 2 * q - 1
    k = k2(q)
    L = 1 - u
    # hats are multiplication by L = 1-u
    b = u / (1 + a + u)
    h = u * (a + u) / (1 + a + u)
    s = p * L + h
    c = q * L + h
    d = L + 2 * h  # 2*s+z*L
    G = 3 * h.sq() + 2 * h * L * (1 + p) + p * L.sq() - 3 * b.sq()
    if G.a <= 0:
        return False
    J = (1 - r).sq() * (1 + 2 * r)
    M = I(min(S, (J / (1 + r.sq())).sqrt().b))
    H = I(2 * S if r.a == 0 else min(2 * S, (J / (2 * r.sq() * r)).b))
    T = (1 + p) * L + 3 * h - 2 * b * M
    g = (1 + (1 - 4 * k * r.sq()).sqrt()) / 2
    C = (1 + q * a.sq()) / (1 + a.sq() + u.sq())
    E = I(max(0, (2 * L * (g - C)).b))
    low = I(max((T - E).a, (2 * T / 3).a))
    if low.a <= 0:
        return False
    # With multiplier zero, multiply the Hermitian test by
    # (1-u) and apply the congruence diag(1, b_unscaled).
    # The determinant is affine in h = 1 - Re(det U).
    # 2*low*P - (D+eta_bar*W)^* (D+eta_bar*W) > 0.
    A11 = 2 * low * c - (d - b).sq()
    A12 = b * z * (d - b - 2 * low)
    A22 = 2 * low * s * k - (b * z).sq()
    if A11.a <= 0 or A22.a <= 0 or (A11 * A22 - A12.sq()).a <= 0:
        return False
    E11 = A11 - 2 * H * d * b
    E12 = A12 + H * b.sq() * z
    if E11.a > 0 and (E11 * A22 - E12.sq() - H * (2 - H) * b.sq().sq() * z.sq()).a > 0:
        return "proved"
    return False


def check1(q, u, bridge=False):
    p = 1 - q
    if not bridge and (q * u.sq()).a > p.b:
        return "outside"
    seed = box("0.5") if bridge else q
    a, r = radial(seed, u)
    if bridge and r.a > box(".9").b:
        return "outside"
    k = k2(q)
    y = 1 - seed * (1 - u)
    # Normalized trial loss (1-C_trial)/r^2, divided by the
    # common u^2 algebraically before enclosing the expression.
    loss = (y.sq() + p) * (1 + a.sq() + u.sq()) / (y + 1 + u).sq()
    d = (1 - 4 * k * r.sq()).sqrt()
    g = (1 + d) / 2
    # normalize the rank-one determinant loss at h=g
    bound = k / g + k * (q.sq() * q * g + p.sq() * p * (1 - g) - 2 * k.sq() * r) / d
    if bound.a > loss.b:
        return "proved"
    return False


def run(test, qr, ur):
    stack = [(qr, ur, 0)]
    stats = {"proved": 0, "outside": 0, "depth": 0}
    while stack:
        q, u, depth = stack.pop()
        try:
            ok = test(q, u)
        except (ZeroDivisionError, ValueError):
            ok = False
        if ok:
            stats[ok] += 1
            stats["depth"] = max(depth, stats["depth"])
            continue
        if depth >= 55:
            raise ArithmeticError((q, u, "subdivision limit"))
        if (q.b - q.a) * 2 > u.b - u.a:
            stack.extend((v, u, depth + 1) for v in q.half())
        else:
            stack.extend((q, v, depth + 1) for v in u.half())
    if not stats["proved"]:
        raise ArithmeticError("empty check")
    return stats


if __name__ == "__main__":
    full = span(0, 1)
    for label, test, qr in [
        ("rank two", check2, span(".5", ".9")),
        ("rank one by exchange", lambda q, u: check2(q, u, True), span(".35", ".5")),
        ("rank one bridge", lambda q, u: check1(q, u, True), box(".65")),
        ("rank one direct", check1, span(".65", ".9")),
    ]:
        print(label, run(test, qr, full), flush=True)
