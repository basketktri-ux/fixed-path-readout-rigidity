"""A second, rational cover of the high-prior tests, independent of
the fixed-point arithmetic, partition and formulas used in high.py.
Requires only standard Python. The phase polynomial is enclosed by
interpolation through three nodes. The endpoints are rational.
"""

from fractions import Fraction as Q
from math import isqrt
from collections import Counter


def cv(z):
    if isinstance(z, Seg):
        return z
    return Seg(z, z)


class Seg:
    def __init__(self, lo, hi):
        self.a = Q(lo)
        self.b = Q(hi)
        if self.a > self.b:
            raise ValueError

    def __neg__(self):
        return Seg(-self.b, -self.a)

    def __add__(self, other):
        r = cv(other)
        return Seg(self.a + r.a, self.b + r.b)

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-cv(other))

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        r = cv(other)
        v = self.a * r.a, self.b * r.a, self.a * r.b, self.b * r.b
        return Seg(min(v), max(v))

    __rmul__ = __mul__

    def __truediv__(self, other):
        r = cv(other)
        if r.a <= 0:
            raise ZeroDivisionError
        return self * Seg(1 / r.b, 1 / r.a)

    def __rtruediv__(self, other):
        return cv(other) / self

    def __pow__(self, n):
        if n != 2:
            raise ValueError
        v = self.a * self.a, self.b * self.b
        return Seg(0 if self.a <= 0 <= self.b else min(v), max(v))

    def split(self):
        m = (self.a + self.b) / 2
        return Seg(self.a, m), Seg(m, self.b)


def up(z):
    b = 2**36
    return Q(1 + isqrt(z.numerator * b * b // z.denominator), b)


def verify(v, j, tip):
    # p<=1/10.  In the triangular region u>=p take p=uj.
    # In the strip u<=p take u=pj. In both cases 0<=j<=1.
    p, u = (v * j, v) if tip else (v, v * j)
    if p.a > Q(1, 10) or (tip and (1 - p.b) * u.a > j.b):
        return "excluded"
    q = 1 - p
    if tip:
        al = Seg(1 / (1 + j.b * (1 - u.a)), 1 / (1 + j.a * (1 - u.b)))
    else:
        al = Seg(j.a / (1 + (1 - p.a) * j.a), j.b / (1 + (1 - p.b) * j.b))
    # alpha and u have common bounds, radius estimated directly
    radius = (al + u + al * u) / (1 + al**2 + u**2)
    r = radius.a
    R = min(1, radius.b)
    A0 = 1 - 3 * r * r + 2 * r**3
    X = min(1, up(A0 / (1 + r**2)))
    H = min(2, A0 / (2 * r**3)) if r else Q(2)
    # Enclose by exact fractions, rounded upwards just once for H.
    H = Q(-(-H * 2**36 // 1), 2**36)
    bu = 1 / ((1 - u) * (1 + al + u))
    b0 = bu if tip else bu * j
    p0 = j if tip else cv(1)
    s0 = p0 + (al + u) * b0
    b = v * b0
    s = v * s0
    z = q - p
    c = s + z
    d = 2 * s + z
    T = 3 * s + z
    scl = cv(1) if tip else j
    A = s0 * p0 * q / (bu**2)
    # choose on midpoints only as a search heuristic
    J0 = 0.5 * float(j.a + j.b)
    U0 = 0.5 * float(u.a + u.b)
    guess = max(0, 0.35 - 0.3 * J0 - 0.4 * U0)
    trials = (
        sorted(
            [Q(i, 100) for i in (0, 8, 12, 16, 20, 23, 26, 29, 32, 34, 36, 38)],
            key=lambda t: abs(float(t) - guess),
        )
        if tip
        else [Q(0)]
    )
    baseG = 3 * s0 * s + 2 * s0 * z - p0 * q - 3 * b * b0
    if baseG.a <= 0:
        return None
    for t in trials:
        if (baseG - 7 * t * t * b * b0).a <= 0:
            continue
        lo = T.a - 2 * b.b * (1 + t) * X
        L = max(2 * lo / 3, lo - 2 * p.b - 2 * t * R * b.b)
        if L <= 0:
            continue
        extra = b * t * (t + X)
        # Normalize by the strict lower bound on the trace remainder.
        M = 2 * L / (1 + t + extra)
        P1 = c - 2 * b * t
        P2 = A + scl**2 * (
            4 * t * z - t * t * (T + z**2 / c) - 2 * b * t * t * (t + X * X + 2 * X)
        )
        cross = scl * (-z + 2 * t * s)
        eta = 2 * t * b * scl
        X1, X2 = -d, z * scl
        Y1, Y2 = b, -3 * t * b * scl
        # real part of M P - row^* row - t f^* f - extra e1 e1^*
        base1 = M * P1 - (1 + t) * X1**2 - Y1**2 - extra
        base2 = M * P2 - (1 + t) * X2**2 - Y2**2
        cross0 = M * cross - (1 + t) * X1 * X2 - Y1 * Y2
        coeff = M * eta - X1 * Y2 - X2 * Y1
        sincoef = M * eta - X1 * Y2 + X2 * Y1

        def det(cos):
            a = base1 - 2 * cos * X1 * Y1
            b = base2 - 2 * cos * X2 * Y2
            return a * b - (cross0 + cos * coeff) ** 2 - (1 - cos * cos) * sincoef**2

        if (base1 - 2 * X1 * Y1 * (1 - H)).a <= 0:
            continue
        left = det(1 - H)
        if left.a <= 0:
            continue
        right = det(Q(1))
        if right.a <= 0:
            continue
        mid = det(1 - H / 2)
        if 4 * mid.a > left.b + right.b:
            return int(100 * t)
    return None


def cover(tip):
    a = Q(1, 3) if tip else Q(1, 10)
    boxes = [(Seg(0, a), Seg(0, 1), 0)]
    area = 0
    depth = 0
    total = Counter()
    while boxes:
        v, j, i = boxes.pop()
        test = verify(v, j, tip)
        if test is not None:
            total[test] += 1
            depth = max(depth, i)
            area += (v.b - v.a) * (j.b - j.a)
        elif i >= 46:
            raise ArithmeticError((v.a, v.b, j.a, j.b, i))
        elif 2 * (v.b - v.a) > j.b - j.a:
            boxes.extend((vv, j, i + 1) for vv in v.split())
        else:
            boxes.extend((v, jj, i + 1) for jj in j.split())
    if area != a or sum(total.values()) <= total["excluded"]:
        raise ArithmeticError("incomplete")
    print(
        "tip" if tip else "strip",
        sum(total.values()) - total["excluded"],
        total["excluded"],
        depth,
        area,
        flush=True,
    )


if __name__ == "__main__":
    cover(False)
    cover(True)
