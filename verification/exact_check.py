# Independent proof check. All constraints are evaluated using
# explicit monotonic endpoint substitutions and rational arithmetic.
from fractions import Fraction as R
from math import isqrt
from functools import lru_cache

half = R(1, 2)
nine = R(9, 10)
bridge = R(13, 20)


@lru_cache(None)
def floor_root(x):
    return R(isqrt((x.numerator << 80) // x.denominator), 1 << 40)


def ceil_root(x):
    return floor_root(x) + R(1, 1 << 40)


def test(a, b, l, u, mode):
    # a<=q<=b, l <= beta <= u
    rank1 = mode in ("direct", "bridge")
    if mode in ("two", "direct") and a * l * l > 1 - a:
        return "out"
    # same exact coherence r throughout
    if mode == "bridge":
        start = end = half
    else:
        start, end = a, b
    y = 1 - end * (1 - l)
    Y = 1 - start * (1 - u)
    al = l / (1 - start * (1 - l))
    au = u / (1 - end * (1 - u))
    # monotonicity in beta only
    am = l / (1 - end * (1 - l))
    ap = u / (1 - start * (1 - u))
    r = (al + l + al * l) / (1 + am**2 + l * l)
    Rhi = min(1, (au + u + au * u) / (1 + ap**2 + u * u))
    if mode == "reverse" and Rhi < nine:
        return "out"
    if mode == "bridge" and r > nine:
        return "out"
    kin, kax = sorted([a * (1 - a), b * (1 - b)])
    if rank1:
        ## Fixed-rank loss via normalized difference a_1-b_1
        ## lower bound sqrt(g) q^(3/2) - sqrt(1-g) p^(3/2)
        d0 = floor_root(1 - 4 * kax * Rhi**2)
        d1 = ceil_root(1 - 4 * kin * r * r)
        gmin = (1 + d0) / 2
        gmax = (1 + d1) / 2
        sqgap = (
            max(0, floor_root(a**3 * gmin) - ceil_root((1 - a) ** 3 * (1 - gmin))) ** 2
        )
        allowance = kin * (1 / gmax + sqgap / d1)
        trial = ((1 - a) + Y * Y) * (1 + au * au + u * u) / (1 + y + l) ** 2
        if allowance > trial:
            return "yes"
        return False
    zsq = max((2 * a - 1) ** 2, (2 * b - 1) ** 2)
    # h=(t-p-b)*(1-beta), bhat=b*(1-beta)
    hlo = l * (al + l) / (1 + al + l)
    hhi = u * (au + u) / (1 + au + u)
    blo = l / (1 + au + u)
    bhi = u / (1 + al + l)
    Slo = hlo + (1 - b) * (1 - u)
    Shi = hhi + (1 - a) * (1 - l)
    Clo = hlo + a * (1 - u)
    Chi = hhi + b * (1 - l)
    Dlo = Clo * Slo * kin - bhi * bhi * zsq
    if (
        Dlo <= 0
        or 3 * hlo * hlo + 2 * hlo * (1 - u) * (2 - b) + (1 - b) * (1 - u) ** 2
        <= 3 * bhi**2
    ):
        return False
    # Cayley-Hamilton inequality for exact targets
    J = (1 - r) ** 2 * (1 + 2 * r)
    X = ceil_root(J / (1 + r * r))
    eta = min(2, J / (2 * r**3)) if r else 2

    # max (a^2 + b^2 - 2 a b * cos) on rectangle attained at corners.
    def V(A, B):
        return max(
            aa**2 + bb**2 - 2 * aa * bb * (1 - eta)
            for aa in (A, B)
            for bb in (blo, bhi)
        )

    K = (V(Clo + Slo, Chi + Shi) + zsq * bhi**2 * V(Slo, Shi) / Dlo) / Clo
    gmax = (1 + ceil_root(1 - 4 * kin * r**2)) / 2
    cmin = (1 + a * al**2) / (1 + au**2 + u**2)
    E = 2 * (1 - l) * max(0, gmax - cmin)
    trace = 2 * Slo + Clo - 2 * bhi * X
    limit = 2 * max(trace - E, 2 * trace / 3)
    return "yes" if K < limit else False


def run(a, b, mode):
    todo = [(a, b, R(0), R(1), 0)]
    Nfail = Npass = 0
    depth = 0
    area = 0
    while todo:
        a, b, l, u, i = todo.pop()
        depth = max(depth, i)
        z = test(a, b, l, u, mode)
        if z == "out":
            Nfail += 1
        elif z == "yes":
            Npass += 1
        else:
            if i >= 44:
                raise RuntimeError(a, b, l, u, mode)
            if b - a > u - l:
                mid = (a + b) / 2
                todo.extend([(a, mid, l, u, i + 1), (mid, b, l, u, i + 1)])
            else:
                mid = (l + u) / 2
                todo.extend([(a, b, l, mid, i + 1), (a, b, mid, u, i + 1)])
            continue
        area += R(1, 1 << i)
    if area != 1 or not Npass:
        raise RuntimeError("cover")
    print(mode, Npass, Nfail, depth, area, flush=True)


run(half, nine, "two")
run(1 - bridge, half, "reverse")
run(bridge, bridge, "bridge")
run(bridge, nine, "direct")
