"""Rational enclosures of cyclic scores. Python standard library only."""

from fractions import Fraction as Q


def require(x):
    if not x:
        raise ArithmeticError("cyclic score bracket failed")


def bracket(q, g):
    """Enclose (1+q*a^2)/(1+a^2+u^2) by monotone radial bisection."""
    p = 1 - q
    r2 = g * (1 - g) / (q * p)

    def a(u):
        return u / (p + q * u)

    def r(u):
        return (a(u) + u + a(u) * u) / (1 + a(u) ** 2 + u * u)

    lo, hi = Q(0), Q(1)
    for i in range(100):
        u = (lo + hi) / 2
        if r(u) ** 2 < r2:
            lo = u
        else:
            hi = u
    require(r(lo) ** 2 <= r2 <= r(hi) ** 2)
    lower = (1 + q * a(lo) ** 2) / (1 + a(hi) ** 2 + hi**2)
    upper = (1 + q * a(hi) ** 2) / (1 + a(lo) ** 2 + lo**2)
    require(0 <= upper - lower < Q(1, 10**27))
    return lower, upper


def main():
    q = Q(3, 4)
    for g, target in [(Q(4, 5), "0.760015779687"), (Q(9, 10), "0.896744400753")]:
        lo, hi = bracket(q, g)
        tol = Q(1, 2 * 10**12)
        require(Q(target) - tol < lo < hi < Q(target) + tol)
        if g == Q(9, 10):
            require(Q("0.89674440075276393") < lo < hi < Q("0.89674440075276394"))
        print("q =", q, "g =", g, "C rounded to 12 places =", target)
    require(bracket(q, Q(78, 100))[1] < q)
    g = Q(27, 28)
    require(bracket(q, g)[0] <= g <= bracket(q, g)[1])
    # A concrete failure of the unrestricted witness, not the exact target bound.
    p = 1 - q
    t = Q(1)
    b = 1 / (1 / t + 1 / (t - p) + 1 / (t + q))
    s = t - b
    require(b == Q(21, 61) and s == Q(40, 61) and 2 * b - s == Q(2, 61))
    print("Constant branch, exact crossing and unrestricted witness checked.")


if __name__ == "__main__":
    main()
