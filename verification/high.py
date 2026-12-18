"""Scalar certificate for the biased-prior part of the three-phase theorem.
This file uses the integer interval operations in bounds.py. All test
decisions use outward rounding, including the choice of the multiplier.
"""

from bounds import I, S, box, span, cut


def test(a, w, tip):
    # tip: u=a, p=a*w; strip: p=a, u=a*w.
    p, u = (a * w, a) if tip else (a, a * w)
    q = 1 - p
    if p.a > S // 10 or (tip and (q * u).a > w.b):
        return -1
    z = 1 - 2 * p
    if tip:
        alpha = box(1) / (w + q)
    else:
        alpha = w / (1 + q * w)
    alpha = cut(alpha, 0, 1)
    r = cut((alpha + u + alpha * u) / (1 + alpha.sq() + u.sq()), 0, 1)
    b0 = box(1) / ((1 - u) * (1 + alpha + u))  # b/u
    b = b0 * u
    s0 = (w + b0 * (alpha + u)) if tip else (1 + w * b0 * (alpha + u))  # s/a
    s = s0 * a
    c = s + z
    d = c + s
    T = d + s
    # Matrix congruence diag(1,L), removes b=0 singularity.
    L = box(1) if tip else w
    A = s0 * q * (w if tip else 1) / b0.sq()  # L^2 s p q/b^2
    # Upper estimates X,H from the exact target condition.
    R = I(r.a)
    J = (1 - R).sq() * (1 + 2 * R)
    X = I(min(S, (J / (1 + R.sq())).sqrt().b))
    H = I(2 * S if R.a == 0 else min(2 * S, (J / (2 * R.sq() * R)).b))
    bt = b0 if tip else w * b0
    kt = q * w if tip else q
    # lower estimate for mean second coefficient divided by a
    G = 3 * s * s0 + 2 * z * s0 - kt - 3 * b * bt
    if G.a <= 0:
        return None
    # choose any passing value from this fixed finite set
    for m in [0] if not tip else [0, 10, 15, 20, 24, 28, 32, 35, 38]:
        t = I(m * (S // 100))
        if (G - 7 * b * bt * t.sq()).a <= 0:
            continue
        L0 = T - 2 * b * X * (1 + t)
        # lower bound on T_j-sigma_j when mean score >= C
        ell = L0 - 2 * p - 2 * b * r * t
        ell = I(max(ell.a, (2 * L0 / 3).a))
        if ell.a <= 0:
            continue
        B = b * t * (t + X)
        K = (1 + t + B) / (2 * ell)
        # M(h)=M(0)+h N plus off diagonal sine term, h=1-Re(det U).
        P11 = c - 2 * b * t
        P12 = L * (-z + 2 * t * s + 2 * b * t)
        P22 = A + L.sq() * (
            4 * t * z - t.sq() * (T + z.sq() / c) - 2 * b * t.sq() * (t + X * (X + 2))
        )
        D1 = -d
        D2 = L * z
        W1 = b
        W2 = -3 * L * b * t
        M11 = P11 - K * ((D1 + W1).sq() + t * D1.sq() + B)
        M12 = P12 - K * ((D1 + W1) * (D2 + W2) + t * D1 * D2)
        M22 = P22 - K * ((D2 + W2).sq() + t * D2.sq())
        if M11.a <= 0 or M22.a <= 0 or (M11 * M22 - M12.sq()).a <= 0:
            continue
        N11 = 2 * K * D1 * W1
        N22 = 2 * K * D2 * W2
        N12 = K * (D1 * W2 + D2 * W1) - 2 * L * b * t
        S12 = 2 * L * b * t - K * (D1 * W2 - D2 * W1)
        E11 = M11 + H * N11
        E12 = M12 + H * N12
        E22 = M22 + H * N22
        if min(E11.a, E22.a) <= 0:
            continue
        # Bernstein coefficients of the determinant on [0,H]
        end = E11 * E22 - E12.sq() - H * (2 - H) * S12.sq()
        mid = M11 * E22 + M22 * E11 - 2 * M12 * E12 - 2 * H * S12.sq()
        if min(end.a, mid.a) > 0:
            return m
    return None


def run(tip):
    init = span(0, ".3333333333333334" if tip else ".1")
    stack = [(init, span(0, 1), 0)]
    area = 0
    count = {}
    depth = 0
    while stack:
        a, w, i = stack.pop()
        verdict = test(a, w, tip)
        if verdict is not None:
            area += (a.b - a.a) * (w.b - w.a)
            count[verdict] = count.get(verdict, 0) + 1
            depth = max(depth, i)
            continue
        if i >= 60:
            raise ArithmeticError((a, w, i))
        if 3 * (a.b - a.a) > w.b - w.a:
            stack.extend((v, w, i + 1) for v in a.half())
        else:
            stack.extend((a, v, i + 1) for v in w.half())
    if area != init.b * S or sum(count.values()) <= count.get(-1, 0):
        raise ArithmeticError("incomplete cover")
    print(
        "tip" if tip else "strip",
        sum(count.values()) - count.get(-1, 0),
        "certified,",
        count.get(-1, 0),
        "excluded, depth",
        depth,
        sorted(count.items()),
        flush=True,
    )


if __name__ == "__main__":
    run(False)
    run(True)
