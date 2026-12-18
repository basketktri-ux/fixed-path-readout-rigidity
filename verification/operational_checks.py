"""Independent matrix and finite-data checks for the common-reader protocol.

Run with Python and NumPy only.  The bipartite basis is path first, memory
second.  Each score and test probability is obtained from the joint state.
The random examples are consistency checks, not proofs or observed data.
"""

import json
from decimal import Decimal, localcontext
from math import floor, log, log1p, pi, sqrt

import numpy as np

SEED = 365211
TOL = 1e-10
ERRORS = {}


def check(name, residual, upper=False):
    """Test equality to zero, or a nonpositive upper residual."""
    residual = np.asarray(residual)
    if not np.all(np.isfinite(residual)):
        raise ArithmeticError(name)
    err = max(0.0, float(np.max(residual if upper else abs(residual))))
    if err > TOL:
        raise ArithmeticError((name, err))
    ERRORS[name] = max(ERRORS.get(name, 0.0), err)


def pure(v):
    return np.outer(v, v.conj())


def positive_projector(d):
    w, v = np.linalg.eigh(d)
    return (v * (w > 1e-13)) @ v.conj().T


def helstrom(d):
    return float((1 + abs(np.linalg.eigvalsh(d)).sum()) / 2)


def partial_data(omega):
    """Return the qubit marginal and the difference of the two path blocks."""
    n = len(omega) // 2
    rho = np.trace(omega.reshape(2, n, 2, n), axis1=1, axis2=3)
    return rho, omega[:n, :n] - omega[n:, n:]


def test_effect(f, lam, h):
    """Joint failure effect, including both possible committed guesses."""
    failure = np.zeros((2 * len(f), 2 * len(f)), dtype=complex)
    for path, effect in enumerate((f, np.eye(len(f)) - f)):
        # |psi> = (a, lam*b), so (-b, lam*a) is orthogonal to it.
        a, b = sqrt(h), sqrt(1 - h)
        if path == 1:
            a, b = b, a
        orth = pure(np.array([-b, lam * a]))
        failure += np.kron(orth, effect)
    return failure


def score_effect(f):
    return np.kron(np.diag([1, 0]), f) + np.kron(np.diag([0, 1]), np.eye(len(f)) - f)


def observe(omega, f, lam, h):
    """Evaluate the path score and the verification click in separate tests."""
    rho, _ = partial_data(omega)
    score = np.trace(score_effect(f) @ omega)
    fail = np.trace(test_effect(f, lam, h) @ omega)
    check("real probabilities", [score.imag, fail.imag])
    score, fail = float(score.real), float(fail.real)
    check("probability range", [-score, -fail, score - 1, fail - 1], True)
    # This formula also holds for imperfect compression and missed targets.
    expected = (
        h
        - (2 * h - 1) * score
        - 2 * sqrt(h * (1 - h)) * (lam.conjugate() * rho[1, 0]).real
    )
    check("direct test versus scalar loss", fail - expected)
    # Discard only machine roundoff at zero, after checking the raw trace.
    return score, 0.0 if abs(fail) < 1e-14 else fail


def saddle(outputs, f, weights):
    """Sandwich a fixed-ensemble minimax value by a reader and a label prior."""
    check("label prior", sum(weights) - 1)
    check("nonnegative weights", -np.asarray(weights), True)
    blocks = [partial_data(omega)[1] for omega in outputs]
    d_bar = sum(p * d for p, d in zip(weights, blocks))
    dual = helstrom(d_bar)
    test = score_effect(f)
    primal = min(float(np.trace(test @ omega).real) for omega in outputs)
    check("fixed-list primal versus dual", primal - dual)
    return {"common": primal, "dual": dual, "pi": list(weights)}


def benchmark(n):
    """Use a spectral search for the cyclic amplitudes, independent of u(t)."""
    q, g = 0.75, 0.9
    r = sqrt(g * (1 - g) / (q * (1 - q)))
    phases = np.exp(2j * pi * np.arange(n) / n)
    if n == 2:
        u = np.diag([1.0, -1.0])
        x = np.sqrt([(1 + r) / 2, (1 - r) / 2])
        states = [pure(x), pure(x[::-1])]
        f = pure(np.ones(2) / sqrt(2))
        exact = (5 + sqrt(13)) / 10
    else:
        u = np.roll(np.eye(3), 1, axis=0)
        f = np.diag([1.0, 1.0, 0.0])
        h_f = q * f + (1 - q) * u.T @ (np.eye(3) - f) @ u
        lo, hi = 0.0, 2.0
        for _ in range(60):
            b = (lo + hi) / 2
            x = np.linalg.eigh(h_f + b * (u + u.T))[1][:, -1]
            if x @ u @ x < r:
                lo = b
            else:
                hi = b
        states = [pure(x * lam.conjugate() ** np.arange(3)) for lam in phases]
        exact = 0.8967444007527639
    v = np.vstack([sqrt(q) * np.eye(n), sqrt(1 - q) * u])
    powers = [np.linalg.matrix_power(u, k) for k in range(n)]
    twirled = [sum(w @ tau @ w.conj().T for w in powers) / n for tau in states]
    result = {}
    for key, inputs in [("pure", states), ("dephased", twirled)]:
        outputs = [v @ tau @ v.conj().T for tau in inputs]
        rows = []
        for lam, tau, omega in zip(phases, inputs, outputs):
            rho, d = partial_data(omega)
            off = sqrt(g * (1 - g)) * lam
            check("full target marginal", rho - [[q, off.conjugate()], [off, 1 - q]])
            if key == "dephased":
                check("invariant memory", u @ tau @ u.conj().T - tau)
            fixed, failure = observe(omega, f, lam, g)
            labelled, tailored_failure = observe(omega, positive_projector(d), lam, g)
            marginal = (1 + sqrt(1 - 4 * abs(rho[1, 0]) ** 2)) / 2
            check("input-specific readout", labelled - helstrom(d))
            check("conditional loss on target", failure - (2 * g - 1) * (g - fixed))
            check(
                "labelled loss on target",
                tailored_failure - (2 * g - 1) * (g - labelled),
            )
            rows.append([fixed, labelled, marginal, failure, tailored_failure])
        check("phase-independent rows", np.array(rows) - rows[0])
        fixed, labelled, marginal, failure, tailored_failure = rows[0]
        expected_fixed = exact if key == "pure" else (0.5 if n == 2 else 7 / 12)
        check(
            "reported scores",
            [
                fixed - expected_fixed,
                labelled - (g if key == "pure" else q),
                marginal - g,
            ],
        )
        bound = saddle(outputs, f if key == "pure" else np.eye(n), [1 / n] * n)
        result[key] = {
            "specified_reader": fixed,
            "input_specific": labelled,
            "extension_optimum": float(marginal),
            "specified_reader_failure": failure,
            "input_specific_failure": tailored_failure,
            "fixed_ensemble": bound,
        }
    if n == 2:
        # Asymmetric pair on the same target circle.  For 2x2 Hermitian
        # matrices of fixed trace, minimizing the Frobenius norm also
        # minimizes the trace norm.  The least favourable prior is interior.
        twist = np.diag([1, np.exp(0.45j)])
        t = twist @ states[1] @ twist.conj().T
        inputs = [states[0], 0.9 * t + 0.1 * np.diag(t.diagonal())]
        outputs = [v @ tau @ v.conj().T for tau in inputs]
        d0, d1 = [partial_data(omega)[1] for omega in outputs]
        step = d0 - d1
        p = float(-np.vdot(step, d1).real / np.vdot(step, step).real)
        f_mix = positive_projector(d1 + p * step)
        result["asymmetric_pair"] = saddle(outputs, f_mix, [p, 1 - p])
        check(
            "nonuniform dual improves on uniform",
            result["asymmetric_pair"]["dual"] + 1e-5 - helstrom((d0 + d1) / 2),
            True,
        )
    return result


def threshold(prob):
    """Smallest positive N for a strict zero-count tail bound below 5%."""
    alpha = Decimal("0.05")
    n = floor(log(float(alpha)) / log1p(-float(prob))) + 1
    prev, tail = (1 - prob) ** (n - 1), (1 - prob) ** n
    if not (tail < alpha <= prev):
        raise ArithmeticError("zero-count threshold")
    return {
        "floor": float(prob),
        "N": n,
        "tail_N_minus_one": float(prev),
        "tail_N": float(tail),
    }


def thresholds():
    """Evaluate uniform phase lists with 60-digit decimal arithmetic."""
    with localcontext() as ctx:
        ctx.prec = 60
        q, g, eps = map(Decimal, ("0.75", "0.90", "0.001"))
        eta = eps * sum((x.sqrt() + (x - eps).sqrt()) ** -2 for x in (q, 1 - q)).sqrt()
        results = {
            "q": float(q),
            "g": float(g),
            "epsilon0": float(eps),
            "eta0": float(eta),
        }
        for n in (2, 3):

            def gap(k, p, n=n):
                return ((1 - p) ** n * g**k * (1 - g) ** (n - k)).sqrt() - (
                    p**n * (1 - g) ** k * g ** (n - k)
                ).sqrt()

            root = min(abs(gap(k, q)) for k in range(n + 1))
            # For each rank the gap is decreasing. A sign change gives zero.
            det, k_min = min(
                (max(Decimal(0), gap(k, q + eps), -gap(k, q - eps)), k)
                for k in range(n + 1)
            )
            cases = {
                "exact": threshold(root**2),
                "amplitude": threshold(max(Decimal(0), root - eta) ** 2),
                "determinant": threshold(det**2),
            }
            expected = (132, 134, 134) if n == 2 else (4416, 4836, 4532)
            check(
                "zero-count thresholds",
                np.array([item["N"] for item in cases.values()]) - expected,
            )
            results[f"n={n}"] = dict(
                cases,
                minimizing_rank=k_min,
                exact_score_ceiling=float(g - root**2 / (2 * g - 1)),
            )
        return results


def stress_test():
    """Non-diagonal path compression, mixed inputs and nonuniform phases."""
    rng = np.random.default_rng(SEED)
    count, labels, crossings = 0, 0, 0

    def gaussian(n):
        return rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))

    def unitary(n):
        u, r = np.linalg.qr(gaussian(n))
        return u * np.sign(np.diag(r).real)

    for n in range(2, 6):
        eye = np.eye(n)
        for trial in range(50):
            count += 1
            q, h = rng.uniform(0.15, 0.85), rng.uniform(0.55, 0.98)
            if trial == 0 and n % 2 == 0:
                q = 0.5  # An interval where the rank n/2 gap crosses zero.
            eps = 0.001
            eta = eps * sqrt(sum((sqrt(x) + sqrt(x - eps)) ** -2 for x in (q, 1 - q)))
            a, b, basis, rot = [unitary(n) for _ in range(4)]
            vals = q + np.linspace(-eps, eps, n)
            c = (basis * vals) @ basis.conj().T
            x0 = (a @ basis * np.sqrt(vals)) @ basis.conj().T
            x1 = (b @ basis * np.sqrt(1 - vals)) @ basis.conj().T
            actual = np.vstack([x0, x1])
            ideal = np.vstack([sqrt(q) * a, sqrt(1 - q) * b])
            check("isometry", actual.conj().T @ actual - eye)
            check("compression", x0.conj().T @ x0 - c)
            check("compression norm", np.linalg.norm(c - q * eye, ord=2) - eps)
            check(
                "isometry norm bound", np.linalg.norm(actual - ideal, ord=2) - eta, True
            )
            # Recover C from n^2 basis and coherent-superposition settings.
            diag = np.sum(abs(x0) ** 2, axis=0)
            recovered = np.diag(diag.astype(complex))
            for i in range(n):
                for j in range(i + 1, n):
                    z = diag[i] + diag[j]
                    re = (np.linalg.norm(x0[:, i] + x0[:, j]) ** 2 - z) / 2
                    im = (z - np.linalg.norm(x0[:, i] + 1j * x0[:, j]) ** 2) / 2
                    recovered[i, j] = re + 1j * im
                    recovered[j, i] = re - 1j * im
            check("coherent calibration", recovered - c)

            phases = np.exp(2j * pi * (np.arange(n) + rng.uniform(-0.35, 0.35, n)) / n)
            weights = []
            for j, lam in enumerate(phases):
                other = np.delete(phases, j)
                weights.append(np.prod(-other / (lam - other)))
            norm = np.sum(np.abs(weights))
            mu = np.abs(weights) / norm
            ranks = np.arange(n + 1)

            def gaps(p, n=n, h=h, ranks=ranks):
                return np.sqrt(
                    (1 - p) ** n * h**ranks * (1 - h) ** (n - ranks)
                ) - np.sqrt(p**n * (1 - h) ** ranks * h ** (n - ranks))

            ideal_root = min(abs(gaps(q))) / norm
            safe = np.maximum(0, np.maximum(gaps(q + eps), -gaps(q - eps)))
            crossings += int(min(safe) == 0)
            det_floor = (min(safe) / norm) ** 2
            amp_floor = max(0, ideal_root - eta) ** 2
            k = trial % (n + 1)
            p = rot[:, :k] @ rot[:, :k].conj().T
            f = (rot * rng.uniform(size=n)) @ rot.conj().T
            left = (sqrt(h) * p + sqrt(1 - h) * (eye - p)) @ x1
            right = (sqrt(1 - h) * p + sqrt(h) * (eye - p)) @ x0
            roots = [left - lam * right for lam in phases]
            dets = np.linalg.det(roots)
            check(
                "calibrated interpolation",
                weights @ dets
                - np.linalg.det(left)
                + np.prod(phases) * np.linalg.det(right),
            )
            check(
                "determinant endpoint",
                safe[k] - abs(abs(np.linalg.det(left)) - abs(np.linalg.det(right))),
                True,
            )
            check(
                "calibrated contraction",
                np.linalg.svd(roots, compute_uv=False) - 1,
                True,
            )
            ideal_losses, losses, minima = [], [], []
            for j, lam in enumerate(phases):
                labels += 1
                m = gaussian(n)
                tau = m @ m.conj().T / np.vdot(m, m).real
                omega = actual @ tau @ actual.conj().T
                _, bad = observe(omega, f, lam, h)
                _, nominal = observe(ideal @ tau @ ideal.conj().T, f, lam, h)
                _, sharp = observe(omega, p, lam, h)
                check(
                    "projector residual",
                    sharp - np.trace(roots[j] @ tau @ roots[j].conj().T),
                )
                check(
                    "projector determinant lower bound", abs(dets[j]) ** 2 - sharp, True
                )
                check(
                    "amplitude variation",
                    abs(sqrt(max(0, bad)) - sqrt(max(0, nominal))) - eta,
                    True,
                )
                # Minimize the failure probability over all input states,
                # allowing each label its own preparation and keeping F fixed.
                effect = actual.conj().T @ test_effect(f, lam, h) @ actual
                minima.append(np.linalg.eigvalsh(effect)[0])
                ideal_losses.append(nominal)
                losses.append(bad)
            check("ideal floor", ideal_root**2 - mu @ ideal_losses, True)
            check("optimal versus mixed input", np.array(minima) - losses, True)
            check("calibrated amplitude floor", amp_floor - mu @ minima, True)
            check("calibrated determinant floor", det_floor - mu @ minima, True)
    return {
        "lists": count,
        "phase_inputs": labels,
        "zero_determinant_floors": crossings,
    }


if __name__ == "__main__":
    result = {
        "seed": SEED,
        "opposite_pair": benchmark(2),
        "equilateral_triple": benchmark(3),
        "zero_failure_thresholds": thresholds(),
        "random_calibration_checks": stress_test(),
        "tolerance": TOL,
        "max_errors_or_positive_violations": ERRORS,
    }
    print(json.dumps(result, indent=2, allow_nan=False))
