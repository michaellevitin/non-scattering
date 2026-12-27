"""Disk polynomials and multiplication by z (supplement, the subsection on spectral counts).

    Z_{m,s} = R_n^{|m|}(r) e^{i m theta},   n = |m| + 2s,
where R_n^mu(r) = r^mu P_s^{(0,mu)}(2r^2 - 1) is the Zernike radial
polynomial, R_n^mu(1) = 1.  With the measure dA/pi the Z_{m,s} are
orthogonal and ||Z_{m,s}||^2 = 1/(n+1).

Multiplication by z = r e^{i theta}:
    m >= 0:  z Z_{m,s} = (n+m+2)/(2(n+1)) Z_{m+1,s} + (n-m)/(2(n+1)) Z_{m+1,s-1}
    m <  0:  z Z_{m,s} = (n-mu+2)/(2(n+1)) Z_{m+1,s+1} + (n+mu)/(2(n+1)) Z_{m+1,s},
             mu = -m.
The coefficients are nonnegative and add up to one.  selftest() verifies
these identities in exact polynomial arithmetic.

propagate() applies the recurrence in double precision.  All quantities are
nonnegative, so one step has relative error at most (1+u)^3 - 1 in each
entry (one rounding for each coefficient, product and sum), u = 2^-53.
"""
from __future__ import annotations

from fractions import Fraction
from math import factorial

import numpy as np

U_ROUND = Fraction(1, 2 ** 53)


def step_coefficients(m: int, s: int):
    """(target s for the first term, its coefficient, target s for the second
    term, its coefficient) as exact rationals, for z Z_{m,s}."""
    n = abs(m) + 2 * s
    if m >= 0:
        return s, Fraction(n + m + 2, 2 * (n + 1)), s - 1, Fraction(n - m, 2 * (n + 1))
    mu = -m
    return s + 1, Fraction(n - mu + 2, 2 * (n + 1)), s, Fraction(n + mu, 2 * (n + 1))


def radial(n: int, mu: int) -> dict:
    """Zernike radial polynomial R_n^mu as {power of r: Fraction}."""
    if (n - mu) % 2 or n < mu:
        raise ValueError
    return {n - 2 * k: Fraction((-1) ** k * factorial(n - k),
                                factorial(k) * factorial((n + mu) // 2 - k)
                                * factorial((n - mu) // 2 - k))
            for k in range((n - mu) // 2 + 1)}


def selftest(max_degree: int = 14) -> bool:
    """Check the multiplication identities and the norms exactly."""
    for mu in range(0, max_degree + 1):
        for s in range(0, (max_degree - mu) // 2 + 1):
            n = mu + 2 * s
            R = radial(n, mu)
            if sum(R.values()) != 1:
                return False
            # ||Z||^2 = int_0^1 R^2 2r dr = 1/(n+1)
            norm = sum(a * b * Fraction(2, i + j + 2) for i, a in R.items() for j, b in R.items())
            if norm != Fraction(1, n + 1):
                return False
            lhs = {e + 1: v for e, v in R.items()}           # r R_n^mu
            for m in ({mu, -mu}):
                s1, a, s2, b = step_coefficients(m, s)
                mu2 = abs(m + 1)
                rhs = {}
                for sj, cj in ((s1, a), (s2, b)):
                    if cj == 0:
                        continue
                    if sj < 0:
                        return False
                    for e, v in radial(mu2 + 2 * sj, mu2).items():
                        rhs[e] = rhs.get(e, 0) + cj * v
                rhs = {e: v for e, v in rhs.items() if v != 0}
                if rhs != lhs:
                    return False
    return True


def propagate(m: int, s: int, steps: int, every: int, length: int) -> list:
    """Coefficient vectors of z^t Z_{m,s} in the basis Z_{m+t,.} for
    t = 0, every, 2 every, ..., steps; each is a float array of the given
    length indexed by the radial index."""
    v = np.zeros(length)
    v[s] = 1.0
    out = [v.copy()]
    idx = np.arange(length, dtype=np.float64)
    for t in range(steps):
        mm = m + t
        n = abs(mm) + 2 * idx
        new = np.zeros(length)
        if mm >= 0:
            a = (n + mm + 2) / (2 * (n + 1))
            b = (n - mm) / (2 * (n + 1))
            new += a * v
            new[:-1] += (b * v)[1:]
        else:
            mu = -mm
            a = (n - mu + 2) / (2 * (n + 1))
            b = (n + mu) / (2 * (n + 1))
            if v[-1] != 0.0:
                raise OverflowError("vector length too small")
            new[1:] += (a * v)[:-1]
            new += b * v
        v = new
        if (t + 1) % every == 0:
            out.append(v.copy())
    return out
