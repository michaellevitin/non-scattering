"""Rigorous enclosures of Bessel functions of integer order.

Two independent routes are provided.

taylor_enclosure   exact rational arithmetic: two consecutive partial sums of
                   the alternating Taylor series, taken after the terms have
                   started to decrease, enclose J_n(x).
arb_value          ball arithmetic (Arb, through python-flint).
"""
from __future__ import annotations

from fractions import Fraction
from math import factorial

from flint import arb, fmpq, ctx


def taylor_enclosure(n: int, x: Fraction, last: int):
    """Return (lo, hi) with lo < J_n(x) < hi, from the partial sums ending at
    the indices last and last+1 of
        J_n(x) = sum_j (-1)^j (x/2)^(2j+n) / (j! (j+n)!).
    Requires x > 0 and that the terms decrease in modulus from index `last`
    on; this is checked, and ValueError is raised otherwise."""
    if x <= 0:
        raise ValueError("x must be positive")
    q = (x / 2) ** 2
    # |t_{j+1}/t_j| = q/((j+1)(j+n+1)) is decreasing in j
    if q >= (last + 1) * (last + n + 1):
        raise ValueError("terms do not decrease yet at this index")
    t = (x / 2) ** n / factorial(n)
    s = t
    for j in range(last):
        t = -t * q / ((j + 1) * (j + n + 1))
        s += t
    s_next = s - t * q / ((last + 1) * (last + n + 1))
    return (min(s, s_next), max(s, s_next))


def to_arb(x: Fraction):
    """Exact rational as an Arb ball."""
    return arb(fmpq(x.numerator, x.denominator))


def arb_value(n: int, x: Fraction, prec: int = 256):
    """Ball enclosure of J_n(x)."""
    old = ctx.prec
    ctx.prec = prec
    try:
        return arb(fmpq(x.numerator, x.denominator)).bessel_j(n)
    finally:
        ctx.prec = old
