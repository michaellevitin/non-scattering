"""Counting the eigenvalues of B = J* |p|^2 J above one on the tenfold
domain, character by character (supplement, the subsection on spectral counts).

For the character j (angular orders m = j mod 10) let L be spanned by the
energy-orthonormal functions
    e_{m,s} = (Z_{m,s} - Z_{m,s+1}) / (2 sqrt(n+2)),   n = |m| + 2s <= 140.
With p_18 the truncation of the centre polynomial to degree 180, the matrix
Bmat holds the coefficients of p_18 e_{m,s} in the orthonormal L^2 basis
sqrt(n'+1) Z_{m',s'}, and Bmat^T Bmat approximates the compression of B to L.

Construction.  Bmat is computed in double precision with the a priori error
bound derived in error_budget(); its Gram matrix is then enclosed in ball
arithmetic.  No other floating-point result is trusted.

Inertia.  For a symmetric ball matrix M and any real matrix U (an
approximate eigenvector matrix proposed by numpy), let Lambda be a real
diagonal matrix.  If ||U^T U - I||_F < 1 then U is invertible, so M and
U^T M U have the same inertia; if moreover ||U^T M U - Lambda||_F <
min |Lambda_ii|, Weyl's inequality shows that U^T M U has as many positive
eigenvalues as Lambda has positive entries, and no zero eigenvalue.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
from flint import arb, arb_mat, fmpq, ctx

from . import data, disk

DEG_L, DEG_L0 = 140, 42      # L: n <= 140;  L_0: n <= 42
TRUNC = 18                   # p_18
LENGTH = 170                 # radial indices 0..169 are enough (checked)
PREC = 128


def modes(j: int, max_degree: int) -> list:
    """(m, s) with m = j mod 10 and |m| + 2s <= max_degree."""
    out = []
    for m in range(-max_degree, max_degree + 1):
        if (m - j) % 10 == 0:
            out += [(m, s) for s in range((max_degree - abs(m)) // 2 + 1)]
    return out


def build(j: int, p: list):
    """Float matrix Bmat for the character j, the list of columns (m, s),
    and the number of rows before removal of zero rows."""
    cols = modes(j, DEG_L)
    pf = [float(v) for v in p[:TRUNC + 1]]
    if any(Fraction(a) != b for a, b in zip(pf, p)):
        raise ValueError("coefficients are not doubles")
    prop = {ms: disk.propagate(ms[0], ms[1], 10 * TRUNC, 10, LENGTH)
            for ms in modes(j, DEG_L + 2)}
    orders = sorted({m + 10 * jj for m, _ in cols for jj in range(TRUNC + 1)})
    block = {mp: i * LENGTH for i, mp in enumerate(orders)}
    B = np.zeros((len(orders) * LENGTH, len(cols)))
    idx = np.arange(LENGTH, dtype=np.float64)
    for c, (m, s) in enumerate(cols):
        n = abs(m) + 2 * s
        X, Y = prop[(m, s)], prop[(m, s + 1)]
        for jj in range(TRUNC + 1):
            mp = m + 10 * jj
            w = pf[jj] / (2 * np.sqrt((n + 2) * (abs(mp) + 2 * idx + 1)))
            B[block[mp]:block[mp] + LENGTH, c] = (X[jj] - Y[jj]) * w
    rows = B.shape[0]
    B = B[np.any(B != 0.0, axis=1)]
    return B, cols, rows


def to_arb_mat(M: np.ndarray) -> arb_mat:
    r, c = M.shape
    return arb_mat(r, c, [arb(float(x)) for x in M.ravel()])


def frobenius_upper(M: arb_mat):
    s = arb(0)
    for i in range(M.nrows()):
        for k in range(M.ncols()):
            v = M[i, k]
            s += v * v
    return s.sqrt().upper()


def inertia(G: arb_mat, diag_shift: list):
    """Certified number of positive eigenvalues of G + diag(diag_shift).
    Returns (count, (e, f, gap)) with upper bounds e >= ||U^T U - I||_F,
    f >= ||U^T M U - Lambda||_F and gap = min |Lambda_ii|; raises
    ArithmeticError unless e < 1 and f < gap."""
    n = G.nrows()
    D = arb_mat(n, n)
    for i, d in enumerate(diag_shift):
        D[i, i] = d
    M = G + D
    mid = np.array([[float(M[i, k].mid()) for k in range(n)] for i in range(n)])
    lam, Uf = np.linalg.eigh((mid + mid.T) / 2)
    U = to_arb_mat(Uf)
    Ut = U.transpose()
    E = Ut * U
    F = Ut * (M * U)
    for i in range(n):
        E[i, i] -= 1
        F[i, i] -= arb(float(lam[i]))
    e, f = frobenius_upper(E), frobenius_upper(F)
    gap = arb(float(np.min(np.abs(lam))))
    if not (e < 1 and f < gap):
        raise ArithmeticError(f"inertia not certified: {e}, {f}, {gap}")
    return int(np.sum(lam > 0)), (e, f, gap)


def constants(p: list) -> dict:
    """Exact rational constants of the Schur-complement estimate."""
    eta_p = data.ETA_P
    A = sum(p) + eta_p
    b_H = sum(p[a] * p[b] for a in range(31) for b in range(31) if a + b > 9) + 2 * A * eta_p
    g2 = Fraction(1, 141 ** 2)
    S = g2 / (1 - A * A * g2)
    return dict(A=A, tail=A * A * g2, S=S, corr0=S * b_H ** 2,
                corr1=2 * S * (A * A / 43) ** 2,
                trunc=A * (eta_p + sum(p[TRUNC + 1:])))


def error_budget(A: Fraction, ncols: int) -> Fraction:
    """Upper bound for ||fl(Bmat)^T fl(Bmat) - Bmat^T Bmat||.

    One step of the recurrence has relative error <= 3.01u, so after at most
    180 steps the l^1 error of a propagated vector is <= 546u (this includes
    an allowance for underflow).  The scaling by p_j/(2 sqrt((n+2)(n'+1))),
    which is at most p_j/2, and the subtraction add a relative error
    <= 4.01u.  Hence each column has l^1 error <= (A/2)(2*546 + 9)u, and
    ||fl(Bmat) - Bmat|| <= sqrt(ncols) times this.  Finally ||Bmat|| <=
    A/sqrt(2) < 38."""
    u = disk.U_ROUND
    e_col = A / 2 * (2 * 546 + 9) * u
    root = Fraction(32)
    if root * root < ncols:
        raise ValueError
    e_B = root * e_col
    return (76 + e_B) * e_B


def character(j: int, p: list) -> dict:
    """Certified inertia counts for the character j."""
    old = ctx.prec
    ctx.prec = PREC
    try:
        Bf, cols, rows = build(j, p)
        Ba = to_arb_mat(Bf)
        G = Ba.transpose() * Ba
        low = [arb(fmpq(-10001, 10000))] * len(cols)                  # -1 - 0.0001
        up = [arb(fmpq(-9998, 10000)) if abs(m) + 2 * s <= DEG_L0     # -1 + 0.0002
              else arb(fmpq(-51, 100)) for m, s in cols]              # -1 + 0.49
        n_low, m_low = inertia(G, low)
        n_up, m_up = inertia(G, up)
        return dict(dim=len(cols), rows=rows, lower=n_low, upper=n_up,
                    margins=(m_low, m_up))
    finally:
        ctx.prec = old
