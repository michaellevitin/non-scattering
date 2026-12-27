"""The Dirichlet spectrum of the tenfold domain near 1.

  (i)  the eigenvalue 1 has multiplicity at most three;
  (ii) reflection-even eigenvalues other than 1 satisfy |lambda - 1| > 0.000079.

Supplement: the subsection on spectral counts, and the subsection on the
reference map and field (gap).  The current labels of the statements and
sections are in lib/labels.py.

Part (i) is verified here.  Under the conformal map the eigenspace at 1 is
the kernel of Id - B, B = J* |p|^2 J on H^1_0 of the unit disk.  For each
character of the rotation group the number of eigenvalues of B above one is
bracketed by the certified inertia of two finite comparison matrices; see
lib/tenfold_spectrum.py.  Part (ii) follows from the same counts and a few
rational inequalities.
"""
from __future__ import annotations

from fractions import Fraction as Q

from lib import data, disk, tenfold_spectrum
from lib.report import Report, show
from lib.labels import statement, section

SEC, PROP = section("counts"), statement("spectrum.multiplicity")
# claimed table of the supplement: character -> (dim L, lower count, upper count)
TABLE = {0: (1009, 25, 26), 1: (994, 24, 25), 2: (1008, 24, 24),
         3: (994, 24, 24), 4: (1008, 24, 24), 5: (994, 24, 24)}


def constants(rep: Report, p: list):
    rep.add("spectrum.data", PROP, SEC, "31 positive centre coefficients",
            len(p) == 31 and all(v > 0 for v in p))
    rep.add("spectrum.recurrence", PROP, SEC,
            "multiplication by z on disk polynomials, and their norms (exact, degree <= 14)",
            disk.selftest())
    c = tenfold_spectrum.constants(p)
    for key, bound, text in (
            ("A", "53", "A = sum p_j + eta_p < 53"),
            ("tail", "0.14", "A^2 gamma_H^2 < 0.14"),
            ("corr0", "0.000055", "Schur correction on L_0: S b_H^2 < 0.000055"),
            ("corr1", "0.489", "Schur correction on L_1: 2 S (A^2/43)^2 < 0.489"),
            ("trunc", "1.72e-6", "truncation to p_18: A (eta_p + sum_{j>=19} p_j) < 1.72e-6")):
        rep.add(f"spectrum.const.{key}", PROP, SEC, text, c[key] < Q(bound),
                value=show(c[key], 10), bound=bound)
    dG = tenfold_spectrum.error_budget(c["A"], 1010)
    rep.add("spectrum.assembly", PROP, SEC,
            "rounding error of the assembled Gram matrix is below 1e-8",
            dG < Q("1e-8"), value=show(dG), bound="1e-8")
    trunc, c0, c1 = Q("1.72e-6"), Q("0.000055"), Q("0.489")
    rep.add("spectrum.shift.lower", PROP, SEC,
            "G - 0.0001 lies strictly below the compression of B to L",
            trunc + dG < Q("0.0001"), value=show(trunc + dG), bound="0.0001")
    rep.add("spectrum.shift.upper", PROP, SEC,
            "G + (0.0002 on L_0, 0.49 on L_1) lies strictly above the Schur complement",
            trunc + dG + c0 < Q("0.0002") and trunc + dG + c1 < Q("0.49"),
            value=f"{show(trunc + dG + c0)}, {show(trunc + dG + c1)}", bound="0.0002, 0.49")


def counts(rep: Report, p: list):
    total = 0
    for j in sorted(TABLE):
        dim, lo, up = TABLE[j]
        try:
            r = tenfold_spectrum.character(j, p)
        except ArithmeticError as err:
            rep.add(f"spectrum.char.{j}", PROP, SEC, "certified inertia counts", False, note=str(err))
            continue
        note = "; ".join(f"||U^T U - I|| <= {e.str(3)}, residual <= {f.str(3)}, "
                         f"min |eigenvalue| = {g.str(6)}" for e, f, g in r["margins"])
        rep.add(f"spectrum.char.{j}", PROP, SEC,
                f"dim L = {dim}; eigenvalues above one: lower count {lo}, upper count {up}",
                (r["dim"], r["lower"], r["upper"]) == (dim, lo, up) and r["dim"] <= 1010,
                value=f"dim {r['dim']}, lower {r['lower']}, upper {r['upper']}", note=note)
        # characters j and 10-j are conjugate; 0 and 5 are self-conjugate
        total += (up - lo) * (1 if j in (0, 5) else 2)
    rep.add("spectrum.multiplicity", PROP, SEC,
            "sum over the ten characters of (upper - lower) is at most 3",
            total <= 3, value=str(total), bound="3")


def gap(rep: Report, p: list):
    """Part (ii).  With eps = 0.00008, the comparison matrices of part (i)
    also bracket the number of eigenvalues of B above 1 + eps (from below)
    and at or above 1 - eps (from above).  The window [1 - eps, 1 + eps]
    therefore contains at most `upper - lower` eigenvalues in each character,
    three in all, and these are the three eigenvalues equal to one."""
    sec, prop = section("reference"), statement("spectrum.gap")
    eps = Q("0.00008")
    c = tenfold_spectrum.constants(p)
    dG = tenfold_spectrum.error_budget(c["A"], 1010)
    trunc, c0, c1, tail = Q("1.72e-6"), Q("0.000055"), Q("0.489"), Q("0.14")
    rep.add("spectrum.gap.error", prop, sec,
            "error of the finite matrix approximation is below 0.00001172",
            trunc + dG < Q("0.00001172"), value=show(trunc + dG), bound="0.00001172")
    rep.add("spectrum.gap.lower", prop, sec,
            "G - 0.0001 lies below (compression of B) - eps",
            trunc + dG + eps < Q("0.0001"), value=show(trunc + dG + eps), bound="0.0001")
    # Schur complement at the level 1 - eps: (1 - eps - B_HH)^{-1} exceeds
    # (1 - B_HH)^{-1} by a factor at most (1 - tail)/(1 - tail - eps)
    f = (1 - tail) / (1 - tail - eps)
    rep.add("spectrum.gap.upper", prop, sec,
            "G + (0.0002, 0.49) lies above (Schur complement at level 1 - eps) + eps",
            c["tail"] < tail and trunc + dG + f * c0 + eps < Q("0.0002")
            and trunc + dG + f * c1 + eps < Q("0.49"),
            value=f"{show(trunc + dG + f * c0 + eps)}, {show(trunc + dG + f * c1 + eps, 10)}",
            bound="0.0002, 0.49")
    rep.add("spectrum.gap.window", prop, sec,
            "eps/(1 + eps) > 0.000079, so |1/nu - 1| > 0.000079 when |nu - 1| > eps",
            eps / (1 + eps) > Q("0.000079"), value=show(eps / (1 + eps), 10), bound="0.000079")
    total = sum((up - lo) * (1 if j in (0, 5) else 2) for j, (_, lo, up) in TABLE.items())
    rep.add("spectrum.gap.count", prop, sec,
            "the counts of the table leave room for exactly the three eigenvalues at one "
            "(uses the certified counts spectrum.char.*)", total == 3, value=str(total), bound="3")


def run(quick: bool = False) -> Report:
    """All checks of this module.  With quick=True the inertia counts
    (about five minutes) are skipped and reported as pending."""
    rep = Report()
    if not data.available():
        rep.pending("spectrum.counts", PROP, SEC, "eigenvalue counts", "data/tenfold_map.hex")
        return rep
    p = data.tenfold_coefficients()
    constants(rep, p)
    if quick:
        rep.pending("spectrum.counts", PROP, SEC,
                    "inertia counts of the comparison matrices", "a run without --quick")
    else:
        counts(rep, p)
    gap(rep, p)
    return rep


if __name__ == "__main__":
    import sys
    r = run(quick="--quick" in sys.argv[1:])
    print(r.text())
    raise SystemExit(0 if r.ok else 1)
