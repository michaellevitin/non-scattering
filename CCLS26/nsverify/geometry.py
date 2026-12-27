"""Geometry of the tenfold reference domain.

  (i)   radial bounds 30.52 < b < 33.42 and star-shapedness;
  (ii)  J_4 has no zero on [30.52, 33.42] and |J_4| > 0.008 there, hence
        |m_3| > 3000;
  (iii) the domain is not convex.

Supplement: the subsection on radial enclosures, and the end of the
subsection on the nonlinear equations (non-convexity).  The current labels
of the statements and sections are in lib/labels.py.
"""
from __future__ import annotations

from fractions import Fraction as Q

from lib import data
from lib.bessel import taylor_enclosure, arb_value, to_arb
from lib.report import Report, show
from lib.labels import statement, section

SEC_RADIAL, SEC_GEOM = section("radial"), section("nonlinear")
PROP_RADII, PROP_BESSEL, PROP_NONCONVEX = (statement("geometry.radii"),
    statement("geometry.bessel"), statement("geometry.nonconvex"))
RADII = (Q("30.52"), Q("33.42"))             # radial bounds
# claimed enclosures of J_4 at the end points, and index of the partial sum
J4_CLAIMS = {
    Q("30.52"): (Q("0.02134"), Q("0.02135"), 64),
    Q("33.42"): (Q("0.01607"), Q("0.01608"), 64),
}
PI_LO = Q("3.14")                             # 3.14 < pi
SQRT5_LO, SQRT5_HI = Q("2.236"), Q("2.2361")  # checked below by squaring


def j4_checks(rep: Report):
    enc = {}
    for x, (lo, hi, last) in J4_CLAIMS.items():
        a, b = taylor_enclosure(4, x, last)
        enc[x] = (a, b)
        rep.add(f"geometry.J4.value.{show(x)}", PROP_BESSEL, SEC_RADIAL,
                f"{show(lo)} < J_4({show(x)}) < {show(hi)}  (partial sums {last}, {last + 1})",
                lo < a and b < hi,
                value=f"({float(a):.15f}, {float(b):.15f})", bound=f"({show(lo)}, {show(hi)})")
        ball = arb_value(4, x)
        rep.add(f"geometry.J4.arb.{show(x)}", PROP_BESSEL, SEC_RADIAL,
                f"ball arithmetic agrees with the rational enclosure at {show(x)}",
                bool(ball > to_arb(lo)) and bool(ball < to_arb(hi)), value=str(ball))
    a, b = RADII
    (alo, ahi), (blo, bhi) = enc[a], enc[b]
    rep.add("geometry.J4.length", PROP_BESSEL, SEC_RADIAL,
            "the radial interval is shorter than pi", b - a < PI_LO,
            value=show(b - a), bound=show(PI_LO))
    same = (alo > 0 and blo > 0) or (ahi < 0 and bhi < 0)
    rep.add("geometry.J4.sign", PROP_BESSEL, SEC_RADIAL,
            "J_4 has the same sign at both end points, so no zero in between", same)
    rep.add("geometry.J4.concave", PROP_BESSEL, SEC_RADIAL,
            "1 - 63/(4 r^2) > 0 on the interval, so sqrt(r)|J_4| is concave",
            1 - Q(63, 4) / a ** 2 > 0, value=show(1 - Q(63, 4) / a ** 2))
    # |J_4(r)| >= min( (a/b)|J_4(a)|, |J_4(b)| ) on [a, b]
    lower = min(min(abs(alo), abs(ahi)) * a / b, min(abs(blo), abs(bhi)))
    rep.add("geometry.J4.lower", PROP_BESSEL, SEC_RADIAL,
            "|J_4| > 0.008 on the interval", same and lower > Q("0.008"),
            value=f"{float(lower):.8f}", bound="0.008")
    lo_m3 = 2 * PI_LO / 12 * 30 ** 4 * Q("0.008")
    rep.add("geometry.m3", PROP_BESSEL, SEC_RADIAL, "(2 pi/12) 30^4 (0.008) > 3000, and b > 30",
            lo_m3 > 3000 and a > 30, value=show(lo_m3), bound="3000")


def radial_checks(rep: Report):
    # |Q(w)| lies between p_0 -+ sum_{j>=1} |p_j|/(10j+1), up to eta_p
    p0_lo, p0_hi = Q("31.967"), Q("31.968")
    tail, eta_p = Q("1.443"), data.ETA_P
    a, b = RADII
    rep.add("geometry.radii", PROP_RADII, SEC_RADIAL,
            "p_0 -+ (sum |p_j|/(10j+1) + eta_p) lies in (30.52, 33.42)",
            p0_lo - tail - eta_p > a and p0_hi + tail + eta_p < b,
            value=f"({show(p0_lo - tail - eta_p)}, {show(p0_hi + tail + eta_p)})",
            bound=f"({show(a)}, {show(b)})")
    rep.add("geometry.star", PROP_RADII, SEC_RADIAL,
            "Re(w P'/P) >= 1 - 20.755/30.52 > 0 on the unit circle",
            1 - Q("20.755") / a > 0, value=show(1 - Q("20.755") / a))
    if not data.available():
        rep.pending("geometry.data", PROP_RADII, SEC_RADIAL,
                    "bounds on the centre coefficients", "data/tenfold_map.hex")
        return
    p = data.tenfold_coefficients()
    s1 = sum(abs(v) / (10 * j + 1) for j, v in enumerate(p) if j)
    s0 = sum(abs(v) for v in p[1:])
    rep.add("geometry.data.p0", PROP_RADII, SEC_RADIAL, "31.967 < p_0 < 31.968",
            p0_lo < p[0] < p0_hi, value=show(p[0], 16))
    rep.add("geometry.data.weighted", PROP_RADII, SEC_RADIAL,
            "sum_{j>=1} |p_j|/(10j+1) < 1.443", s1 < tail, value=show(s1, 16), bound="1.443")
    rep.add("geometry.data.l1", PROP_RADII, SEC_RADIAL,
            "sum_{j>=1} |p_j| + eta_p < 20.755", s0 < Q("20.754") and s0 + eta_p < Q("20.755"),
            value=show(s0, 16), bound="20.754")


def nonconvexity_checks(rep: Report):
    ok5 = SQRT5_LO ** 2 < 5 < SQRT5_HI ** 2
    sin_lo = (SQRT5_LO - 1) / 4                 # sin(pi/10) = (sqrt5 - 1)/4
    cos_sq_lo = (5 + SQRT5_LO) / 8              # cos^2(pi/10) = (5 + sqrt5)/8
    cos_lo = Q("0.951")
    ok_cos = cos_lo ** 2 < cos_sq_lo
    r_plus, r_minus = Q("33.4"), Q("31.03")     # r_+ > 33.4, r_- < 31.03
    # det = 2 r_+ sin(pi/10) (r_- - r_+ cos(pi/10)): the first factor is at
    # least 2 (33.4) sin_lo > 0 and the last at most `last` < 0
    last = r_minus - r_plus * cos_lo
    det_hi = 2 * r_plus * sin_lo * last
    rep.add("geometry.nonconvex.det", PROP_NONCONVEX, SEC_GEOM,
            "2 r_+ sin(pi/10) (r_- - r_+ cos(pi/10)) < -14 for r_+ > 33.4, r_- < 31.03",
            ok5 and ok_cos and last < 0 and det_hi < -14, value=show(det_hi), bound="-14")
    if not data.available():
        rep.pending("geometry.rays", PROP_NONCONVEX, SEC_GEOM,
                    "r_+ > 33.4 and r_- < 31.03", "data/tenfold_map.hex")
        return
    p = data.tenfold_coefficients()
    # P(w) = w sum_j p_j w^(10j)/(10j+1); the symmetry rays are w = 1 and
    # w = exp(i pi/10), where w^(10j) = 1 and (-1)^j
    plus = sum(v / (10 * j + 1) for j, v in enumerate(p))
    minus = sum((-1) ** j * v / (10 * j + 1) for j, v in enumerate(p))
    rep.add("geometry.rays.plus", PROP_NONCONVEX, SEC_GEOM, "r_+ = |P(1)| > 33.4",
            all(v > 0 for v in p) and plus - data.ETA_P > r_plus,
            value=show(plus - data.ETA_P, 16), bound="33.4")
    rep.add("geometry.rays.minus", PROP_NONCONVEX, SEC_GEOM, "r_- = |P(exp(i pi/10))| < 31.03",
            abs(minus) + data.ETA_P < r_minus, value=show(abs(minus) + data.ETA_P, 16),
            bound="31.03")


def run() -> Report:
    rep = Report()
    j4_checks(rep)
    radial_checks(rep)
    nonconvexity_checks(rep)
    return rep


if __name__ == "__main__":
    r = run()
    print(r.text())
    raise SystemExit(0 if r.ok else 1)
