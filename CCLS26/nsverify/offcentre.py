"""Continuation of the tenfold domain near the critical
circles for sigma >= 1e22, that is, k <= 1e-11.

Supplement, the section on effective bounds near the critical circles (the
current labels of the statements and sections are in lib/labels.py):
  bounds on the reference map and field          reference()
  the right inverse of the linearised operator   inverse()
  the nonlinear equations and the geometry       nonlinear(), geometry()
  the remainder of the cubic moment              moment()

The supplement derives each estimate analytically and leaves a list of
scalar inequalities between explicit constants.  This module verifies those
inequalities: in exact rational arithmetic, except for three sums involving
logarithms or square roots, which are enclosed in ball arithmetic.

Quoted without verification: the spectral gap 0.000079 (verified in
spectrum.py), and from Colbrook-Stepaniants the constants eta_p, W and
the distance 1e-6 between the exact solution and the numerical centre.
"""
from __future__ import annotations

from fractions import Fraction as Q

from flint import arb, fmpq, ctx

from lib import data
from lib.report import Report, show
from lib.labels import statement, section

PROP = statement("offcentre")
RHO = Q("1.0001")                 # angular weight of the norm ||.||_Y
ETA_P = data.ETA_P                # error of the centre polynomial, weight 1.05 per ten modes
W_CENTRE = Q("31.591")            # ||1 + K g||_1.05 at the centre (Colbrook-Stepaniants)
X_ERR = Q("1e-6")                 # ||x_* - x_centre||_X (Colbrook-Stepaniants, Theorem 3.2)
GAP = Q("0.000079")               # the spectral gap, see spectrum.py
PI_LO, PI_HI = Q("3.1415"), Q("3.1416")
SQRT2_LO, SQRT2_HI = Q("1.4142"), Q("1.4143")

# constants of the supplement
L = Q(34)
SIGMA = Q(10) ** 22
K0 = Q(1, 10 ** 11)
EPS = Q("2e-10")
P0, U0, M_INV = Q(53), Q(32), Q("0.04431")      # ||p||, ||1+W_0||, ||1/p||
TP, PY = Q(354), Q("33.5")                      # ||Tp||, ||P||
G0, G0_STRONG = Q(89000), Q(95000)              # ||g_0|| at the two weights
CP, CW, CG = Q(590000), Q(240000), Q("2.7e9")   # bounds for the inverse
R_BALL = Q("3e-15")
S0 = Q("0.075")
ETA_MAX = Q("1e-3")
T_D = L ** 2 / SIGMA
R_MIN, R_MAX, P_MAX, C_STAR = Q(30), Q(34), Q(53), Q(8)


def A(x: Q):
    return arb(fmpq(x.numerator, x.denominator))


def series_inverse(p: list, degree: int) -> list:
    """Taylor coefficients c_0..c_degree of 1/sum_j p_j w^j (exact)."""
    c = [1 / p[0]]
    for n in range(1, degree + 1):
        s = sum(p[k] * c[n - k] for k in range(1, min(n, len(p) - 1) + 1))
        c.append(-s / p[0])
    return c


def poly_mul(a: list, b: list) -> list:
    out = [Q(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


def norm_Y(c: list) -> Q:
    """||sum_j c_j zeta^(10j)||_Y."""
    return sum(abs(v) * RHO ** (10 * j) for j, v in enumerate(c))


def norm_TY(c: list) -> Q:
    """||T sum_j c_j zeta^(10j)||_Y, T = zeta d/dzeta."""
    return sum(10 * j * abs(v) * RHO ** (10 * j) for j, v in enumerate(c))


def reference(rep: Report, p: list):
    sec = section("reference")
    v = Q("1.002") / Q("1.05")
    d_err = ETA_P * 10 * v / (1 - v) ** 2          # ||T(p_* - p_centre)||_Y
    rep.add("offcentre.ref.weight", PROP, sec, "rho^10 < 1.002 < 1.05", RHO ** 10 < Q("1.002"),
            value=show(RHO ** 10, 10), bound="1.002")
    nY = norm_Y(p) + ETA_P
    rep.add("offcentre.ref.p", PROP, sec, "||p||_Y < 53", nY < P0, value=show(nY, 10), bound="53")
    nT = norm_TY(p) + d_err
    rep.add("offcentre.ref.Tp", PROP, sec, "||Tp||_Y < 354", nT < TP, value=show(nT, 10), bound="354")
    nP = sum(c * RHO ** (10 * j + 1) / (10 * j + 1) for j, c in enumerate(p)) + ETA_P * RHO
    rep.add("offcentre.ref.P", PROP, sec, "||P||_Y < 33.5", nP < PY, value=show(nP, 10), bound="33.5")
    rep.add("offcentre.ref.re", PROP, sec, "p(0) > 31.9 and Re p >= 2 p(0) - ||p||_Y > 10",
            p[0] - ETA_P > Q("31.9") and 2 * Q("31.9") - P0 > 10,
            value=show(2 * Q("31.9") - P0), bound="10")
    w = W_CENTRE + X_ERR / 8
    rep.add("offcentre.ref.field", PROP, sec, "||1 + W_0||_Y < 31.592 < 32",
            w < Q("31.592") < U0, value=show(w, 10), bound="31.592")
    rep.add("offcentre.ref.g0", PROP, sec,
            "||g_0||_Y <= 53^2 (31.592) < 89000, and < 95000 at the weight 1.05",
            P0 ** 2 * Q("31.592") < G0 and Q("54.539") ** 2 * Q("31.592") < G0_STRONG,
            value=f"{show(P0 ** 2 * Q('31.592'), 8)}, {show(Q('54.539') ** 2 * Q('31.592'), 8)}",
            bound="89000, 95000")
    return d_err


def inverse(rep: Report, p: list, d_err: Q):
    sec = section("linear")
    c = series_inverse(p, 20)
    resid = poly_mul(p, c)
    resid[0] -= 1                                   # p c - 1, degrees 21..50
    nc, nTc = norm_Y(c), norm_TY(c)
    e1 = norm_Y(resid) + ETA_P * nc
    rep.add("offcentre.inv.pc", PROP, sec, "||1 - p c||_Y < 1e-9 (c: Taylor polynomial of 1/p, degree 20)",
            all(x == 0 for x in resid[:21]) and e1 < Q("1e-9"), value=show(e1, 6), bound="1e-9")
    e2 = norm_TY(resid) + d_err * nc + ETA_P * nTc
    rep.add("offcentre.inv.Tpc", PROP, sec, "||T(1 - p c)||_Y < 4e-6", e2 < Q("4e-6"),
            value=show(e2, 6), bound="4e-6")
    q1 = Q("1e-9")
    inv = nc / (1 - q1)
    rep.add("offcentre.inv.1/p", PROP, sec, "||1/p||_Y < 0.04431", inv < M_INV,
            value=show(inv, 10), bound="0.04431")
    Tinv = nTc / (1 - q1) + nc * Q("4e-6") / (1 - q1) ** 2
    T_INV = Q("0.156")
    rep.add("offcentre.inv.T(1/p)", PROP, sec, "||T(1/p)||_Y < 0.156", Tinv < T_INV,
            value=show(Tinv, 10), bound="0.156")
    # the complementary Dirichlet solution
    rep.add("offcentre.inv.ell", PROP, sec, "|l| < 0.002, from 2 (0.04431)^2 < (0.002 * 31.9)^2",
            2 * M_INV ** 2 < (Q("0.002") * Q("31.9")) ** 2)
    rep.add("offcentre.inv.z", PROP, sec, "||z||_2 <= 0.04431/0.000079 < 561",
            M_INV / GAP < 561, value=show(M_INV / GAP, 8), bound="561")
    rep.add("offcentre.inv.grad", PROP, sec, "561^2 + 0.04431 * 561 < 562^2",
            561 ** 2 + M_INV * 561 < 562 ** 2)
    H2 = Q(30000)
    rep.add("offcentre.inv.H2", PROP, sec, "||H||_2 <= 53 (0.04431 + 561) < 30000",
            P0 * (M_INV + 561) < H2, value=show(P0 * (M_INV + 561), 8), bound="30000")
    BF = Q(20000)
    bf = 1 + Q("0.002") * 2 * P0 * RHO * G0 / 2
    rep.add("offcentre.inv.bf", PROP, sec, "||b_f||_Y <= 1 + 0.002 * 53 * rho * 89000 < 20000",
            bf < BF, value=show(bf, 8), bound="20000")
    old = ctx.prec
    ctx.prec = 128
    try:
        rho = A(RHO)
        low = (arb(200).log() / 2
               + sum((rho ** (2 * n) / (2 * n) for n in range(1, 250)), arb(0))).sqrt()
        ok_low = bool(low < A(Q("2.47")))
        trace = (arb(1) / 4
                 + sum((rho ** (2 * n) / (2 * (n + 1)) for n in range(1, 1000)), arb(0))).sqrt()
        nz = trace * A(H2) + A(Q("4.52e6")) / 1002
        ok_nz = bool(nz < 70000)
        green = (arb(1) / 16 + sum((rho ** (2 * n) / 4 * (arb(1) / (2 * n - 2) + arb(1) / (2 * n + 2))
                                    for n in range(10, 400, 10)), arb(0))).sqrt()
        ok_green = bool(green < A(Q("0.44")))
        vals = (low.str(8), nz.str(8), green.str(8))
    finally:
        ctx.prec = old
    rep.add("offcentre.inv.lowmodes", PROP, sec,
            "(log(200)/2 + sum_{n<250} rho^(2n)/(2n))^(1/2) < 2.47", ok_low,
            value=vals[0], bound="2.47")
    ZY = Q(1600)
    z = (Q("2.47") * 562 + H2 / 400 + BF / 250 ** 2) / (1 - P0 ** 2 / 250 ** 2)
    rep.add("offcentre.inv.Z", PROP, sec,
            "||Z||_Y <= (2.47 * 562 + 30000/400 + 20000/250^2)/(1 - 53^2/250^2) < 1600",
            z < ZY, value=show(z, 8), bound="1600")
    HY = Q("4.52e6")
    rep.add("offcentre.inv.HY", PROP, sec, "||H||_Y <= 20000 + 53^2 * 1600 < 4.52e6",
            BF + P0 ** 2 * ZY < HY, value=show(BF + P0 ** 2 * ZY, 8), bound="4.52e6")
    NZ = Q(70000)
    rep.add("offcentre.inv.NZ", PROP, sec,
            "||N_Z||_Y <= (1/4 + sum_{n<1000} rho^(2n)/(2(n+1)))^(1/2) 30000 + 4.52e6/1002 < 70000",
            ok_nz, value=vals[1], bound="70000")
    a_n, Ta_n = Q(138), Q(9900)
    rep.add("offcentre.inv.a", PROP, sec, "||a||_Y <= 70000 (0.04431)^2 < 138",
            NZ * M_INV ** 2 < a_n, value=show(NZ * M_INV ** 2, 8), bound="138")
    ta = HY * M_INV ** 2 + NZ * 2 * T_INV * M_INV
    rep.add("offcentre.inv.Ta", PROP, sec,
            "||Ta||_Y <= 4.52e6 (0.04431)^2 + 70000 * 2 (0.156)(0.04431) < 9900",
            ta < Ta_n, value=show(ta, 8), bound="9900")
    pd = (P0 + TP) * a_n + P0 * Ta_n
    rep.add("offcentre.inv.pdot", PROP, sec, "||p'||_Y <= (53 + 354) 138 + 53 * 9900 < 590000",
            pd < CP, value=show(pd, 8), bound="590000")
    rep.add("offcentre.inv.green", PROP, sec,
            "(1/16 + sum_{n=10,20,..,390} rho^(2n)/4 (1/(2n-2) + 1/(2n+2)))^(1/2) < 0.44",
            ok_green, value=vals[2], bound="0.44")
    wd = Q("0.44") * P0 * R_MAX + G0_STRONG * (RHO ** 10 / Q("1.05")) ** 40 / 398
    WD = Q(850)
    rep.add("offcentre.inv.dW", PROP, sec,
            "||zeta d_zeta W_0||_Y <= 0.44 * 53 * 34 + 95000 (rho^10/1.05)^40/398 < 850",
            wd < WD, value=show(wd, 8), bound="850")
    kg = ZY + 2 * a_n * WD
    rep.add("offcentre.inv.Kg", PROP, sec, "||K g'||_Y <= 1600 + 2 * 138 * 850 < 240000",
            kg < CW, value=show(kg, 8), bound="240000")
    gd = HY + P0 ** 2 * 2 * a_n * WD + 2 * P0 * CP * Q("31.592")
    rep.add("offcentre.inv.gdot", PROP, sec,
            "||g'||_Y <= 4.52e6 + 53^2 * 2 * 138 * 850 + 2 * 53 * 590000 * 31.592 < 2.7e9",
            gd < CG, value=show(gd, 8), bound="2.7e9")


def nonlinear(rep: Report):
    sec = section("nonlinear")
    rep.add("offcentre.nl.TD", PROP, sec, "T_D = L^2/Sigma = (k_0 L)^2 < 1e-14",
            T_D == (K0 * L) ** 2 and T_D < Q("1e-14"), value=show(T_D), bound="1e-14")
    d2 = 2 * R_BALL
    x = (PY + RHO * CP * d2) / L
    rep.add("offcentre.nl.xy", PROP, sec, "||x||_Y, ||y||_Y <= (33.5 + rho C_p 2r)/L < 1",
            x < 1, value=show(x, 10), bound="1")
    rep.add("offcentre.nl.z", PROP, sec, "||z||_Y <= 2 S_0 + ||x||_Y <= 1.15",
            2 * S0 + x <= Q("1.15"), value=show(2 * S0 + x, 10), bound="1.15")
    e = ETA_MAX
    rep.add("offcentre.nl.Q", PROP, sec, "||Q - 1||_Y <= 2 (1.15)|eta| + (1.15^2 + 1) eta^2 <= 2.31 |eta|",
            2 * Q("1.15") + (Q("1.15") ** 2 + 1) * e <= Q("2.31"))
    xi_dev = 1 / (2 - Q("2.31") * e - Q("1.15") * e)
    rep.add("offcentre.nl.xi", PROP, sec, "||xi - z||_Y <= 0.51 |eta| and ||xi||_Y <= 1.16",
            xi_dev < Q("0.51") and Q("1.15") + Q("0.51") * e <= Q("1.16"),
            value=show(xi_dev, 8), bound="0.51")
    kap = Q("1.16") ** 2 * Q("1.00116") / (2 * Q("0.99884"))
    rep.add("offcentre.nl.F", PROP, sec,
            "||F - 1||_Y < 0.676 |t| on ||l||_Y <= 1.16 (norm of the integral operator, "
            "Neumann series)",
            Q("1.16") * e <= Q("0.00116") and kap / (1 - kap * T_D) < Q("0.676"),
            value=show(kap / (1 - kap * T_D), 8), bound="0.676")
    s2 = 2 * S0
    fs = s2 ** 2 * (1 + s2 * e) / (2 * (1 - s2 * e)) / (1 - kap * T_D)
    rep.add("offcentre.nl.Fs", PROP, sec, "|F(s) - 1| < 0.012 |t| for |s| <= 0.15",
            fs < Q("0.012"), value=show(fs, 8), bound="0.012")
    g = (Q("0.676") + Q("0.012")) / (1 - Q("0.012") * T_D)
    g1 = g + (1 + g * T_D) / L ** 2
    rep.add("offcentre.nl.G", PROP, sec, "||(1 - t/L^2) G - 1||_Y <= 0.8 |t|",
            g1 < Q("0.8"), value=show(g1, 8), bound="0.8")
    # D_1 + z = z - xi (1 + eta z) I / (Q F(s)),  I = int_0^1 (1 + eta v xi) F(v xi) dv
    ok_int = Q("1.16") / 2 * (1 + Q("0.676") * T_D) <= Q("1.16") and Q("0.676") <= Q("0.68")
    num_e = Q("1.15") + Q("1.16") + Q("2.31") + (Q("1.15") * Q("1.16")) * e + Q("1.15") * Q("0.68") * T_D
    num_t = Q("0.68") + Q("0.012")
    den = (1 - Q("2.31") * e) * (1 - Q("0.012") * T_D)
    ce = Q("1.16") * num_e / den + Q("0.51")
    ct = Q("1.16") * num_t / den
    rep.add("offcentre.nl.D1", PROP, sec, "||D_1 + z||_Y <= 20 (|eta| + |t|)",
            ok_int and ce < 20 and ct < 20, value=f"{show(ce, 6)} |eta| + {show(ct, 6)} |t|",
            bound="20")

    def J(d):
        return d ** 2 * ((2 * P0 + CP * d) * CP * CW + CP ** 2 * U0)

    n1 = J(d2) + Q("0.8") * (P0 + CP * d2) ** 2 * T_D
    rep.add("offcentre.nl.N1", PROP, sec, "||N_1 - f||_Y <= J(2r) + 0.8 (P_0 + 2 C_p r)^2 T_D < 0.55 r",
            n1 < Q("0.55") * R_BALL, value=show(n1 / R_BALL, 8) + " r", bound="0.55 r")
    mq = M_INV * CP * d2
    dq = 2 * mq + mq ** 2
    Ed = SQRT2_HI * dq + (1 + dq) * CW * d2
    n2 = ((Q("1.415") + Ed) * 20 * (e + T_D) + Q("1.15") * Ed + Q("1.415") * CP * d2 / L)
    rep.add("offcentre.nl.N2", PROP, sec, "|N_2 - s| < 0.4 S_0 at d = 2r",
            SQRT2_HI <= Q("1.415") and n2 < Q("0.4") * S0, value=show(n2, 8),
            bound=show(Q("0.4") * S0))
    jr = J(R_BALL) / R_BALL
    d_star = Q("0.8") * (P0 + CP * R_BALL) ** 2 * T_D / (1 - jr)
    rep.add("offcentre.nl.dstar", PROP, sec,
            "d_* = 0.8 (P_0 + C_p r)^2 T_D/(1 - J(r)/r) <= r and C_p d_* < epsilon",
            0 < jr < 1 and d_star <= R_BALL and CP * d_star < EPS,
            value=f"d_* = {show(d_star, 6)}, C_p d_* = {show(CP * d_star, 6)}", bound="2e-10")
    ell = 16 / SQRT2_LO * (M_INV * CG * d_star + M_INV ** 2 * CP * d_star * G0)
    rep.add("offcentre.nl.ell", PROP, sec,
            "(16/sqrt 2)(m C_g d_* + m^2 C_p d_* ||g_0||_Y) < 0.01, so the scalar l vanishes",
            ell < Q("0.01"), value=show(ell, 6), bound="0.01")
    rep.add("offcentre.placement", statement("offcentre.placement"), sec,
            "|delta|/(kL) <= S_0 = 0.075 and ||P_b - P|| <= C_p d_* < epsilon = 2e-10",
            CP * d_star < EPS and S0 == Q("0.075"))
    return d_star


def geometry(rep: Report):
    sec, prop = section("nonlinear"), statement("offcentre.geometry")
    rep.add("offcentre.geo.univalent", prop, sec, "Re b >= Re p - epsilon > 0", 10 - EPS > 0)
    # C(theta) = P(e^{i theta}): |C'| = |p| in (10, 53), |C''| <= ||p||_Y + ||Tp||_Y
    c1_lo, c1_hi, c2 = Q(10), P0, P0 + TP
    win = Q("1e-5")
    slope = -c1_lo ** 2 + (EPS + c1_hi * win) * c2
    zero = Q("0.54")
    rep.add("offcentre.geo.graph", prop, sec,
            "normal graph: ||C''|| < 407; -10^2 + (epsilon + 53e-5) 407 < -99; "
            "53 epsilon/99 < 0.54 epsilon <= 1e-5",
            c2 == 407 and slope < -99 and c1_hi / 99 < zero and zero * EPS <= win,
            value=show(slope, 8), bound="-99")
    pos = c1_lo ** 2 - c1_hi * EPS - c1_hi * c2 * zero * EPS
    rep.add("offcentre.geo.graph.sign", prop, sec,
            "C_b'(theta) . C'(phi) > 10^2 - 53 epsilon - 53 * 407 * 0.54 epsilon > 0",
            pos > 0, value=show(pos, 12))
    det = 8 * 34 * EPS + 4 * EPS ** 2
    rep.add("offcentre.geo.nonconvex", prop, sec,
            "the determinant changes by at most 8 (34) epsilon + 4 epsilon^2 < 6e-8 < 14",
            det < Q("6e-8") < 14, value=show(det, 6), bound="6e-8")
    rep.add("offcentre.geo.disk", prop, sec, "||P_b|| <= ||P||_Y + epsilon < 34",
            PY + EPS < R_MAX, value=show(PY + EPS, 12), bound="34")
    gap_sq = Q("33.4") ** 2 - Q("31.03") ** 2
    c_norm = 2 * 2 * R_MAX                      # |c| = 2 |A x_c| <= 2 * 2 * 34
    poly = 2 * (2 * R_MAX) + c_norm             # modulus on the original orbits, per epsilon
    rep.add("offcentre.geo.ellipse", prop, sec,
            "r_+^2 - r_-^2 > 150, |c| <= 136, and 2 (2*68 + 136) epsilon = 544 epsilon < 150",
            gap_sq > 150 and c_norm == 136 and poly == 272 and 2 * poly * EPS < 150,
            value=show(gap_sq, 8), bound="150")
    reach = R_MAX * K0 + S0 * K0 * L
    rep.add("offcentre.geo.disjoint", prop, sec,
            "the domains lie within 34 k + |delta| < 37 k of a_n e, and 2 * 37 k < pi",
            reach < 37 * K0 and 2 * 37 * K0 < PI_LO, value=show(reach / K0, 6) + " k",
            bound="37 k")


def moment(rep: Report):
    sec, prop = section("moment"), statement("offcentre.moment")
    e = ETA_MAX
    zmax = 1 + Q("1.01")
    qdev = 2 * zmax * e + (zmax ** 2 + Q("1.01") ** 2) * e ** 2
    xi = (2 * zmax + e * (zmax ** 2 + Q("1.01") ** 2)) / (2 - qdev)
    rep.add("offcentre.mom.xi", prop, sec, "|sqrt Q - 1| < 0.01 and |xi| < 2.1 for |x|, |y| <= 1.01, |s| <= 1",
            qdev < Q("0.01") and xi < Q("2.1"), value=show(xi, 8), bound="2.1")
    # derivatives of xi = (2z + eta (z^2 + y^2))/(1 + sqrt Q)
    N = 2 * zmax + e * (zmax ** 2 + Q("1.01") ** 2)
    common = (1 - qdev) * (2 - qdev) ** 2
    dxi = ((2 + 2 * e * zmax) / (2 - qdev) + N * e * (1 + e * zmax) / common
           + 2 * e * Q("1.01") / (2 - qdev) + N * e ** 2 * Q("1.01") / common)
    rep.add("offcentre.mom.dxi", prop, sec, "|d xi/dx| + |d xi/dy| < 1.02",
            dxi < Q("1.02"), value=show(dxi, 8), bound="1.02")
    kn = Q(9, 2) * (1 + 3 * e) / (1 - 3 * e)
    rep.add("offcentre.mom.K", prop, sec, "norm of the integral operator on |l| <= 3 is below 4.6",
            kn < Q("4.6"), value=show(kn, 8), bound="4.6")
    f2 = Q("4.6") ** 2 / (1 - Q("4.6") * T_D)
    f1 = Q(1, 2) * (1 + 3 * e) / (1 - 3 * e)
    rep.add("offcentre.mom.F", prop, sec, "|F - 1 - t F_1| < 22 |t|^2 and |F_1(l)| <= 0.504 |l|^2",
            f2 < 22 and f1 <= Q("0.504"), value=f"{show(f2, 8)}, {show(f1, 8)}", bound="22, 0.504")
    # U = (F(xi)/F(s) - 1)/t
    u0 = Q("0.504") * (Q("2.1") ** 2 + 1)
    fs_lo = 1 - (Q("0.504") + 22 * T_D) * T_D
    u = (u0 + 2 * 22 * T_D) / fs_lo
    du = (2 * 22 + Q("0.504") * u0 + 22 * T_D * (u0 + 1)) / fs_lo
    grad = Q("1.02") * Q("2.1") * (1 + Q("2.1") * e) / (1 - Q("2.1") * e) \
        * (1 + (Q("0.504") * Q("2.1") ** 2 + 22 * T_D) * T_D) / fs_lo
    rep.add("offcentre.mom.U", prop, sec,
            "|U| <= 6, |dU/dx| + |dU/dy| <= 4, |U - U(t = 0)| <= 60 |t|",
            u <= 6 and grad <= 4 and du <= 60,
            value=f"{show(u, 6)}, {show(grad, 6)}, {show(du, 6)}", bound="6, 4, 60")
    cent = ((P_MAX + 1) ** 2 + R_MAX * (2 * P_MAX + 1)) / (R_MIN ** 2 - (2 * P_MAX + 1) * EPS)
    rep.add("offcentre.mom.centroid", prop, sec,
            "((p_max+1)^2 + r_max (2 p_max + 1))/(r_min^2 - (2 p_max + 1) epsilon) < c_* = 8",
            cent < C_STAR, value=show(cent, 8), bound="8")
    CD = 48 * PI_HI * (1 + C_STAR) * (P_MAX + 1) + 4 * PI_HI * R_MAX ** 2 * C_STAR / L
    rep.add("offcentre.mom.CD", prop, sec, "C_D < 8e4", CD < Q("8e4"), value=show(CD, 8), bound="8e4")
    Jn = 7
    tail = (PI_HI * R_MAX ** 2 / (2 * Jn) * e ** (Jn - 2) / (1 - e) ** Jn / (1 - e / (1 - e)))
    rep.add("offcentre.mom.tail", prop, sec, "angular orders beyond three contribute less than 1e-9",
            tail < Q("1e-9"), value=show(tail, 6), bound="1e-9")
    shift = e * ((1 - e) ** -3 - 1)
    rep.add("offcentre.mom.shift", prop, sec, "|eta ((1 + eta s)^-3 - 1)| <= 4e-6 for |eta| < 1e-3, |s| <= 1",
            shift <= Q("4e-6"), value=show(shift, 6), bound="4e-6")
    rad = Q("9e-4")
    rep.add("offcentre.mom.circle", prop, sec,
            "the physical interval 0 <= eta <= sqrt(t)/a_1 < 1e-7 and circles of radius 9e-4 "
            "stay in |eta| < 1e-3 (a_1 > 3.8)",
            K0 * L / Q("3.8") < Q("1e-7") and rad + Q("1e-7") < e)
    lead = 2 * PI_LO / 12 * R_MIN ** 4 * Q("0.008") / L ** 3        # lower bound for |m_3|/L^3
    rep.add("offcentre.mom.lead", prop, sec, "|m_3|/L^3 > (2 pi/12) r_min^4 (0.008)/L^3 > 0.086",
            lead > Q("0.086"), value=show(lead, 8), bound="0.086")
    fixed = (Q("8e4") * EPS + 60 * PI_HI * R_MAX ** 2 * T_D + Q("1e-9")) / rad
    rel = Q("4e-6") / rad
    # need fixed + rel X < X for every X >= 0.086
    rep.add("offcentre.mom.monotone", prop, sec,
            "(C_D epsilon + 60 pi r_max^2 |t| + 1e-9 + 4e-6 X)/(9e-4) < X for X = |m_3|/L^3 > 0.086",
            rel < 1 and fixed < (1 - rel) * Q("0.086"),
            value=show(fixed / (1 - rel), 8), bound="0.086")


def run() -> Report:
    rep = Report()
    if not data.available():
        rep.pending("offcentre", PROP, section("offcentre"), "all checks", "data/tenfold_map.hex")
        return rep
    p = data.tenfold_coefficients()
    d_err = reference(rep, p)
    inverse(rep, p, d_err)
    nonlinear(rep)
    geometry(rep)
    moment(rep)
    return rep


if __name__ == "__main__":
    r = run()
    print(r.text())
    raise SystemExit(0 if r.ok else 1)
