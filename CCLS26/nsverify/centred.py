"""Centred continuation of the tenfold domain, sigma >= 1e12.

Supplement: the section on the centred continuation (the current labels of
the statements and sections are in lib/labels.py).  In the weighted coefficient spaces of
Colbrook-Stepaniants the fixed-point map T_0 = Id - A F_0 is shown to map a
ball of radius r about the numerical centre into itself with a margin, and
the perturbation T_t - T_0 is smaller than this margin for 0 <= t <= 1e-12.

The constants in QUOTED are taken from Colbrook-Stepaniants (Proposition 3.1,
Theorem 3.2, Table 2, and the estimates (50)-(58)); everything else is
verified here in exact rational arithmetic.
"""
from __future__ import annotations

from fractions import Fraction as Q

from lib import data
from lib.report import Report, show
from lib.labels import statement, section

SEC, PROP = section("centred"), statement("centred")

QUOTED = dict(
    normA=Q(1135),          # ||A|| < 1135
    Y=Q("1.59e-10"),        # ||T_0(x) - x||_X at the centre
    P=Q("54.538"),          # ||p||_rho at the centre
    W=Q("31.591"),          # ||1 + K g||_rho at the centre
    Zg=Q("0.169"),          # field columns of DT_0 at the centre
    Zp=Q("0.621"),          # shape columns of DT_0 at the centre
)
B_LO, B_HI = Q("31.967"), Q("31.968")   # b = p_0 at the centre
R = Q("0.00155")                        # radius of the enlarged ball
T_MAX = Q(1, 10 ** 12)
L, J, G = Q("242.05"), Q("8.772"), Q("0.035")


def contraction_at_zero(rep: Report):
    c = QUOTED
    rep.add("centred.L", PROP, SEC, "1135 P/(8b) < L = 242.05",
            c["normA"] * c["P"] / (8 * B_LO) < L,
            value=show(c["normA"] * c["P"] / (8 * B_LO), 10), bound="242.05")
    rep.add("centred.J", PROP, SEC, "1135 W/(4b^2) < J = 8.772",
            c["normA"] * c["W"] / (4 * B_LO ** 2) < J,
            value=show(c["normA"] * c["W"] / (4 * B_LO ** 2), 10), bound="8.772")
    rep.add("centred.G", PROP, SEC, "1135/(32b^2) < G = 0.035",
            c["normA"] / (32 * B_LO ** 2) < G,
            value=show(c["normA"] / (32 * B_LO ** 2), 10), bound="0.035")
    field = c["Zg"] + L * R + G * R ** 2
    rep.add("centred.columns", PROP, SEC, "Z_g + L r + G r^2 < Z_p, and 2J < L",
            field < c["Zp"] and 2 * J < L, value=show(field, 10), bound=show(c["Zp"]))
    margin = R - (c["Y"] + c["Zp"] * R + J * R ** 2)
    rep.add("centred.margin", PROP, SEC, "r - (Y + Z_p r + J r^2) > 5.6637e-4",
            margin > Q("5.6637e-4"), value=show(margin, 10), bound="5.6637e-4")
    lip0 = max(field, c["Zp"] + L * R + 2 * G * R ** 2)
    rep.add("centred.lipschitz0", PROP, SEC,
            "max{Z_g + L r + G r^2, Z_p + L r + 2G r^2} < 0.996179",
            lip0 < Q("0.996179"), value=show(lip0, 10), bound="0.996179")
    return margin


def perturbation(rep: Report, margin: Q):
    c = QUOTED
    t = T_MAX
    M = Q("54.539")
    rep.add("centred.M", PROP, SEC, "||p||_rho <= P + r/(2b) < M = 54.539 on the ball",
            c["P"] + R / (2 * B_LO) < M, value=show(c["P"] + R / (2 * B_LO), 10), bound="54.539")
    q_dev = (c["P"] - B_LO) / 11 + R / (2 * B_LO)
    rep.add("centred.Q", PROP, SEC, "||Q_p - b||_rho <= (P - b)/11 + r/(2b) < 2.052 and "
            "||Q_p||_rho < 34.020", q_dev < Q("2.052") and B_HI + Q("2.052") <= Q("34.020"),
            value=show(q_dev, 10), bound="2.052")
    h_dev = B_HI ** 2 / 2 + 2 * B_HI * Q("2.052") + Q("2.052") ** 2
    rep.add("centred.H", PROP, SEC, "||H||_rho < 1158 and ||H - c||_rho < 646.4",
            Q("34.020") ** 2 < 1158 and h_dev < Q("646.4"),
            value=f"{show(Q('34.020') ** 2, 10)}, {show(h_dev, 10)}", bound="1158, 646.4")
    rep.add("centred.d", PROP, SEC, "c = b^2/2 <= 511, so d_-(t) = 1 - 511t/4 <= d(t)",
            B_HI ** 2 / 2 <= 511, value=show(B_HI ** 2 / 2, 10), bound="511")
    z = 1158 * t / 4
    d_minus = 1 - 511 * t / 4
    E = (Q("646.4") * t / 4 + z ** 2 / (4 * (1 - z))) / d_minus
    pert = c["normA"] * M ** 2 * E
    rep.add("centred.perturbation", PROP, SEC,
            "1135 M^2 E(t) < 5.456e-4 at t = 1e-12, and this is below the margin",
            0 < z < 1 and d_minus > 0 and pert < Q("5.456e-4") and Q("5.456e-4") < margin,
            value=show(pert, 10), bound="5.456e-4")
    dpert = c["normA"] * (M * E / B_LO
                          + M ** 2 * t * Q("34.020") / (4 * B_LO * d_minus * (1 - z)))
    rep.add("centred.perturbation.deriv", PROP, SEC,
            "1135 (M E/b + M^2 t 34.020/(4 b d_- (1 - z_t))) < 1.22e-6 at t = 1e-12",
            dpert < Q("1.22e-6"), value=show(dpert, 10), bound="1.22e-6")
    rep.add("centred.contraction", PROP, SEC,
            "Lipschitz constant 0.996179 + 1.22e-6 < 0.996181 < 1",
            Q("0.996179") + Q("1.22e-6") < Q("0.996181") < 1)


def geometry(rep: Report):
    disp = R / (2 * B_LO)
    rep.add("centred.displacement", PROP, SEC, "||p - p_centre||_rho <= r/(2b) < 0.00002425",
            disp < Q("0.00002425"), value=show(disp, 10), bound="0.00002425")
    d = Q("0.00002425")
    ratio = (Q("20.754") + d) / (B_LO - d)
    rep.add("centred.univalence", PROP, SEC,
            "p_0 > 31, sum_{j>=1}|p_j|/p_0 < 0.65 and |p_1| > 12.15 on the ball",
            B_LO - d > 31 and ratio < Q("0.65") and Q("12.16") - d > Q("12.15"),
            value=show(ratio, 10), bound="0.65")
    if not data.available():
        rep.pending("centred.centre", PROP, SEC, "bounds on the centre coefficients",
                    "data/tenfold_map.hex")
        return
    p = data.tenfold_coefficients()
    tail = sum(abs(v) for v in p[1:])
    rep.add("centred.centre.p0", PROP, SEC, "31.967 < p_0 < 31.968", B_LO < p[0] < B_HI,
            value=show(p[0], 16))
    rep.add("centred.centre.tail", PROP, SEC, "sum_{j>=1} |p_j| < 20.754", tail < Q("20.754"),
            value=show(tail, 16), bound="20.754")
    rep.add("centred.centre.p1", PROP, SEC, "|p_1| > 12.16", abs(p[1]) > Q("12.16"),
            value=show(abs(p[1]), 16), bound="12.16")
    rho = Q("1.05")
    norm = sum(rho ** j * abs(v) for j, v in enumerate(p))
    rep.add("centred.centre.P", PROP, SEC,
            "the quoted bound P < 54.538 agrees with sum_j 1.05^j |p_j|",
            norm < QUOTED["P"], value=show(norm, 12), bound="54.538")


def run() -> Report:
    rep = Report()
    margin = contraction_at_zero(rep)
    perturbation(rep, margin)
    geometry(rep)
    return rep


if __name__ == "__main__":
    r = run()
    print(r.text())
    raise SystemExit(0 if r.ok else 1)
