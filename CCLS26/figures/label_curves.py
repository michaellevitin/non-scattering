"""Curve panels of the figures with labelled axes, typeset in the fonts
of the paper (EB Garamond with newtxmath), at their final size.  The axes pass
through the origin and end in arrowheads; every label is upright and stands
at the tip of its axis.

    python label_curves.py            # all five panels
    python label_curves.py planar     # or: axial, tenfold

Each panel is drawn at exactly the width at which the paper includes it
(\\linewidth = 15 cm), so that \\includegraphics does not rescale it and the
labels come out at 8 pt.  The pictures replace the unlabelled ones of the same
names written by make_figures.py:

    tenfold_offcentre_domain      tenfold domain, left panel       .36\\linewidth
    tenfold_offcentre_difference  tenfold domain, right panel      .54\\linewidth
    planar_m4_domain              planar branch m = 4, left panel  .36\\linewidth
    planar_m4_difference          planar branch m = 4, right panel .54\\linewidth
    quadrupole3d_difference       body of revolution, right panel  .5\\linewidth

(the numbers of the figures in the paper are listed in README.md).

Input: data/planar_m4.json, data/quadrupole3d.json and data/tenfold.csv, as
written by make_figures.py.  Nothing is recomputed here.

Needs numpy, scipy, matplotlib and a LaTeX installation with the packages
ebgaramond and newtxmath (the paper's own preamble); the text is set by
pdflatex through matplotlib's pgf backend.  With --notex the labels are set by
matplotlib instead (no LaTeX needed, fonts will not match).
"""
import json
import os
import sys

import numpy as np
import matplotlib

USE_TEX = "--notex" not in sys.argv
matplotlib.use("pgf" if USE_TEX else "pdf")
import matplotlib.pyplot as plt          # noqa: E402
from scipy.special import eval_legendre  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

LINEWIDTH_CM = 15.0          # \linewidth of the paper (A4, hmargin 3 cm)
FONT_PT = 8
BLUE = "#257DE0"             # colours and line widths of make_figures.py
FILL = "#E3EFFD"
GREY = "#8A8A8A"
AXIS = "#4D4D4D"
LW_CURVE, LW_REF, LW_AXIS = 1.4, 0.9, 0.5

plt.rcParams.update({
    "font.size": FONT_PT,
    "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "pdf.fonttype": 42,
})
if USE_TEX:
    plt.rcParams.update({
        "pgf.texsystem": "pdflatex", "pgf.rcfonts": False,
        "font.family": "serif",
        "pgf.preamble": "\n".join([
            r"\usepackage[T1]{fontenc}",
            r"\usepackage[lining]{ebgaramond}",
            r"\usepackage{amsmath}",
            r"\usepackage[ebgaramond]{newtxmath}"]),
    })
else:
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix"})

PI_TICKS = {
    2: ([0, np.pi/2, np.pi, 3*np.pi/2, 2*np.pi],
        [r"$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"]),
    1: ([0, np.pi/2, np.pi], [r"$0$", r"$\pi/2$", r"$\pi$"]),
}


def cm(x):
    return x/2.54


def arrow(ax, start, end):
    """Axis with an arrowhead, in data coordinates."""
    ax.annotate("", xy=end, xytext=start, zorder=2, annotation_clip=False,
                arrowprops=dict(arrowstyle="-|>,head_width=0.12,head_length=0.3",
                                color=AXIS, lw=LW_AXIS, shrinkA=0, shrinkB=0))


def save(fig, name):
    path = os.path.join(HERE, name + ".pdf")
    fig.savefig(path)
    fig.savefig(os.path.join(HERE, name + ".png"), dpi=300)
    plt.close(fig)
    print("wrote", os.path.relpath(path))


def domain_panel(name, curve, reference, tick, labels, lim, clear=None,
                 frac=0.36):
    """Closed curve (solid, filled) over a reference curve (dashed), with the
    two coordinate axes through the origin.  The axes run from -lim to lim
    and carry one mark at -tick and one at tick.  If the curves pass close to
    the marks, give in ``clear`` a radius outside the curves: the numbers are
    then set just beyond it."""
    w = cm(frac*LINEWIDTH_CM)
    fig = plt.figure(figsize=(w, w))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.fill(curve[0], curve[1], color=FILL, lw=0, zorder=1)
    ax.plot(reference[0], reference[1], color=GREY, lw=LW_REF,
            dashes=(4, 3), zorder=3)
    ax.plot(curve[0], curve[1], color=BLUE, lw=LW_CURVE, zorder=4)
    ax.set_aspect("equal")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.axis("off")
    u = 2*lim/(w*72)                       # one point in data units
    end = lim - 1.5*u
    arrow(ax, (-end, 0), (end, 0))
    arrow(ax, (0, -end), (0, end))
    for t in (-tick, tick):
        sign = 1 if t > 0 else -1
        ax.plot([t, t], [-2.5*u, 2.5*u], color=AXIS, lw=LW_AXIS, zorder=5)
        ax.plot([-2.5*u, 2.5*u], [t, t], color=AXIS, lw=LW_AXIS, zorder=5)
        if clear is None:
            ax.text(t, -5*u, r"$%s$" % _num(t), ha="center", va="top")
            ax.text(-5*u, t, r"$%s$" % _num(t), ha="right", va="center")
        else:
            ax.text(sign*clear, -5*u, r"$%s$" % _num(t), va="top",
                    ha="left" if t > 0 else "right")
            ax.text(-5*u, sign*(clear + 5*u), r"$%s$" % _num(t), ha="right",
                    va="center")
    ax.text(end, -5*u, labels[0], ha="right", va="top")
    ax.text(5*u, end - 3*u, labels[1], ha="left", va="top")
    save(fig, name)


def difference_panel(name, theta, values, ylabel, yticks, turns=2, frac=0.54,
                     height_cm=5.0, xlabel=r"$\theta$", sides=None):
    """Graph of a function of the angle, with both axes through the origin.
    A mark on the horizontal axis is labelled below the axis, or above it
    where the curve would run through the label; if there is no room on
    either side the label is set below the axis, behind the curve.  To
    overrule this, give in ``sides`` one of "above", "below", "above right"
    (above, starting at the mark), "none" (mark without a label) or "auto"
    for each mark, from left to right."""
    w, h = cm(frac*LINEWIDTH_CM), cm(height_cm)
    left, bottom, right, top = 0.50, 0.04, 0.04, 0.04      # margins, inches
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([left/w, bottom/h, (w-left-right)/w, (h-bottom-top)/h])
    xt, xl = PI_TICKS[turns]
    xmax = 1.09*xt[-1]
    lo = min(yticks[0], values.min())
    hi = max(yticks[-1], values.max())
    ymin, ymax = lo - 0.10*(hi-lo), hi + 0.24*(hi-lo)
    ax.set_xlim(0, xmax)
    ax.set_ylim(ymin, ymax)
    ax.axis("off")
    ux = xmax/((w-left-right)*72)          # one point in data units
    uy = (ymax-ymin)/((h-bottom-top)*72)
    arrow(ax, (0, 0), (xmax, 0))
    arrow(ax, (0, ymin), (0, ymax))
    ax.plot(theta, values, color=BLUE, lw=LW_CURVE, zorder=4, clip_on=False)
    sides = sides or ["auto"]*(len(xt) - 1)
    for t, lab, side in zip(xt[1:], xl[1:], sides):
        ax.plot([t, t], [-2.5*uy, 2.5*uy], color=AXIS, lw=LW_AXIS, zorder=2)
        if side == "none":
            continue
        if side == "above right":
            ax.text(t - 1.5*ux, 4.5*uy, lab, ha="left", va="bottom")
            continue
        near = values[np.abs(theta - t) < 16*ux]
        # room needed by a label: from 4 to 14 points off the axis
        below = not np.any((near < -2*uy) & (near > -16*uy))
        above = not np.any((near > 2*uy) & (near < 16*uy))
        if side != "auto":
            below, above = side == "below", side == "above"
        if below:
            ax.text(t, -4.5*uy, lab, ha="center", va="top")
        elif above:
            ax.text(t, 4.5*uy, lab, ha="center", va="bottom")
        else:                              # no room: below the axis, behind the curve
            ax.text(t, -4.5*uy, lab, ha="center", va="top", zorder=3)
    for t in yticks:
        if t != 0:
            ax.plot([-2.5*ux, 2.5*ux], [t, t], color=AXIS, lw=LW_AXIS,
                    zorder=2, clip_on=False)
        ax.text(-5*ux, t, r"$%s$" % _num(t), ha="right", va="center")
    ax.text(xmax, -4.5*uy, xlabel, ha="right", va="top")
    ax.text(5*ux, ymax - 3*uy, ylabel, ha="left", va="top")
    save(fig, name)


def _num(t):
    s = ("%g" % t)
    return s.replace("-", "{-}") if s.startswith("-") else s


# ------------------------------------------------- planar branch, m = 4
def planar():
    par = json.load(open(os.path.join(DATA, "planar_m4.json")))
    coeff, orders = np.array(par["coefficients"]), np.array(par["orders"])
    th = np.linspace(0, 2*np.pi, 2001)
    rho = np.cos(np.outer(th, orders)) @ coeff
    domain_panel("planar_m4_domain",
                 (rho*np.cos(th), rho*np.sin(th)), (np.cos(th), np.sin(th)),
                 tick=1, labels=(r"$x_1$", r"$x_2$"), lim=1.40,
                 clear=1.08)
    difference_panel("planar_m4_difference", th, rho - 1,
                     ylabel=r"$\rho_\varepsilon(\theta)-1$",
                     yticks=[-0.05, 0, 0.05])


# ---------------------------------------------------- body of revolution
def axial():
    par = json.load(open(os.path.join(DATA, "quadrupole3d.json")))
    coeff, degrees = np.array(par["coefficients"]), par["degrees"]
    th = np.linspace(0, np.pi, 1001)
    rho = sum(c*eval_legendre(n, np.cos(th)) for c, n in zip(coeff, degrees))
    difference_panel("quadrupole3d_difference", th, rho - 1,
                     ylabel=r"$\rho_\varepsilon-1$",
                     yticks=[-0.025, 0, 0.025, 0.05, 0.075],
                     turns=1, frac=0.5, height_cm=5.0)


# -------------------------------------------------------- tenfold domain
def tenfold(k=0.05):
    """Columns of data/tenfold.csv: the boundary of D, the polar angle of its
    points and h_2 there.  If the displaced curve y + k^2 h_2 nu is not in
    the table it is rebuilt from the boundary points (assumed in order)."""
    d = np.genfromtxt(os.path.join(DATA, "tenfold.csv"), delimiter=",",
                      names=True)
    cols = d.dtype.names

    def col(*candidates, required=True):
        for c in candidates:
            if c in cols:
                return d[c]
        if required:
            raise KeyError("none of %s among the columns %s; adjust the names "
                           "in tenfold()" % (candidates, cols))
        return None

    x = col("x", "x_boundary", "boundary_x", "x_D", "x_ref", "x_reference")
    y = col("y", "y_boundary", "boundary_y", "y_D", "y_ref", "y_reference")
    h2 = col("h2_offcentre")
    angle = col("polar_angle", required=False)
    if angle is None:
        angle = np.arctan2(y, x)
    xk = col("x_offcentre", "x_offcentre_k", required=False)
    yk = col("y_offcentre", "y_offcentre_k", required=False)
    if xk is None or yk is None:
        tx = np.roll(x, -1) - np.roll(x, 1)
        ty = np.roll(y, -1) - np.roll(y, 1)
        area = 0.5*np.sum(x*np.roll(y, -1) - np.roll(x, -1)*y)
        sign = 1.0 if area > 0 else -1.0          # outward normal
        norm = np.hypot(tx, ty)
        xk = x + k**2*h2*sign*ty/norm
        yk = y - k**2*h2*sign*tx/norm

    def close(a):
        return np.append(a, a[0])

    domain_panel("tenfold_offcentre_domain",
                 (close(xk), close(yk)), (close(x), close(y)),
                 tick=40, labels=(r"$y_1$", r"$y_2$"), lim=50)
    a = angle % (2*np.pi)
    order = np.argsort(a)
    th, val = a[order], h2[order]
    th = np.concatenate([[th[-1] - 2*np.pi], th, [th[0] + 2*np.pi]])
    val = np.concatenate([[val[-1]], val, [val[0]]])
    grid = np.linspace(0, 2*np.pi, 4001)
    difference_panel("tenfold_offcentre_difference", grid,
                     np.interp(grid, th, val),
                     ylabel=r"$h_2$", yticks=[-800, -400, 0, 400, 800],
                     sides=["none", "above", "none", "above right"])


if __name__ == "__main__":
    which = [a for a in sys.argv[1:] if not a.startswith("--")] \
        or ["planar", "axial", "tenfold"]
    for w in which:
        {"planar": planar, "axial": axial, "tenfold": tenfold}[w]()
