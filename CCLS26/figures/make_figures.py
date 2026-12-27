"""Draw the figures and write the data behind them.

    python make_figures.py            everything (about two minutes)
    python make_figures.py planar     only the planar branches
    python make_figures.py cube       only the cubic branch in R^3
    python make_figures.py axial      only the axisymmetric branch in R^3
    python make_figures.py tenfold    only the tenfold Schiffer domain

Every picture  NAME.pdf  has its numbers in  data/NAME.csv  (curves or
surface points, described in  data/NAME.txt) and  data/NAME.json  (parameters,
coefficients, checks);
several pictures may share one data file, see README.md.
The pictures contain no text; label_curves.py adds labelled axes to the curve panels.
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import nsfig
from scipy.special import eval_legendre as special_legendre

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

INK = "#257de0"        # the non-scattering domain; rho < 1 on coloured surfaces
WARM = "#ec4647"       # rho > 1 on coloured surfaces
NEUTRAL = "#efefef"    # rho = 1 on coloured surfaces
FILL = "#e3effd"
REF = "#8a8a8a"        # the unperturbed domain, zero level
LW = 1.4

# ---------------------------------------------------------------- parameters
PLANAR = [dict(m=4, eps=0.05)]
PLANAR_HARMONICS = 16  # cos(j m theta), j <= 16; the last coefficient must be negligible
CUBE = [dict(name="cube_plus", eps=0.20), dict(name="cube_minus", eps=-0.20)]
AXIAL_EPS = 0.06       # rho = 1 + eps P_2(cos theta) + ...; the series stops converging near 0.07
AXIAL_HARMONICS = 30
TENFOLD_K = 0.05       # the displacement k^2 h_2 is drawn for this k
TENFOLD_ORDER = 300    # largest angular order of the particular solutions
TENFOLD_POINTS = 6000


# ------------------------------------------------------------------- helpers
def save(fig, name):
    fig.savefig(os.path.join(HERE, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(HERE, name + ".png"), bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)


def write_csv(name, columns: dict, description: str):
    """Plain csv: one header line with the column names, then numbers.
    The description goes to NAME.txt, so that any reader can load the csv."""
    keys = list(columns)
    arr = np.column_stack([np.asarray(columns[k], dtype=float) for k in keys])
    with open(os.path.join(DATA, name + ".csv"), "w") as f:
        f.write(",".join(keys) + "\n")
        np.savetxt(f, arr, delimiter=",", fmt="%.15g")
    with open(os.path.join(DATA, name + ".txt"), "w") as f:
        f.write("Columns of " + name + ".csv: " + ", ".join(keys) + "\n\n")
        for line in description.strip().splitlines():
            f.write(line.strip() + "\n")


def write_json(name, obj):
    def clean(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        return v
    with open(os.path.join(DATA, name + ".json"), "w") as f:
        json.dump(clean(obj), f, indent=1)


def closed(a):
    return np.append(a, a[0])


def domain_picture(name, x, y, x_ref, y_ref, size=3.0):
    fig, ax = plt.subplots(figsize=(size, size))
    ax.fill(x, y, color=FILL, lw=0)
    ax.plot(closed(x_ref), closed(y_ref), color=REF, lw=0.9, ls=(0, (4, 3)))
    ax.plot(closed(x), closed(y), color=INK, lw=LW)
    ax.set_aspect("equal")
    ax.axis("off")
    save(fig, name)


def difference_picture(name, angle, value, periodic=True, size=(3.6, 2.0)):
    """value against angle, with the zero level and marks at multiples of pi/2.
    periodic: the angle runs over a period 2 pi, and the curve is closed."""
    fig, ax = plt.subplots(figsize=size)
    if periodic:
        a, v = np.append(angle, angle[0] + 2 * np.pi), closed(value)
    else:
        a, v = angle, value
    ax.plot([a[0], a[-1]], [0, 0], color=REF, lw=0.8)
    tick = 0.03 * (v.max() - v.min())
    for s in np.arange(a[0], a[-1] + 1e-9, np.pi / 2):
        ax.plot([s, s], [-tick, tick], color=REF, lw=0.8)
    ax.plot(a, v, color=INK, lw=LW)
    ax.axis("off")
    save(fig, name)


# ---------------------------------------------------------------- d = 2
def planar():
    for par in PLANAR:
        m, eps = par["m"], par["eps"]
        r = nsfig.planar_branch(m, eps, harmonics=PLANAR_HARMONICS, ntheta=720)
        tail = float(np.max(np.abs(r["coefficients"][-3:])))
        if r["residual"] > 1e-10 or tail > 1e-6:
            raise RuntimeError(f"planar branch m={m}: residual {r['residual']:.1e}, "
                               f"last coefficients {tail:.1e}; reduce eps or keep more harmonics")
        a2m, cm = nsfig.planar_second_order(m)
        q = []                              # small-eps check of the planar second-order formula
        for e in (0.01, 0.02):
            s = nsfig.planar_branch(m, e, harmonics=6)
            q.append(((s["sigma"] - s["sigma_star"]) / e ** 2, s["coefficients"][2] / e ** 2))
        cm_num, a2m_num = [(4 * q[0][i] - q[1][i]) / 3 for i in (0, 1)]
        th, rho = r["theta"], r["rho"]
        curv = nsfig.planar_curvature(r["orders"], r["coefficients"], np.linspace(0, 2 * np.pi, 7201))
        name = f"planar_m{m}"
        domain_picture(name + "_domain", rho * np.cos(th), rho * np.sin(th), np.cos(th), np.sin(th))
        difference_picture(name + "_difference", th, rho - 1)
        write_csv(name, dict(theta=th, rho=rho, difference=rho - 1,
                             first_order=eps * np.cos(m * th),
                             x=rho * np.cos(th), y=rho * np.sin(th)),
                  f"""Planar non-scattering domain on the branch bifurcating from the unit disk, m = {m}, eps = {eps}.
                  Domain: r < rho(theta) in the variable y = x / k; the physical domain is k times larger (k in the json file).
                  difference = rho - 1 (plotted in {name}_difference.pdf); first_order = eps cos(m theta).""")
        write_json(name, dict(
            description="rho(theta) = sum_i coefficients[i] cos(orders[i] theta)",
            m=m, eps=eps, orders=r["orders"], coefficients=r["coefficients"],
            k=r["k"], kappa=r["kappa"], sigma=r["sigma"],
            k_star=r["k_star"], kappa_star=r["kappa_star"], sigma_star=r["sigma_star"],
            residual_of_moment_identities=r["residual"],
            largest_of_last_three_coefficients=tail,
            min_curvature=float(curv.min()), max_curvature=float(curv.max()),
            check_second_order=dict(
                a_2m_formula=a2m, a_2m_numerical=a2m_num,
                c_m_formula=cm, c_m_numerical=cm_num,
                note=("numerical: coefficient of cos(2 m theta) / eps^2 and (sigma - sigma_*) / eps^2 "
                      "at eps = 0.01, 0.02, extrapolated to eps = 0"))))
        print(f"{name}: sigma = {r['sigma']:.6f} (sigma_* = {r['sigma_star']:.6f}), "
              f"rho in [{rho.min():.4f}, {rho.max():.4f}], curvature >= {curv.min():.3f}, "
              f"residual {r['residual']:.1e}")


# ---------------------------------------------------------------- d = 3
def cube_sphere(n: int):
    """Quadrilateral mesh of the unit sphere: the six faces of a cube, each
    divided into n x n cells and projected radially.  Returns an array of
    shape (6 n^2, 4, 3) of unit vectors."""
    s = np.tan(np.linspace(-np.pi / 4, np.pi / 4, n + 1))      # equal angles
    a, b = np.meshgrid(s, s, indexing="ij")
    one = np.ones_like(a)
    faces = []
    for axis in range(3):
        for sign in (1.0, -1.0):
            c = [None, None, None]
            c[axis] = sign * one
            c[(axis + 1) % 3] = a
            c[(axis + 2) % 3] = sign * b
            v = np.stack(c, axis=-1)
            v /= np.linalg.norm(v, axis=-1, keepdims=True)
            quads = np.stack([v[:-1, :-1], v[1:, :-1], v[1:, 1:], v[:-1, 1:]], axis=2)
            faces.append(quads.reshape(-1, 4, 3))
    return np.concatenate(faces)


VIEW = dict(elev=22, azim=32)


def view_direction():
    e, a = np.radians(VIEW["elev"]), np.radians(VIEW["azim"])
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def lambert(normals):
    """Lambert factor in [0, 1], light from above and to the left of the viewer."""
    v = view_direction()
    left = np.cross([0, 0, 1.0], v)
    light = v + 0.55 * left / np.linalg.norm(left) + 0.75 * np.array([0, 0, 1.0])
    return np.clip(normals @ (light / np.linalg.norm(light)), 0, 1)


def rgb(colour):
    return np.array(matplotlib.colors.to_rgb(colour))


def diverging(t):
    """t in [-1, 1] -> colour: INK at -1, NEUTRAL at 0, WARM at 1."""
    t = np.clip(np.asarray(t, float), -1, 1)[:, None]
    return np.where(t < 0, rgb(NEUTRAL) + (rgb(INK) - rgb(NEUTRAL)) * (-t),
                    rgb(NEUTRAL) + (rgb(WARM) - rgb(NEUTRAL)) * t)


def surface_picture(name, radius, colour_range=None):
    """The surface r = radius(omega), omega a unit vector (array (3, ...)).
    colour_range = c: faces coloured by (radius - 1)/c on the diverging scale
    (blue inside the unit sphere, red outside); None: one hue, shaded.
    Thin curves: sections by the coordinate planes."""
    quads = cube_sphere(36)
    rho = radius(np.moveaxis(quads, -1, 0))
    verts = quads * rho[..., None]
    nrm = np.cross(verts[:, 2] - verts[:, 0], verts[:, 3] - verts[:, 1])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    lum = lambert(nrm)
    if colour_range is None:
        lo, hi = rgb("#1b64be"), rgb("#e9f2fe")
        faces = lo + (hi - lo) * (0.1 + 0.9 * lum)[:, None]
        line = "#0e3d7e"
    else:
        faces = diverging((rho.mean(axis=1) - 1) / colour_range) * (0.62 + 0.38 * lum)[:, None]
        line = "#3a3a3a"
    fig = plt.figure(figsize=(3.2, 3.2))
    ax = fig.add_subplot(projection="3d", computed_zorder=False)
    ax.add_collection3d(Poly3DCollection(verts, facecolors=faces, edgecolors="none",
                                         linewidths=0, antialiased=False, rasterized=True))
    for axis in range(3):
        t = np.linspace(0, 2 * np.pi, 400)
        u = np.zeros((3, t.size))
        u[(axis + 1) % 3], u[(axis + 2) % 3] = np.cos(t), np.sin(t)
        c = u * radius(u) * 1.002
        c[:, u.T @ view_direction() < 0.02] = np.nan           # visible part only
        ax.plot(c[0], c[1], c[2], color=line, lw=0.6, alpha=0.8, zorder=5)
    lim = 0.74 * rho.max()
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), zlim=(-lim, lim))
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(**VIEW)
    ax.set_axis_off()
    save(fig, name)


def sphere_sample(n: int = 14):
    """Unit vectors at the centres of the cells of cube_sphere(n), shape (3, 6 n^2)."""
    c = cube_sphere(n).mean(axis=1)
    return (c / np.linalg.norm(c, axis=1, keepdims=True)).T


def cube():
    small = [nsfig.cube_branch(e) for e in (0.01, 0.02)]      # check of the slope formula
    s1, s2 = [(b["sigma"] / b["sigma_star"] - 1) / b["eps"] for b in small]
    results = [nsfig.cube_branch(par["eps"]) for par in CUBE]
    colour_range = max(float(np.abs(nsfig.cube_radius(r, sphere_sample(40)) - 1).max()) for r in results)
    for par, r in zip(CUBE, results):
        if r["residual"] > 1e-10:
            raise RuntimeError(f"cube branch: residual {r['residual']:.1e}")
        name = par["name"]
        radius = lambda u, r=r: nsfig.cube_radius(r, u)
        surface_picture(name, radius, colour_range)
        curv = nsfig.star_curvatures(radius, sphere_sample())

        # data: the radius on a latitude-longitude grid, and as a polynomial
        colat = np.linspace(0, np.pi, 91)
        lon = np.linspace(0, 2 * np.pi, 181)
        C, L = np.meshgrid(colat, lon, indexing="ij")
        u = np.stack([np.sin(C) * np.cos(L), np.sin(C) * np.sin(L), np.cos(C)])
        R = nsfig.cube_radius(r, u)
        write_csv(name, dict(colatitude=C.ravel(), longitude=L.ravel(), rho=R.ravel(),
                             x=(R * u[0]).ravel(), y=(R * u[1]).ravel(), z=(R * u[2]).ravel()),
                  f"""Non-scattering domain in R^3 on the branch bifurcating from the unit ball with the symmetry of the cube, eps = {par['eps']}.
                  Domain: r < rho(omega) in the variable y = x / k; the physical domain is k times larger (k in the json file).
                  Grid of 91 colatitudes x 181 longitudes (2 degree steps), colatitude varying slowest.""")
        write_json(name, dict(
            description=("rho(omega) = sum_i polynomial[i] * I4^a_i * I6^b_i on the unit sphere, "
                         "(a_i, b_i) = exponents[i], I4 = x^4+y^4+z^4, I6 = (x y z)^2; "
                         "rho = 1 + eps*(I4 - 3/5) + harmonics of degree 6, ..., 12"),
            eps=par["eps"], exponents=r["exponents"], polynomial=r["polynomial"],
            harmonic_degrees=r["degrees"][2:], harmonic_coefficients=r["harmonic_coefficients"],
            k=r["k"], kappa=r["kappa"], sigma=r["sigma"],
            k_star=r["k_star"], kappa_star=r["kappa_star"], sigma_star=r["sigma_star"],
            residual_of_moment_identities=r["residual"],
            colour_range=colour_range,
            min_principal_curvature=float(curv.min()), max_principal_curvature=float(curv.max()),
            check_first_order=dict(
                slope_formula=r["sigma_slope"], slope_numerical=2 * s1 - s2,
                note=("d(sigma)/d(eps) / sigma_* at eps = 0; numerical: (sigma/sigma_* - 1) / eps "
                      "at eps = 0.01, 0.02, extrapolated to eps = 0"))))
        print(f"{name}: sigma = {r['sigma']:.6f} (sigma_* = {r['sigma_star']:.6f}), "
              f"rho in [{R.min():.4f}, {R.max():.4f}], principal curvatures >= {curv.min():.3f}, "
              f"colour range {colour_range:.4f}, residual {r['residual']:.1e}")


def axial():
    eps = AXIAL_EPS
    r = nsfig.axial_continue(eps, AXIAL_HARMONICS)
    co = r["coefficients"]
    tail = float(np.max(np.abs(co[-3:])))
    if tail > 1e-8:
        raise RuntimeError(f"axial branch: last coefficients {tail:.1e}; reduce eps")
    slope, p4 = nsfig.axial_formulae()
    small = [nsfig.axial_branch(e, 6) for e in (0.002, 0.004)]     # check of the slope formula
    s1, s2 = [(b["sigma"] / b["sigma_star"] - 1) / b["eps"] for b in small]
    q1, q2 = [b["coefficients"][2] / b["eps"] ** 2 for b in small]
    theta = np.linspace(0, np.pi, 361)
    rho = nsfig.axial_radius(co, np.cos(theta))
    second = (1 + eps * special_legendre(2, np.cos(theta))
              + p4 * eps ** 2 * special_legendre(4, np.cos(theta)))
    km, kp = nsfig.axial_curvatures(co, np.linspace(0.02, np.pi - 0.02, 2000))
    colour_range = float(np.abs(rho - 1).max())
    radius = lambda u: nsfig.axial_radius(co, u[2])              # axis of symmetry vertical
    surface_picture("quadrupole3d_surface", radius, colour_range)
    difference_picture("quadrupole3d_difference", theta, rho - 1, periodic=False)
    write_csv("quadrupole3d", dict(theta=theta, rho=rho, difference=rho - 1, second_order=second,
                                   distance_from_axis=rho * np.sin(theta), height=rho * np.cos(theta)),
              f"""Non-scattering body of revolution in R^3 on the branch bifurcating from the unit ball, m = 2, eps = {eps}.
              Domain: r < rho(theta), theta = angle from the axis of symmetry, in the variable y = x / k;
              the physical domain is k times larger (k in the json file).
              difference = rho - 1 (plotted in quadrupole3d_difference.pdf);
              second_order = 1 + eps P_2(cos theta) + (3/2 + 2 kappa_*^2/21) eps^2 P_4(Y^2), the approximation (quad-radius) of the paper;
              (distance_from_axis, height): the meridian curve.""")
    write_json("quadrupole3d", dict(
        description="rho(theta) = sum_j coefficients[j] P_(2j)(cos theta), theta = angle from the axis",
        eps=eps, degrees=r["degrees"], coefficients=co,
        k=r["k"], kappa=r["kappa"], sigma=r["sigma"],
        k_star=r["k_star"], kappa_star=r["kappa_star"], sigma_star=r["sigma_star"],
        residual_of_moment_identities=r["residual"], largest_of_last_three_coefficients=tail,
        colour_range=colour_range,
        min_principal_curvature=float(min(km.min(), kp.min())),
        max_distance_from_second_order=float(np.abs(rho - second).max()),
        check_expansions=dict(
            slope_formula=slope, slope_numerical=2 * s1 - s2,
            p4_formula=p4, p4_numerical=2 * q1 - q2,
            note=("slope: d(sigma)/d(eps) / sigma_* at eps = 0; p4: coefficient of eps^2 P_4(cos theta) in rho; "
                  "numerical values at eps = 0.002, 0.004, extrapolated to eps = 0"))))
    print(f"quadrupole3d: sigma = {r['sigma']:.6f} (sigma_* = {r['sigma_star']:.6f}), "
          f"rho in [{rho.min():.4f}, {rho.max():.4f}], principal curvatures >= {min(km.min(), kp.min()):.3f}, "
          f"second-order approximation within {np.abs(rho - second).max():.4f}, last coefficients {tail:.1e}")


# ------------------------------------------------- tenfold Schiffer domain
def tenfold():
    p = nsfig.tenfold_coefficients(os.path.join(DATA, "tenfold_map.hex"))
    n = TENFOLD_POINTS
    t, P, nu = nsfig.tenfold_boundary(p, n)
    orders0 = list(range(0, TENFOLD_ORDER + 1, 10))
    orders2 = sorted(j for j in range(TENFOLD_ORDER + 1) if j % 10 in (0, 2, 8))
    h_off, res_off = nsfig.first_order_shape(P, nu, 1.0, orders2)
    h_cen, res_cen = nsfig.first_order_shape(P, nu, 1.0, orders0, centred=True)
    fit, dnu = nsfig.schiffer_function_check(P, nu, orders0)
    area = nsfig.tenfold_area(p)
    k = TENFOLD_K
    angle = np.unwrap(np.angle(P))
    Q = P + k ** 2 * h_off * nu               # only the off-centre family is drawn
    domain_picture("tenfold_offcentre_domain", Q.real, Q.imag, P.real, P.imag)
    difference_picture("tenfold_offcentre_difference", angle, h_off)
    step = 3                                  # 2000 points in the file
    Qo, Qc = P + k ** 2 * h_off * nu, P + k ** 2 * h_cen * nu
    sl = slice(None, None, step)
    write_csv("tenfold", dict(
        t=t[sl], x=P.real[sl], y=P.imag[sl], nu_x=nu.real[sl], nu_y=nu.imag[sl],
        polar_angle=angle[sl], h2_offcentre=h_off[sl], h2_centred=h_cen[sl],
        x_offcentre=Qo.real[sl], y_offcentre=Qo.imag[sl],
        x_centred=Qc.real[sl], y_centred=Qc.imag[sl]),
        f"""Tenfold Schiffer domain D (mu = 1) and the first-order shape of the non-scattering domains continued from it.
        (x, y) = P(e^(it)) boundary of D, (nu_x, nu_y) unit outward normal, polar_angle = arg(x + i y).
        h2_offcentre, h2_centred: coefficient h_2 of k^2 in the normal displacement h = k^2 h_2 + O(k^3),
        for a centre near a critical circle (body direction b = (1, 0)) and for the centred domain.
        (x_*, y_*) = (x, y) + k^2 h_2 nu with k = {k}: the first-order approximations; the off-centre curve is drawn in tenfold_offcentre_domain.pdf.
        All lengths in the variable y; the physical domain is x_0 + k R D_h.""")
    checks = dict(
        boundary_residual_offcentre=res_off, boundary_residual_centred=res_cen,
        schiffer_function=dict(max_abs_phi_minus_1=fit, max_abs_normal_derivative=dnu),
        area=area,
        integral_h2_offcentre=nsfig.boundary_integral(h_off, p, n),
        integral_h2_centred=nsfig.boundary_integral(h_cen, p, n),
        note="the moment identity with the Schiffer function gives  integral of h_2 over the boundary = area")
    write_json("tenfold", dict(
        description="P(w) = sum_j p[j] w^(10 j + 1) / (10 j + 1) maps the unit disk onto D",
        p=p, mu=1.0, k_drawn=k, body_direction=[1.0, 0.0],
        largest_angular_order=TENFOLD_ORDER,
        min_radius=float(np.abs(P).min()), max_radius=float(np.abs(P).max()),
        h2_offcentre_range=[float(h_off.min()), float(h_off.max())],
        h2_centred_range=[float(h_cen.min()), float(h_cen.max())],
        checks=checks))
    print(f"tenfold: residuals {res_off:.1e}, {res_cen:.1e}; area {area:.6f}, "
          f"integrals of h_2 {checks['integral_h2_offcentre']:.6f}, {checks['integral_h2_centred']:.6f}; "
          f"h_2 in [{h_off.min():.1f}, {h_off.max():.1f}] and [{h_cen.min():.1f}, {h_cen.max():.1f}]")


if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    todo = sys.argv[1:] or ["planar", "cube", "axial", "tenfold"]
    for part in todo:
        dict(planar=planar, cube=cube, axial=axial, tenfold=tenfold)[part]()
