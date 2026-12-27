"""Numerical computation of the non-scattering domains shown in the figures.

These are illustrations: ordinary double-precision numerics, nothing here is
used in a proof.

planar_branch   d = 2, bifurcation from the centred disk in the class of
                D_m-symmetric domains (the bifurcation theorem of the paper)
axial_branch    d = 3, bifurcation from the centred ball in the class of
                bodies of revolution symmetric in the equator (m = 2)
cube_branch     d = 3, bifurcation from the centred ball in the class of
                domains with the symmetry of the cube
tenfold         first-order deformation of the tenfold Schiffer domain

The branches are found from the moment identities of the paper: a domain
{r < rho(omega)} with local wave numbers (k, kappa) is non-scattering for
the radial wave iff
    < Z(omega) F_l(rho(omega); k, kappa) > = 0,
    F_l(rho; k, kappa) = int_0^rho r^(d-1) j_0(k r) j_l(kappa r) dr,
for every spherical harmonic Z of every degree l (j_l: Bessel functions J_l
for d = 2, spherical Bessel functions for d = 3).  We keep the harmonics
allowed by the symmetry up to a finite degree and solve by Newton's method.
"""
from __future__ import annotations

import numpy as np
from scipy import optimize, special

GL_NODES, GL_WEIGHTS = np.polynomial.legendre.leggauss(60)
S_NODES = (GL_NODES + 1) / 2          # nodes on (0, 1)
S_WEIGHTS = GL_WEIGHTS / 2


# ------------------------------------------------------------------ d = 2
def Lambda0_2d(t):
    return -t * special.j1(t) / special.j0(t)


def planar_seed(m: int):
    """kappa_* = j_{m,1} and the smallest k_* in (0, kappa_*) with
    Lambda_0(k_*) = Lambda_0(kappa_*)."""
    kappa = special.jn_zeros(m, 1)[0]
    target = Lambda0_2d(kappa)
    z0 = special.jn_zeros(0, 3)
    z1 = special.jn_zeros(1, 2)
    if target < 0:
        a, b = 1e-9, z0[0] - 1e-9
    else:
        a, b = z0[0] + 1e-9, z1[0]
    k = optimize.brentq(lambda t: Lambda0_2d(t) - target, a, b, xtol=1e-15)
    return k, kappa


def planar_second_order(m: int):
    """Coefficient a_{2m} of eps^2 cos(2 m theta) in rho_eps, and c_m in
    sigma_eps = sigma_* + c_m eps^2 (the proposition on the planar case and
    its proof)."""
    k, kappa = planar_seed(m)
    lam = Lambda0_2d(kappa)
    lam2m = kappa * special.jvp(2 * m, kappa) / special.jv(2 * m, kappa)
    a2m = -(1 + lam + lam2m) / 4
    sigma = (kappa / k) ** 2
    cm = -sigma * (2 + 3 * lam + lam2m) * (kappa ** 2 - k ** 2) / (4 * (k ** 2 + lam ** 2))
    return a2m, cm


def planar_branch(m: int, eps: float, harmonics: int = 10, ntheta: int = 512):
    """Domain {r < rho(theta)}, rho = 1 + eps cos(m theta) + sum_{j>=2} c_j cos(j m theta),
    with wave numbers (k, kappa).  Returns a dict."""
    k0, kappa0 = planar_seed(m)
    theta = 2 * np.pi * np.arange(ntheta) / ntheta
    orders = [j * m for j in range(harmonics + 1)]
    cosines = np.array([np.cos(l * theta) for l in orders])
    scale = np.array([abs(special.j0(k0) * special.jv(l, kappa0)) if l != m
                      else abs(special.j0(k0) * kappa0 * special.jvp(m, kappa0))
                      for l in orders])

    def rho_of(c):
        return 1 + eps * cosines[1] + c @ cosines[2:]

    def equations(x):
        c, k, kappa = x[:-2], x[-2], x[-1]
        rho = rho_of(c)
        r = rho[None, :] * S_NODES[:, None]
        base = r * special.j0(k * r) * S_WEIGHTS[:, None] * rho[None, :]
        out = []
        for i, l in enumerate(orders):
            F = np.sum(base * special.jv(l, kappa * r), axis=0)
            out.append(np.mean(cosines[i] * F) / scale[i])
        return np.array(out)

    a2m, _ = planar_second_order(m)
    x0 = np.zeros(harmonics + 1)
    x0[0] = a2m * eps ** 2
    x0[-2], x0[-1] = k0, kappa0
    sol = optimize.root(equations, x0, method="hybr", tol=1e-14)
    c, k, kappa = sol.x[:-2], sol.x[-2], sol.x[-1]
    return dict(m=m, eps=eps, k=k, kappa=kappa, sigma=(kappa / k) ** 2,
                k_star=k0, kappa_star=kappa0, sigma_star=(kappa0 / k0) ** 2,
                coefficients=np.concatenate(([1.0, eps], c)), orders=orders,
                residual=float(np.max(np.abs(equations(sol.x)))),
                theta=theta, rho=rho_of(c))


# ------------------------------------------------------------------ d = 3
def sphere_grid(nt: int = 64, nphi: int = 128):
    x, w = np.polynomial.legendre.leggauss(nt)
    phi = 2 * np.pi * np.arange(nphi) / nphi
    ct, ph = np.meshgrid(x, phi, indexing="ij")
    st = np.sqrt(1 - ct ** 2)
    pts = np.stack([st * np.cos(ph), st * np.sin(ph), ct])
    wts = np.repeat(w[:, None], nphi, axis=1) / (2 * nphi)      # sums to one
    return pts, wts, np.arccos(x), phi


def cube_monomials(max_degree: int):
    """Exponents (a, b) of the invariant monomials I4^a I6^b of degree
    4a + 6b <= max_degree, ordered by degree; I4 = x^4+y^4+z^4, I6 = (xyz)^2."""
    mons = sorted((4 * a + 6 * b, a, b) for a in range(max_degree // 4 + 1)
                  for b in range(max_degree // 6 + 1) if 4 * a + 6 * b <= max_degree)
    return [(a, b) for _, a, b in mons], [d for d, _, _ in mons]


def cube_monomial_values(pts, exponents):
    x, y, z = pts
    I4 = x ** 4 + y ** 4 + z ** 4
    I6 = (x * y * z) ** 2
    return np.array([I4 ** a * I6 ** b for a, b in exponents])


def cube_harmonics(pts, wts, max_degree: int = 12):
    """Orthonormal basis (normalised measure on the sphere) of the harmonics
    invariant under the symmetry group of the cube.  Gram-Schmidt on the
    monomials I4^a I6^b ordered by degree gives one harmonic of each degree
    0, 4, 6, 8, 10 and two of degree 12.  Returns (values on pts, degrees,
    exponents, T) with  harmonics = T @ monomials."""
    exponents, degrees = cube_monomials(max_degree)
    M = cube_monomial_values(pts, exponents)
    G = np.tensordot(M * wts, M, axes=([1, 2], [1, 2]))       # Gram matrix
    T = np.linalg.inv(np.linalg.cholesky(G))                  # lower triangular
    return np.tensordot(T, M, axes=1), degrees, exponents, T


def cube_seed():
    kappa = optimize.brentq(lambda t: special.spherical_jn(4, t), 7.5, 9.0, xtol=1e-15)
    lam = lambda t: t / np.tan(t) - 1            # t j_0'(t)/j_0(t)
    k = optimize.brentq(lambda t: lam(t) - lam(kappa), 1e-6, np.pi - 1e-6, xtol=1e-15)
    return k, kappa


def cube_branch(eps: float, max_degree: int = 12):
    """Domain {r < rho(omega)} in R^3 with the symmetry of the cube,
    rho = 1 + eps Y + (invariant harmonics of degree >= 6),
    Y = x^4 + y^4 + z^4 - 3/5, with wave numbers (k, kappa).
    The result contains rho as a polynomial in I4 and I6 on the unit sphere."""
    pts, wts, _, _ = sphere_grid()
    Z, degrees, exponents, T = cube_harmonics(pts, wts, max_degree)
    Y = pts[0] ** 4 + pts[1] ** 4 + pts[2] ** 4 - 0.6
    k0, kappa0 = cube_seed()
    j0k = special.spherical_jn(0, k0)
    scale = np.array([abs(j0k * special.spherical_jn(l, kappa0)) if l != 4
                      else abs(j0k * kappa0 * special.spherical_jn(4, kappa0, derivative=True))
                      for l in degrees])

    def rho_of(c):
        return 1 + eps * Y + np.tensordot(c, Z[2:], axes=1)

    def equations(x):
        c, k, kappa = x[:-2], x[-2], x[-1]
        rho = rho_of(c)
        r = rho[None] * S_NODES[:, None, None]
        base = r ** 2 * special.spherical_jn(0, k * r) * S_WEIGHTS[:, None, None] * rho[None]
        out = []
        for i, l in enumerate(degrees):
            F = np.sum(base * special.spherical_jn(l, kappa * r), axis=0)
            out.append(np.sum(wts * Z[i] * F) / scale[i])
        return np.array(out)

    x0 = np.zeros(len(degrees))
    x0[-2], x0[-1] = k0, kappa0
    sol = optimize.root(equations, x0, method="hybr", tol=1e-13)
    c, k, kappa = sol.x[:-2], sol.x[-2], sol.x[-1]
    poly = c @ T[2:]                         # coefficients of the monomials
    poly[0] += 1 - 0.6 * eps                 # constant term (I4^0 I6^0)
    poly[exponents.index((1, 0))] += eps     # I4
    lam = k0 / np.tan(k0) - 1
    slope = 72 / 715 * (kappa0 ** 2 - k0 ** 2) / (k0 ** 2 + lam * (lam + 1))
    return dict(eps=eps, k=k, kappa=kappa, sigma=(kappa / k) ** 2,
                k_star=k0, kappa_star=kappa0, sigma_star=(kappa0 / k0) ** 2,
                sigma_slope=slope, degrees=degrees, harmonic_coefficients=c,
                exponents=exponents, polynomial=poly,
                residual=float(np.max(np.abs(equations(sol.x)))))


def cube_radius(result, pts):
    """Polar radius rho at unit vectors pts (array of shape (3, ...))."""
    M = cube_monomial_values(pts, result["exponents"])
    return np.tensordot(result["polynomial"], M, axes=1)


# ------------------------------------------------- d = 3, bodies of revolution
def lambda0_3d(t):
    return t / np.tan(t) - 1                     # t j_0'(t) / j_0(t)


def axial_seed():
    kappa = optimize.brentq(lambda t: special.spherical_jn(2, t), 5.0, 6.5, xtol=1e-15)
    k = optimize.brentq(lambda t: lambda0_3d(t) - lambda0_3d(kappa), 1e-6, np.pi - 1e-6, xtol=1e-15)
    return k, kappa


def axial_formulae():
    """First and second order coefficients (the proposition on the expansions of
    the shape and of the coefficient) for d = 3, case (a),
    Y = P_2(cos theta):  sigma^(1)/sigma_*, and the coefficient of
    eps^2 P_4(cos theta) in rho_eps."""
    k, kappa = axial_seed()
    lam = lambda0_3d(kappa)
    slope = 2 / 7 * (kappa ** 2 - k ** 2) / (k ** 2 + lam * (lam + 1))
    p4 = 18 / 35 * (1.5 + 2 * kappa ** 2 / 21)   # P_4(Y^2) = (18/35) P_4(cos theta)
    return slope, p4


def axial_radius(coefficients, c):
    """rho = sum_j coefficients[j] P_{2j}(c),  c = cos(angle from the axis)."""
    return sum(a * special.eval_legendre(2 * j, c) for j, a in enumerate(coefficients))


def axial_branch(eps: float, harmonics: int = 12, start=None):
    """Domain {r < rho(theta)} in R^3, a body of revolution about the x_1 axis,
    rho = 1 + eps P_2(cos theta) + sum_{j>=2} c_j P_{2j}(cos theta),
    with wave numbers (k, kappa); theta is the angle from the axis and
    P_2(cos theta) = (3 cos^2 theta - 1)/2 is the harmonic Y of case (a).
    start: a previous result, used as the initial guess (continuation)."""
    k0, kappa0 = axial_seed()
    c, w = np.polynomial.legendre.leggauss(max(120, 4 * harmonics + 40))
    w = w / 2                                    # normalised measure on the sphere
    degrees = [2 * j for j in range(harmonics + 1)]
    P = np.array([special.eval_legendre(l, c) for l in degrees])
    j0k = special.spherical_jn(0, k0)
    scale = np.array([abs(j0k * special.spherical_jn(l, kappa0)) if l != 2
                      else abs(j0k * kappa0 * special.spherical_jn(2, kappa0, derivative=True))
                      for l in degrees])

    def rho_of(a):
        return 1 + eps * P[1] + a @ P[2:]

    def equations(x):
        a, k, kappa = x[:-2], x[-2], x[-1]
        rho = rho_of(a)
        r = rho[None, :] * S_NODES[:, None]
        base = r ** 2 * special.spherical_jn(0, k * r) * S_WEIGHTS[:, None] * rho[None, :]
        out = []
        for i, l in enumerate(degrees):
            F = np.sum(base * special.spherical_jn(l, kappa * r), axis=0)
            out.append(np.sum(w * P[i] * F) / scale[i])
        return np.array(out)

    x0 = np.zeros(harmonics + 1)
    if start is None:
        x0[0] = axial_formulae()[1] * eps ** 2
        x0[-2], x0[-1] = k0, kappa0
    else:
        prev = start["coefficients"][2:]
        x0[:min(len(prev), harmonics - 1)] = prev[:harmonics - 1]
        x0[-2], x0[-1] = start["k"], start["kappa"]
    sol = optimize.root(equations, x0, method="hybr", tol=1e-14)
    a, k, kappa = sol.x[:-2], sol.x[-2], sol.x[-1]
    return dict(eps=eps, k=k, kappa=kappa, sigma=(kappa / k) ** 2,
                k_star=k0, kappa_star=kappa0, sigma_star=(kappa0 / k0) ** 2,
                degrees=degrees, coefficients=np.concatenate(([1.0, eps], a)),
                residual=float(np.max(np.abs(equations(sol.x)))))


def axial_continue(eps: float, harmonics: int = 30, step: float = 0.01):
    """axial_branch(eps), reached by continuation from eps = 0; the step is
    halved whenever Newton's method does not converge."""
    r, e, sign = None, 0.0, np.sign(eps)
    while abs(e) < abs(eps) - 1e-12:
        if step < 1e-4:
            raise RuntimeError(f"axial branch: continuation stalls at eps = {e:.4f}")
        target = sign * min(abs(eps), abs(e) + step)
        trial = axial_branch(float(target), harmonics, start=r)
        if trial["residual"] < 1e-11:
            r, e = trial, target
        else:
            step /= 2
    return r


# --------------------------------------------------------------- convexity
def planar_curvature(orders, coefficients, theta):
    """Curvature of the curve r = sum_i coefficients[i] cos(orders[i] theta)."""
    n, a = np.asarray(orders, float), np.asarray(coefficients)
    ang = np.outer(theta, n)
    r = np.cos(ang) @ a
    r1 = -np.sin(ang) @ (a * n)
    r2 = -np.cos(ang) @ (a * n ** 2)
    return (r ** 2 + 2 * r1 ** 2 - r * r2) / (r ** 2 + r1 ** 2) ** 1.5


def axial_curvatures(coefficients, theta):
    """Principal curvatures (meridian, parallel) of the surface of revolution
    r = rho(theta), for theta away from the poles."""
    h = 1e-4
    f = lambda t: axial_radius(coefficients, np.cos(t))
    r, r1 = f(theta), (f(theta + h) - f(theta - h)) / (2 * h)
    r2 = (f(theta + h) - 2 * r + f(theta - h)) / h ** 2
    meridian = (r ** 2 + 2 * r1 ** 2 - r * r2) / (r ** 2 + r1 ** 2) ** 1.5
    parallel = (r - r1 / np.tan(theta)) / (r * np.sqrt(r ** 2 + r1 ** 2))
    return meridian, parallel


def star_curvatures(radius, pts, h: float = 1e-3):
    """Principal curvatures of the surface r = radius(omega) in R^3 at the
    points radius(omega) omega, omega = pts (array (3, N) of unit vectors):
    the surface is the level set g = 1 of the gauge g(x) = |x| / radius(x/|x|),
    and its second fundamental form is Hess g / |grad g| on the tangent plane."""
    def g(x):
        n = np.linalg.norm(x, axis=0)
        return n / radius(x / n)
    x = pts * radius(pts)
    e = np.eye(3)
    g0 = g(x)
    grad = np.array([(g(x + h * e[i][:, None]) - g(x - h * e[i][:, None])) / (2 * h) for i in range(3)])
    H = np.empty((3, 3) + g0.shape)
    for i in range(3):
        for j in range(i, 3):
            if i == j:
                H[i, i] = (g(x + h * e[i][:, None]) - 2 * g0 + g(x - h * e[i][:, None])) / h ** 2
            else:
                H[i, j] = H[j, i] = (g(x + h * (e[i] + e[j])[:, None]) - g(x + h * (e[i] - e[j])[:, None])
                                     - g(x - h * (e[i] - e[j])[:, None]) + g(x - h * (e[i] + e[j])[:, None])) / (4 * h ** 2)
    gn = np.linalg.norm(grad, axis=0)
    nu = grad / gn
    out = np.empty((2,) + g0.shape)
    for q in range(g0.size):
        Pm = np.eye(3) - np.outer(nu[:, q], nu[:, q])
        ev = np.linalg.eigvalsh(Pm @ H[:, :, q] @ Pm / gn[q])
        ev = ev[np.argsort(np.abs(ev))][1:]          # drop the normal direction
        out[:, q] = np.sort(ev)
    return out


# ------------------------------------------------- Schiffer domain, order k^2
def first_order_shape(boundary, normal, mu: float, orders, centred: bool = False):
    """Coefficient h_2 of k^2 in the normal displacement of the boundary of a
    Schiffer domain D (eigenvalue mu), for the continuation near a critical
    sphere with body direction b = (1, 0), or for the centred continuation.

    With V = 1 - k^2 y_b^2/2 + ... (or 1 - k^2 |y|^2/(2d) at the centre, d = 2),
    w = w_0 + k^2 w_2, where (Delta + mu) w_2 = 1 + mu y_b^2/2 (or 1 + mu |y|^2/4)
    in D and w_2 = 0 on the boundary, and h_2 = (d w_2/d nu)/mu.

    boundary, normal: complex arrays (points and unit outward normals).
    orders: angular orders n of the solutions J_n(sqrt(mu) r) cos(n theta) used.
    Returns (h_2, relative boundary residual)."""
    x, y = boundary.real, boundary.imag
    r, th = np.abs(boundary), np.angle(boundary)
    s = np.sqrt(mu)
    if centred:
        wp = (x ** 2 + y ** 2) / 4
        gp = np.stack([x / 2, y / 2])
    else:
        wp = x ** 2 / 2
        gp = np.stack([x, 0 * y])
    cols, grads = [], []
    for n in orders:
        jn, djn = special.jv(n, s * r), s * special.jvp(n, s * r)
        nrm = np.max(np.abs(jn))
        f = jn * np.cos(n * th) / nrm
        fr = djn * np.cos(n * th) / nrm
        ft = -n * jn * np.sin(n * th) / nrm / r
        cols.append(f)
        grads.append(np.stack([fr * np.cos(th) - ft * np.sin(th),
                               fr * np.sin(th) + ft * np.cos(th)]))
    A = np.array(cols).T
    coef, *_ = np.linalg.lstsq(A, -wp, rcond=None)
    resid = np.max(np.abs(A @ coef + wp)) / np.max(np.abs(wp))
    grad = gp + np.tensordot(coef, np.array(grads), axes=1)
    h2 = (grad[0] * normal.real + grad[1] * normal.imag) / mu
    return h2, float(resid)


def tenfold_boundary(p, npts: int = 2000):
    """Boundary of the tenfold domain from the coefficients p_j of P'.
    Returns conformal angles t, points P(e^{it}), unit outward normals."""
    t = 2 * np.pi * np.arange(npts) / npts
    w = np.exp(1j * t)
    P = sum(pj * w ** (10 * j + 1) / (10 * j + 1) for j, pj in enumerate(p))
    dP = sum(pj * w ** (10 * j) for j, pj in enumerate(p))
    normal = w * dP / np.abs(dP)
    return t, P, normal


def schiffer_function_check(boundary, normal, orders):
    """Fit phi = sum a_n J_n(r) cos(n theta) to phi = 1 on the boundary and
    return max |d phi/d nu| there (it vanishes for a Schiffer domain)."""
    r, th = np.abs(boundary), np.angle(boundary)
    cols, dn = [], []
    for n in orders:
        jn, djn = special.jv(n, r), special.jvp(n, r)
        nrm = np.max(np.abs(jn))
        cols.append(jn * np.cos(n * th) / nrm)
        fr = djn * np.cos(n * th) / nrm
        ft = -n * jn * np.sin(n * th) / nrm / r
        gx = fr * np.cos(th) - ft * np.sin(th)
        gy = fr * np.sin(th) + ft * np.cos(th)
        dn.append(gx * normal.real + gy * normal.imag)
    A = np.array(cols).T
    coef, *_ = np.linalg.lstsq(A, np.ones(len(r)), rcond=None)
    return float(np.max(np.abs(A @ coef - 1))), float(np.max(np.abs(np.array(dn).T @ coef)))


def tenfold_coefficients(path):
    """The 31 coefficients p_j (hexadecimal doubles, one per line)."""
    with open(path) as f:
        return [float.fromhex(tok) for tok in f.read().split()]


def boundary_integral(values, p, npts):
    """Integral over the boundary of the tenfold domain of a function sampled
    at the points of tenfold_boundary (trapezoidal rule in the conformal angle)."""
    t = 2 * np.pi * np.arange(npts) / npts
    w = np.exp(1j * t)
    speed = np.abs(sum(pj * w ** (10 * j) for j, pj in enumerate(p)))
    return float(np.sum(values * speed) * 2 * np.pi / npts)


def tenfold_area(p):
    """Area of the tenfold domain: pi sum_j p_j^2 / (10 j + 1)."""
    return float(np.pi * sum(pj ** 2 / (10 * j + 1) for j, pj in enumerate(p)))
