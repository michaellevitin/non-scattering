# non-scattering

Programs, data and supplementary material for two papers on non-scattering
domains:

* **[CL26]** [Fioralba Cakoni](https://sites.math.rutgers.edu/~fc292) and [Michael Levitin](https://www.michaellevitin.net), [*A family of homogeneous convex non-scattering domains with analytic non-circular boundaries*](https://michaellevitin.net/papers.html#non-scattering) (2026), in the folder [`CL26`](CL26);
* **[CCLS26]** [Fioralba Cakoni](https://sites.math.rutgers.edu/~fc292), [Matthew J. Colbrook](https://www.damtp.cam.ac.uk/user/mjc249/home.html), [Michael Levitin](https://www.michaellevitin.net) and [George Stepaniants](https://georgestepaniants.com/), [*Families of non-spherical non-scattering domains in every dimension*](https://michaellevitin.net/papers.html#non-scattering-2) (2026), in the folder [`CCLS26`](CCLS26).

The same files are available at
[michaellevitin.net/non-scattering.html](https://michaellevitin.net/non-scattering.html).

    CL26/                     scripts for [CL26]
    CCLS26/
        CCLS-supplement-v1.pdf    supplement to [CCLS26]
        nsverify/                 programs for the computer-assisted estimates
            run_all.py, geometry.py, spectrum.py, centred.py, offcentre.py
            lib/                  shared code
            data/                 input data
            report.txt, report.json   output of the computations
        figures/                  scripts, data and pictures for the figures
            make_figures.py, nsfig.py, label_curves.py
            data/

## CL26: scripts for the paper of Cakoni and Levitin

* Python script, written by Claude: [nonscattering_branch.py](CL26/nonscattering_branch.py)
* Mathematica .wl package: [nonscattering_branch.wl](CL26/nonscattering_branch.wl)
* Main Mathematica notebook: [run_nonscattering.nb](CL26/run_nonscattering.nb)
* Output of the computations as .csv file: [nonscattering_branch.csv](CL26/nonscattering_branch.csv)

## CCLS26: supplement, programs and figures for the paper of Cakoni, Colbrook, Levitin and Stepaniants

### Supplement

[*Computer-assisted estimates for the tenfold planar Schiffer domain*](CCLS26/CCLS-supplement-v1.pdf):
proofs of the computer-assisted estimates stated in Appendix B of the paper.

### Programs for the computer-assisted estimates: [`CCLS26/nsverify`](CCLS26/nsverify)

Python programs, written by Claude Fable 5.2. They verify the four
propositions of the appendix "Computer-assisted estimates for the tenfold
domain" of the paper, which are proved in the supplement. File names in this
section are relative to `CCLS26/nsverify`.

The names of the files and of the checks describe what is verified and do
not contain the numbers of statements or sections. The current numbers are
kept in one place, `lib/labels.py`, from which the report takes them; they
are also listed in the table below. If the paper is renumbered, only that
file and the tables of this README change.

    cd CCLS26/nsverify
    python run_all.py            # everything, about five minutes
    python run_all.py --quick    # skips the eigenvalue counts

The driver writes `report.txt` and `report.json` and exits with status 0 if
no check fails.

#### Layout

| File | What it verifies | Statement (now) | Supplement (now) |
|---|---|---|---|
| `geometry.py` | geometry of the tenfold domain: radii, star-shapedness, J_4, m_3, non-convexity | Proposition B.1 | S3.2, end of S4.3 |
| `spectrum.py` | Dirichlet spectrum near one: multiplicity of the eigenvalue 1, spectral gap | Proposition B.2 | S3.1, S4.1 |
| `centred.py` | centred continuation, sigma >= 1e12 | Proposition B.3 | S2 |
| `offcentre.py` | continuation near the critical circles, sigma >= 1e22 | Proposition B.4 | S4.1-S4.4 |
| `run_all.py` | driver | | |
| `lib/labels.py` | current numbers of the statements and sections (the only place where they appear in the code) | | |
| `lib/report.py` | registry of checks | | |
| `lib/data.py` | input file, loader returning exact rationals, hash | | |
| `lib/bessel.py` | rational and ball enclosures of J_n | | |
| `lib/disk.py` | disk polynomials and multiplication by z | | |
| `lib/tenfold_spectrum.py` | comparison matrices and certified inertia | | |

#### Status

All four propositions are verified: every scalar inequality stated in the
supplement is checked by this code (118 checks).

| Statement | Module | Checks |
|---|---|---|
| geometry: radial bounds, star-shapedness, J_4, m_3, non-convexity | `geometry.py` | 17 |
| multiplicity at most three: constants, comparison shifts, inertia counts | `spectrum.py` | 17 |
| spectral gap 0.000079 | `spectrum.py` | 5 |
| centred continuation, sigma >= 1e12 | `centred.py` | 19 |
| continuation near the critical circles, sigma >= 1e22 | `offcentre.py` | 60 (reference 7, inverse 20, nonlinear 14, geometry 7, moment 12) |

What "verified" covers. The supplement derives each estimate analytically
and reduces it to inequalities between explicit constants; the code checks
those inequalities, and for the geometry and the spectrum also computes the
quantities from the data. It does not check the analytic derivations themselves, and it
takes the constants quoted from Colbrook-Stepaniants as given.

In a few places the supplement states a bound without listing the
arithmetic behind it. There the inequality was reconstructed from the
surrounding derivation, and the reconstruction should be read against the
text: `offcentre.nl.D1` (bound for D_1 + z), `offcentre.nl.Fs`,
`offcentre.nl.xi`, `offcentre.mom.U` and `offcentre.mom.dxi` (pointwise
bounds for U, its gradient and for xi), `offcentre.inv.Z` (solution of the
implicit inequality for ||Z||_Y), `offcentre.inv.Ta`.

#### Input data

`data/tenfold_map.hex`: the 31 dyadic centre
coefficients of the derivative of the conformal map, from the archive of
Colbrook-Stepaniants. `run_all.py` prints its SHA-256 hash.

#### Constants taken from the literature

All from Colbrook-Stepaniants.

| Constant | Meaning | Source there |
|---|---|---|
| eta_p = 1.565e-8 | distance from the exact derivative to the centre polynomial | (69)-(70), Appendix A.1 |
| 1e-6 | distance from the exact solution to the numerical centre in the X norm | Theorem 3.2 |
| \|A\| < 1135 | norm of the approximate inverse | Proposition 3.1, Table 2 |
| Y = 1.59e-10 | defect of the centre | Theorem 3.2, Table 2 |
| P < 54.538 | norm of p at the centre (rechecked here from the coefficients) | Table 2 |
| W < 31.591 | norm of 1 + Kg at the centre | Table 2 |
| Z_g = 0.169, Z_p = 0.621 | column bounds for DT_0 at the centre | (50), (53), (54), (56), (58) |

#### Conventions

* Every inequality used in a proof is one named check (`geometry.J4.lower`,
  `spectrum.char.0`, ...) with the verified value and the bound it is
  compared with, and with the current numbers of the statement and of the
  section of the supplement. `report.json` lists them all, so that a second implementation (for
  example in Mathematica with `CenteredInterval`) can be compared check by
  check.
* Exact rational arithmetic (`fractions.Fraction`) is used where the
  supplement asks for it, and ball arithmetic (Arb, through python-flint)
  elsewhere.
* Ball arithmetic is also used for three sums with a logarithm or a square
  root in `offcentre.py`.
* Floating point enters in two places only, both in the eigenvalue counts.
  (1) The matrix of p_18 in the disk-polynomial bases is assembled in double
  precision; an a priori rounding bound (see
  `tenfold_spectrum.error_budget`) is included in the comparison shifts,
  and its Gram matrix is then enclosed in ball arithmetic. This assumes
  IEEE-754 double precision with rounding to nearest. (2) numpy proposes an
  approximate eigenvector matrix; nothing about it is trusted, and the
  inertia is certified in ball arithmetic from it.
* Checks are explicit; nothing relies on `assert`, so `python -O` is safe.
* A check that is not implemented, or whose data are missing, is reported
  as PENDING, never as passed.

#### Requirements

Python 3.10 or later, python-flint and numpy (tested with python 3.13,
python-flint 0.9.0, numpy 2.5.3).

### Figures: [`CCLS26/figures`](CCLS26/figures)

Scripts and data for the figures of the paper. File names in this section
are relative to `CCLS26/figures`.

Everything in this folder is an
illustration computed in double precision; nothing is used in a proof, and
nothing depends on the verification package `nsverify`.

The names of the files describe what is drawn and do not contain the numbers
of figures or statements; the current numbers are listed in the two tables
below ("Pictures and their data" and "Statements of the paper referred to
below"). The LaTeX file of the paper expects this folder next to it as
`figures/`.

    cd CCLS26/figures
    python make_figures.py            # all pictures and data, about two minutes
    python make_figures.py planar     # or: cube, axial, tenfold
    python label_curves.py            # then: the five curve panels with labelled axes

Needs numpy, scipy, matplotlib (and LaTeX for `label_curves.py`). `nsfig.py` contains the computations,
`make_figures.py` the drawing and the export; the parameters (which m, which
eps, which k) are the constants at the top of `make_figures.py`.

#### Pictures and their data

Each picture is a `.pdf` with a `.png` copy.

| picture | in the paper (now) | what is drawn | data |
|---|---|---|---|
| `tenfold_offcentre_domain` | Fig. 1, left | tenfold Schiffer domain D (dashed) and the curve `y + k^2 h_2(y) nu(y)` with `k = 0.05` (solid), centre near a critical circle, body direction `b = (1,0)` (wave centre far to the left) | `data/tenfold.csv/.json` |
| `tenfold_offcentre_difference` | Fig. 1, right | `h_2` against the polar angle of the boundary point | column `h2_offcentre` |
| `planar_m4_domain` | Fig. 2, left | curve `r = rho(theta)`, `rho = 1 + eps cos(4 theta) + ...`, `eps = 0.05` (solid), unit circle (dashed) | `data/planar_m4.csv/.json` |
| `planar_m4_difference` | Fig. 2, right | `rho(theta) - 1` for `0 <= theta <= 2 pi` | column `difference` |
| `cube_plus`, `cube_minus` | Fig. 3 | surface `r = rho(omega)` in R^3, symmetry of the cube, `eps = +0.2` and `eps = -0.2`, coloured by `rho - 1` | `data/cube_plus.csv/.json`, `data/cube_minus.csv/.json` |
| `quadrupole3d_surface` | Fig. 4, left | body of revolution `r = rho(theta)` in R^3, `rho = 1 + eps P_2(cos theta) + ...`, `eps = 0.06`, axis vertical, coloured by `rho - 1` | `data/quadrupole3d.csv/.json` |
| `quadrupole3d_difference` | Fig. 4, right | `rho - 1` against the angle from the axis, `0 <= theta <= pi` | column `difference` |

#### Labelled axes

`make_figures.py` writes all pictures without text. `label_curves.py` then
redraws the five curve panels (`planar_m4_domain`,
`planar_m4_difference`, `tenfold_offcentre_domain`,
`tenfold_offcentre_difference`, `quadrupole3d_difference`) with labelled
axes, overwriting the files of the same names; nothing is recomputed, the
curves are read from `data/planar_m4.json`, `data/quadrupole3d.json` and
`data/tenfold.csv`. Each panel is drawn at exactly the width at which the
paper includes it (`.36`, `.54`, `.5` of `\linewidth` = 15 cm), so that it
is not rescaled and the labels are 8 pt. The text is set by pdflatex with
the preamble of the paper (`ebgaramond`, `newtxmath`) through matplotlib's
pgf backend; `python label_curves.py --notex` uses matplotlib's own fonts.

The axes pass through the origin and end in arrowheads, and every label is
upright and stands at the tip of its axis: `x_1, x_2` for the planar branch,
the coordinates `y_1, y_2` of the body for the tenfold domain (b_* along the
positive `y_1`-axis), and the angle `theta` against `rho_eps - 1` or `h_2` in
the graphs. In the domain panels each axis has one mark on either side of the
origin (at 1 for the planar branch, at 40 for the tenfold domain). In the graphs the marks on the
horizontal axis are at the multiples of `pi/2`; a mark is labelled below the
axis, or above it if the curve would run through the label, and on a white
ground below the axis if there is no room on either side (this happens only
for `h_2` of the tenfold domain, where the ground hides a short piece of the curve at
each of the four labels). Running `make_figures.py` again restores the
unlabelled versions. The surfaces are not touched.

Conventions: in the unlabelled difference pictures the horizontal line is
the zero level and the short marks are at the multiples of `pi/2`. On the coloured
surfaces blue means `rho < 1`, grey `rho = 1`, red `rho > 1`; full colour
corresponds to `|rho - 1| = colour_range` (in the `.json` file; the two cubes
share one range), and the colour is darkened a little by the shading. The
thin curves on the surfaces are the sections by the coordinate planes.

Each `.csv` is plain: one header line with the column names, then numbers;
the `.txt` file of the same name says what the columns are. Each `.json` has
the parameters, the coefficients from which the curve or surface can be
rebuilt exactly, and the numerical checks listed below.
`data/tenfold_map.hex` is the input (the 31 coefficients of the conformal
map, as in `nsverify`).

Reading the data:

    (* Mathematica *)
    d = Import["data/planar_m4.csv", "Data"];           (* first row: column names *)
    ListLinePlot[Rest[d][[All, {1, 3}]]]                (* theta, rho - 1 *)
    par = Import["data/planar_m4.json", "RawJSON"];
    rho[t_] := par["coefficients"] . Cos[par["orders"] t];
    PolarPlot[rho[t], {t, 0, 2 Pi}]

    cube = Import["data/cube_plus.json", "RawJSON"];
    poly = cube["polynomial"] .
       ((x^4 + y^4 + z^4)^#[[1]] (x y z)^(2 #[[2]]) & /@ cube["exponents"]);
    SphericalPlot3D[poly /. {x -> Sin[t] Cos[p], y -> Sin[t] Sin[p], z -> Cos[t]},
       {t, 0, Pi}, {p, 0, 2 Pi}]

    q = Import["data/quadrupole3d.json", "RawJSON"];
    rhoq[t_] := q["coefficients"] . (LegendreP[#, Cos[t]] & /@ q["degrees"]);
    RevolutionPlot3D[{rhoq[t] Sin[t], rhoq[t] Cos[t]}, {t, 0, Pi}]

    # Python
    import numpy as np
    d = np.genfromtxt("data/tenfold.csv", delimiter=",", names=True)
    # d["polar_angle"], d["h2_offcentre"], ...

#### Statements of the paper referred to below

| below | in the paper (now) |
|---|---|
| the bifurcation theorem | Theorem 1.6 |
| the moment identities | (3.19), from Lemma 2.1 |
| the slope formula; the second-order radius | Proposition 3.8 (i); (iii) |
| the planar second-order formula, `c_m` | Proposition 3.9 |
| the leading boundary deformation `h_2` | Proposition 4.10 |
| the theorem on the tenfold family | Theorem 6.3 |

#### What is computed

**Branches from the ball (the bifurcation theorem).** In the variable `y = x/k` the domain
is `{r < rho(omega)}` with local wave numbers `(k, kappa)`, `sigma = kappa^2/k^2`,
and the normalisation of the paper: mean of `rho` equal to 1, coefficient of
`Y` equal to `eps`, where

- plane: `Y = cos(m theta)`;
- R^3, case (a): `Y = (3 omega_1^2 - 1)/2 = P_2(cos theta)`;
- R^3, case (c): `Y = x^4 + y^4 + z^4 - 3/5`.

The unknowns are the remaining symmetric harmonics of `rho` (`cos(j m theta)`,
`2 <= j <= 16`; `P_2j(cos theta)`, `2 <= j <= 30`; cubic harmonics of degrees
6, 8, 10, 12, 12) and `k`, `kappa`; the equations are the moment identities
of the paper,

    < Z F_l(rho; k, kappa) > = 0,   F_l(rho; k, kappa) = int_0^rho r^(d-1) J_0(k r) J_l(kappa r) dr,

(`J`: Bessel functions for d = 2, spherical Bessel functions for d = 3),
for the same harmonics `Z`, solved by Newton's method starting from
`(k_*, kappa_*)`. The physical domain is `k` times larger.

**Tenfold domain (the leading boundary deformation, and the theorem on the
tenfold family).** For the continuation with
`kappa^2 = mu = 1`, the normal displacement is `h = k^2 h_2 + O(k^3)` with
`h_2 = (d w_2 / d nu) / mu`, where

    (Delta + mu) w_2 = 1 + mu y_b^2 / 2   in D,     w_2 = 0 on the boundary

near a critical circle (`y_b = y . b`), and with `|y|^2/4` in place of
`y_b^2/2` for the centred family. `w_2` is a particular solution plus a
combination of `J_n(r) cos(n theta)`, `n = 0, 2, 8 mod 10` (`n = 0 mod 10`
for the centred family), `n <= 300`, fitted on the boundary by least squares.

The curve drawn for `k = 0.05` is this first-order approximation, chosen to
make the change visible (largest displacement about 2, radii of D between
31.0 and 33.4). The theorems of the paper concern `k <= 10^-11`, where the
domain cannot be told apart from D by eye.

#### Choice of eps

The pictures in the paper use values of `eps` for which the computed domain
is strictly convex, as the bifurcation theorem states for small `eps`; the smallest
curvature is recorded in the `.json` files (0.142 for the planar curve, 0.106
and 0.142 for the cubes, 0.890 for the body of revolution). To first order
the planar curve with m = 4 stops being convex near `eps = 0.06`, and the
cubic surfaces near `eps = 0.26` and `eps = -0.28`.

For the body of revolution the Legendre coefficients of `rho` decay more and
more slowly as `eps` grows, and stop decaying near `eps = 0.07`, where the
poles sharpen; `eps = 0.06` is the largest round value for which the series
is clearly convergent (last coefficients `2e-10`). The script refuses to draw
a picture if the last coefficients are not negligible.

#### Checks

All but the disk test are recomputed on every run and recorded in the `.json` files.

| | check | result |
|---|---|---|
| all branches | residual of the moment identities | `< 1e-14` |
| planar | `(sigma - sigma_*)/eps^2` and the coefficient of `cos(2m theta)`, extrapolated from eps = 0.01, 0.02, against `c_m` of the planar second-order formula and the coefficient `H_2m` in its proof | m = 4: 61.87540, -0.0935982 against 61.87546, -0.0935995 |
| cube | `(sigma/sigma_* - 1)/eps`, extrapolated from eps = 0.01, 0.02, against the slope formula | 0.37362 against 0.37368 |
| body of revolution | the same slope, and the coefficient of `eps^2 P_4(cos theta)`, extrapolated from eps = 0.002, 0.004, against the slope formula and the second-order radius | 0.059688 against 0.059685; 2.39800 against 2.39841 |
| tenfold | the method on the disk, where `h_2 = a_1 (1 + 2 cos 2 theta)/2` | error `1e-14` |
| tenfold | Schiffer function refitted: `phi = 1`, `d phi/d nu = 0` on the boundary | `4e-10`, `3e-9` |
| tenfold | boundary residual of `w_2` (relative) | `1e-8`, `2e-8` |
| tenfold | moment identity with the Schiffer function: `int h_2 ds = |D|` | 3256.712275 = 3256.712275 for both families |
