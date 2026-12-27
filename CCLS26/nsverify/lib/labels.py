"""Labels of the statements in the paper and of the sections of its
supplement.

This is the only file which refers to them by number.  The modules, the
identifiers of the checks and the file names use the descriptive keys on the
left; the report prints the current labels on the right.  If the paper is
renumbered, edit this file only.

Paper: F. Cakoni, M. J. Colbrook, M. Levitin and G. Stepaniants, "Families of
non-spherical non-scattering domains in every dimension" (2026), and its
supplement, "Computer-assisted estimates for the tenfold planar Schiffer
domain".
"""

# statements of the paper (the propositions of the appendix
# "Computer-assisted estimates for the tenfold domain")
STATEMENT = {
    "geometry": "B.1",                 # geometry of the tenfold domain
    "geometry.radii": "B.1(i)",        # radial bounds, star-shapedness
    "geometry.bessel": "B.1(ii)",      # J_4 on the radial interval, m_3
    "geometry.nonconvex": "B.1(iii)",  # the domain is not convex
    "spectrum": "B.2",                 # Dirichlet spectrum near one
    "spectrum.multiplicity": "B.2(i)",  # multiplicity at most three
    "spectrum.gap": "B.2(ii)",         # spectral gap
    "centred": "B.3",                  # centred continuation
    "offcentre": "B.4",                # continuation near the critical circles
    "offcentre.placement": "B.4(i)",   # bounds on the placement and the map
    "offcentre.geometry": "B.4(ii)",   # disjoint closures, non-convexity
    "offcentre.moment": "B.4(iii)",    # monotonicity of the cubic moment
}

# sections of the supplement
SECTION = {
    "centred": "S2",        # a centred continuation of the tenfold domain
    "counts": "S3.1",       # spectral counts
    "radial": "S3.2",       # radial enclosures for the cubic coefficient
    "offcentre": "S4",      # effective bounds near the critical circles
    "reference": "S4.1",    # bounds on the reference map and field
    "linear": "S4.2",       # the linearised equations on the disk
    "nonlinear": "S4.3",    # the nonlinear equations
    "moment": "S4.4",       # a uniform bound for the moment remainder
}


def statement(key: str) -> str:
    return STATEMENT[key]


def section(key: str) -> str:
    return SECTION[key]
