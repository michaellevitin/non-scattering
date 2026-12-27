"""Input data: location, provenance, and a loader returning exact rationals.

  tenfold_map.hex   31 dyadic numbers p_0, ..., p_30: centre coefficients of
                    the derivative of the conformal map of the tenfold
                    domain, P'(w) = sum_j p_j w^(10j).  From the archive of
                    Colbrook-Stepaniants.

The hexadecimal literals are exact dyadic numbers and are read as exact
rationals.
"""
from __future__ import annotations

import hashlib
import os
from fractions import Fraction

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
FILES = ("tenfold_map.hex",)

# distance from the exact derivative p_* to the centre polynomial
# (Colbrook-Stepaniants, (69)-(70) and Appendix A.1)
ETA_P = Fraction("1.565e-8")


def path(name: str) -> str:
    return os.path.join(DATA_DIR, name)


def available(name: str = "tenfold_map.hex") -> bool:
    return os.path.isfile(path(name))


def sha256(name: str) -> str:
    h = hashlib.sha256()
    with open(path(name), "rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def tenfold_coefficients() -> list:
    """p_0, ..., p_30 as exact dyadic rationals."""
    with open(path("tenfold_map.hex")) as f:
        return [Fraction(float.fromhex(line.strip())) for line in f if line.strip()]
