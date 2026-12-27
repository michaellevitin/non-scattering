"""Registry of checks and the report written by the driver.

Every inequality used in a proof is recorded as one Check.  A check is
either PASS, FAIL or PENDING (its input data are not available).  Values are
stored as strings holding exact rationals or decimal enclosures, so that the
report can be compared line by line with an independent implementation.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from fractions import Fraction

PASS, FAIL, PENDING = "PASS", "FAIL", "PENDING"


def show(x, digits: int = 12) -> str:
    """Readable form of a number: decimal for rationals, str() otherwise."""
    if isinstance(x, Fraction):
        if x.denominator == 1:
            return str(x.numerator)
        return f"{float(x):.{digits}g}"
    return str(x)


@dataclass
class Check:
    ident: str            # e.g. "geometry.J4.lower"
    prop: str             # current label of the statement in the paper (lib/labels.py)
    section: str          # current label of the section of the supplement (lib/labels.py)
    statement: str        # the inequality, in words or formulae
    status: str
    value: str = ""       # verified enclosure or quantity
    bound: str = ""       # what it is compared with
    note: str = ""


@dataclass
class Report:
    checks: list = field(default_factory=list)

    def add(self, ident, prop, section, statement, ok, value="", bound="", note=""):
        status = PASS if ok else FAIL
        self.checks.append(Check(ident, prop, section, statement, status,
                                 str(value), str(bound), note))
        return ok

    def pending(self, ident, prop, section, statement, needs):
        """A check which is not verified yet; `needs` says what is missing
        (a data file, or "implementation")."""
        note = "not implemented yet" if needs == "implementation" else "needs " + needs
        self.checks.append(Check(ident, prop, section, statement, PENDING, note=note))

    def extend(self, other: "Report"):
        self.checks.extend(other.checks)

    def count(self, status):
        return sum(c.status == status for c in self.checks)

    @property
    def ok(self):
        return self.count(FAIL) == 0

    def text(self) -> str:
        lines = []
        for c in self.checks:
            lines.append(f"[{c.status:7}] {c.ident:28} {c.prop:9} {c.statement}")
            if c.value or c.bound:
                lines.append(f"{'':10}value: {c.value}   bound: {c.bound}")
            if c.note:
                lines.append(f"{'':10}{c.note}")
        lines.append("")
        lines.append(f"{self.count(PASS)} passed, {self.count(FAIL)} failed, "
                     f"{self.count(PENDING)} pending")
        return "\n".join(lines)

    def write_json(self, path):
        with open(path, "w") as f:
            json.dump([asdict(c) for c in self.checks], f, indent=1)
