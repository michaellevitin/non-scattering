"""Run every check and write report.txt and report.json.

    python run_all.py [--quick]

--quick skips the eigenvalue counts for the tenfold domain, which take about
five minutes.  Exit status 0 if no check fails.  PENDING checks (missing input data) do not
count as failures but are listed at the end.
"""
from __future__ import annotations

import sys

import flint

import geometry
import spectrum
import centred
import offcentre
from lib import data
from lib.report import Report, PENDING


def main() -> int:
    rep = Report()
    rep.extend(geometry.run())
    rep.extend(spectrum.run(quick="--quick" in sys.argv[1:]))
    rep.extend(centred.run())
    rep.extend(offcentre.run())
    import numpy
    head = [f"python {sys.version.split()[0]}, python-flint {flint.__version__}, "
            f"numpy {numpy.__version__}"]
    for name in data.FILES:
        head.append(f"data/{name}: " + (data.sha256(name) if data.available(name) else "MISSING"))
    body = rep.text()
    with open("report.txt", "w") as f:
        f.write("\n".join(head) + "\n\n" + body + "\n")
    rep.write_json("report.json")
    print("\n".join(head) + "\n")
    print(body)
    todo = [c.ident for c in rep.checks if c.status == PENDING]
    if todo:
        print("\npending:", ", ".join(todo))
    return 0 if rep.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
