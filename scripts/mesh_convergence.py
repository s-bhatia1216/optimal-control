"""Summarize how the objective changes with mesh size.

Collects the objective J at each N for the five cases and counts the
significant digits on which the coarsest (N = 360) and finest (N = 2880)
values agree. No solves are run.

Reads:  results/<case>/refinement.json
Writes: results/mesh_convergence.json
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CASES = ["nominal", "s1_uniform", "s1_apogee", "s2_uniform", "s2_apogee"]


def agreeing_digits(a: float, b: float, max_digits: int = 15) -> int:
    """Largest d such that a and b are equal when rounded to every number
    of significant digits up to d."""
    d = 0
    while d < max_digits and f"{a:.{d}e}" == f"{b:.{d}e}":
        d += 1          # the format .{d}e carries d + 1 significant digits
    return d


def main():
    cases = {}
    for case in CASES:
        rows = json.loads(
            (REPO / "results" / case / "refinement.json").read_text())
        J = {int(r["N"]): r["J_weighted_Mbit"] for r in rows}
        n_lo, n_hi = min(J), max(J)
        cases[case] = {
            "J_weighted_Mbit": {str(N): J[N] for N in sorted(J)},
            "rel_change_coarsest_to_finest": abs(J[n_hi] - J[n_lo]) / abs(J[n_hi]),
            "agreeing_significant_digits": agreeing_digits(J[n_lo], J[n_hi]),
        }
        print(f"{case:11s} " + "  ".join(f"{J[N]:.7f}" for N in sorted(J))
              + f"   digits: {cases[case]['agreeing_significant_digits']}")
    out = {
        "description": "Objective J at each mesh size N, and the number of"
                       " significant digits on which N = 360 and N = 2880"
                       " agree after rounding",
        "cases": cases,
    }
    path = REPO / "results" / "mesh_convergence.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[ok] wrote {path.relative_to(REPO)}")


if __name__ == "__main__":
    main()
