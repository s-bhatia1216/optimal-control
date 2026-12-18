"""Record IPOPT iteration counts for every case and mesh size.

Re-runs the first solve for the five cases at N = 360, 720, 1440, 2880 with
the same solve_ocp call as scripts/run_phase2.py, and the second
(flight-like) solve at N = 2880. Iteration counts and return statuses are
read from the solver statistics, not from the log.

Reads:  configs/<case>.yaml, results/<case>/refinement.json
Writes: results/iterations.json

Each first-solve objective is compared with the value saved in
refinement.json. If any differs by more than 1e-9 relative, the script
stops without writing anything.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matrix_ocp.direct as direct
from matrix_ocp.orbit import OrbitTimeline
from matrix_ocp.params import Params

REPO = Path(__file__).resolve().parents[1]
CASES = ["nominal", "s1_uniform", "s1_apogee", "s2_uniform", "s2_apogee"]
MESHES = [360, 720, 1440, 2880]
REL_TOL = 1e-9

# Every IPOPT call in matrix_ocp.direct goes through _ipopt_solve. Wrapping
# it records the solver statistics without touching the solver itself.
_stats: list[dict] = []
_ipopt_solve = direct._ipopt_solve


def _recording_solve(opti, max_iter):
    sol = _ipopt_solve(opti, max_iter)
    st = sol.stats()
    _stats.append({"iter_count": int(st["iter_count"]),
                   "return_status": st["return_status"]})
    return sol


direct._ipopt_solve = _recording_solve


def main():
    first, second, mismatches = [], [], []
    for case in CASES:
        p = Params.from_yaml(REPO / "configs" / f"{case}.yaml")
        tl = OrbitTimeline(p)
        saved = {r["N"]: r["J_weighted_Mbit"] for r in json.loads(
            (REPO / "results" / case / "refinement.json").read_text())}
        sol = None
        for N in MESHES:
            _stats.clear()
            sol = direct.solve_ocp(p, tl, N)
            assert sol["status"] == "ok", f"{case} N={N}: {sol.get('status')}"
            J = float(sol["J_weighted_Mbit"])
            rel = abs(J - saved[N]) / abs(saved[N])
            if rel > REL_TOL:
                mismatches.append((case, N, J, saved[N], rel))
            first.append({"case": case, "N": N, **_stats[0],
                          "objective_Mbit": J,
                          "saved_objective_Mbit": saved[N],
                          "objective_rel_diff": rel})
            print(f"[first]  {case:11s} N={N:5d} iter={_stats[0]['iter_count']:4d}"
                  f" J={J:.9f} rel diff={rel:.1e}")

        # Second solve at the finest mesh: stage 2a (maximize stored energy
        # at fixed science), then stage 2b (minimize stored data).
        _stats.clear()
        pol = direct.polish_solution(p, tl, sol)
        a, b = _stats
        second.append({
            "case": case, "N": MESHES[-1],
            "iter_count": a["iter_count"] + b["iter_count"],
            "stage_2a": a, "stage_2b": b,
            "objective_Mbit": float(pol["J_weighted_Mbit"]),
        })
        print(f"[second] {case:11s} N={MESHES[-1]:5d}"
              f" iter={a['iter_count']}+{b['iter_count']}")

    if mismatches:
        print("[stop] objectives differ from refinement.json; nothing written:")
        for case, N, J, J_saved, rel in mismatches:
            print(f"  {case} N={N}: {J!r} vs saved {J_saved!r} (rel {rel:.2e})")
        sys.exit(1)

    finest = [r["iter_count"] for r in first if r["N"] == MESHES[-1]]
    out = {
        "description": "IPOPT iteration counts from solver statistics;"
                       " solve_ocp called as in scripts/run_phase2.py",
        "objective_check_rel_tol": REL_TOL,
        "first_solve": first,
        "first_solve_range_all_N": [min(r["iter_count"] for r in first),
                                    max(r["iter_count"] for r in first)],
        "first_solve_range_N2880": [min(finest), max(finest)],
        "second_solve_N2880": second,
    }
    path = REPO / "results" / "iterations.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[ok] wrote {path.relative_to(REPO)}")


if __name__ == "__main__":
    main()
