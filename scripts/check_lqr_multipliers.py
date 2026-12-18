"""Record the LQR multiplier check at several mesh sizes.

Solves the scalar LQR test problem of tests/test_lqr_multipliers.py at
N = 200, 400, 800, 1600 and records the maximum relative error between the
solver's defect multipliers and the Riccati costate.

Reads:  nothing from results/ (uses the helpers in tests/)
Writes: results/lqr_multiplier_check.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))

from test_lqr_multipliers import multiplier_error  # noqa: E402

MESHES = [200, 400, 800, 1600]


def main():
    errors = {str(N): multiplier_error(N) for N in MESHES}
    for N, err in errors.items():
        print(f"N = {N:>4s}: max relative error = {err:.3e}")
    out = {
        "description": "Scalar finite-horizon LQR: max over intervals of"
                       " |lambda_k + p_classic(t_mid)| / max |p_classic|,"
                       " with p_classic from the Riccati ODE",
        "max_relative_error": errors,
    }
    path = REPO / "results" / "lqr_multiplier_check.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[ok] wrote {path.relative_to(REPO)}")


if __name__ == "__main__":
    main()
