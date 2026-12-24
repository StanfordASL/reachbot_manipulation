"""Run the authors' planners without MOSEK.

Both stance planners are mixed-integer linear programs and call
``problem.solve(solver=cp.MOSEK)``. ``install`` wraps ``cvxpy.Problem.solve`` so that
only those calls go to a free MILP solver; the ECOS calls of the tension planners
are left alone. No upstream file is changed.
"""

import cvxpy as cp

_original_solve = cp.Problem.solve
GAP = 1e-6


def solver_options(name, time_limit, threads):
    """Options for one of the free solvers (tight gap, so the optimum is proven)."""
    if name == "HIGHS":
        return {
            "solver": cp.HIGHS,
            "mip_rel_gap": GAP,
            "time_limit": float(time_limit),
            "threads": threads,
        }
    if name == "SCIP":
        return {
            "solver": cp.SCIP,
            "scip_params": {"limits/gap": GAP, "limits/time": float(time_limit)},
        }
    raise ValueError(f"Unknown solver {name}")


def install(name="HIGHS", time_limit=3600, threads=2):
    """Send every MOSEK call to the named free solver."""

    def solve(self, *args, **kwargs):
        if kwargs.get("solver") == cp.MOSEK:
            kwargs.pop("solver")
            kwargs.update(solver_options(name, time_limit, threads))
        return _original_solve(self, *args, **kwargs)

    cp.Problem.solve = solve
