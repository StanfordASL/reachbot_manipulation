"""Plan the stances stored in the authors' scripts again and compare the objectives.

Covers demo_stance.py, detachment.py and changing_task.py (Fig. 4, tasks A and B),
and times the tension planner (Table I).
"""

import os
import time

import numpy as np

import common
import free_solver
from reachbot_manipulation.config.reachbot_config import (
    LOCAL_CABLE_POSITIONS,
    MAX_TENSION,
)
from reachbot_manipulation.optimization.tension_planner import TensionPlanner
from reachbot_manipulation.scripts import changing_task, demo_stance, detachment
from reachbot_manipulation.utils.errors import OptimizationError

TASK_B = np.tile([1, 1, 3, 0.1, 0.1, 0.1], 2)


def compare(name, sites, wrench, stored, stdevs=None):
    """Print the optimum found here beside the value of the stored stance."""
    planner = common.stance_planner(sites, wrench, stdevs=stdevs)
    reference = common.objective_of(planner, stored)
    print(f"[stored] {name}: stored {stored} objective {reference}", flush=True)
    planner = common.stance_planner(sites, wrench, stdevs=stdevs)
    start = time.time()
    try:
        planner.solve()
    except OptimizationError as err:
        print(f"[stored] {name}: not proven optimal, {err}", flush=True)
        return
    found = [int(i) for i in planner.optimal_assignments]
    print(
        f"[stored] {name}: planned {found} objective {planner.prob.value} "
        f"in {time.time() - start:.1f} s",
        flush=True,
    )


def time_tension_planner(sites, stance, repeats=200):
    """Mean time of a tension planner re-solve and of the ECOS part alone."""
    planner = TensionPlanner(
        common.ORIGIN[:3],
        common.ORIGIN[3:],
        LOCAL_CABLE_POSITIONS,
        sites[stance],
        common.WEIGHT_WRENCH,
        MAX_TENSION,
        verbose=False,
    )
    planner.solve()
    wall = []
    solver = []
    for _ in range(repeats):
        start = time.perf_counter()
        planner.solve()
        wall.append(time.perf_counter() - start)
        solver.append(planner.prob.solver_stats.solve_time)
    print(
        f"[stored] tension planner: {1000 * np.mean(wall):.2f} ms per solve, "
        f"ECOS {1000 * np.mean(solver):.2f} ms (paper 1.4 ms)",
        flush=True,
    )


def main():
    free_solver.install("HIGHS", int(os.environ.get("MIP_TIME_LIMIT", "1800")))
    default = common.site_positions(common.make_env(0))
    time_tension_planner(default, demo_stance.PRECOMPUTED_ASSIGNMENTS)
    compare(
        "demo_stance",
        default,
        common.WEIGHT_WRENCH,
        demo_stance.PRECOMPUTED_ASSIGNMENTS,
    )
    compare(
        "detachment",
        common.site_positions(common.make_env(1)),
        common.WEIGHT_WRENCH,
        detachment.PRECOMPUTED_ASSIGNMENTS,
    )
    sites = common.site_positions(common.make_env(0, 30))
    zero = np.zeros(6)
    compare("task A", sites, zero, changing_task.ASSIGNMENTS_UNWEIGHTED)
    compare("task B", sites, zero, changing_task.ASSIGNMENTS_WEIGHTED, TASK_B)


if __name__ == "__main__":
    main()
