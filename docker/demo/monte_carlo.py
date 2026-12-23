"""Monte-Carlo check in the manner of Fig. 7, single-pose task (own protocol).

The repository has no script for Fig. 7 and the paper does not give the variances.
Used here: the "reasonable" variances of the header of core/task.py, a 1 kg object held
at the origin, 20 sites, and the limit-surface model of core/env.py for the grasps.
"""

import json
import os
import time

import numpy as np

import common
import free_solver
from reachbot_manipulation.config.reachbot_config import (
    LOCAL_CABLE_POSITIONS,
    MAX_BOOM_SHOULDER_TORQUE,
    MAX_TENSION,
)
from reachbot_manipulation.core.task import SinglePoseTask
from reachbot_manipulation.optimization.boom_wrench_opt import (
    BoomWrenchOptimizationProblem,
)
from reachbot_manipulation.optimization.stance_planner import (
    get_world_frame_cable_start_points,
)
from reachbot_manipulation.optimization.tension_planner import TensionPlanner
from reachbot_manipulation.utils.errors import OptimizationError
from reachbot_manipulation.utils.math_utils import normalize

N_ENVS = int(os.environ.get("N_ENVS", "10"))
N_TASKS = int(os.environ.get("N_TASKS", "100"))
LENGTH = float(
    os.environ.get("TUBE_LENGTH", "20")
)  # 20 m as in Fig. 6; code default 40
WRENCH = np.array([0, 0, 11 * common.G, 0, 0, 0])
PAPER = {
    "naive_cable": "16/81/3",
    "naive_boom": "89/2/9",
    "opt_cable": "95/2/3",
    "opt_boom": "100/0/0",
}


def grasp_model(env, stance, pose):
    """Mean and standard deviation of the pull force at each attached site."""
    starts = get_world_frame_cable_start_points(
        pose[:3], pose[3:], LOCAL_CABLE_POSITIONS
    )
    pairs = []
    for start, index in zip(starts, stance):
        site = env.sites[index]
        pairs.append(site.limit_surface(normalize(start - site.position)))
    return np.array(pairs, dtype=float).T


def tensions_for(env, stance, pose, wrench, booms):
    """Planned tensions, or None when the task is geometrically infeasible."""
    ends = common.site_positions(env)[stance]
    args = (pose[:3], pose[3:], LOCAL_CABLE_POSITIONS, ends, wrench, MAX_TENSION)
    means, stdevs = grasp_model(env, stance, pose)
    if booms:
        prob = BoomWrenchOptimizationProblem(
            *args, MAX_BOOM_SHOULDER_TORQUE, verbose=False
        )
    else:
        prob = TensionPlanner(*args, means, stdevs, verbose=False)
    try:
        prob.solve()
    except OptimizationError:
        return None, means, stdevs
    return prob.optimal_tensions, means, stdevs


def main():
    free_solver.install("HIGHS", 1800)
    counts = {name: np.zeros(3, dtype=int) for name in PAPER}
    for seed in range(N_ENVS):
        env = common.make_env(seed, 20, LENGTH)
        sites = common.site_positions(env)
        stances = {}
        seconds = {}
        for kind, planner in (
            ("naive", common.naive_planner(sites, WRENCH)),
            ("opt", common.stance_planner(sites, WRENCH)),
        ):
            start = time.time()
            planner.solve()
            seconds[kind] = round(time.time() - start, 2)
            stances[kind] = [int(i) for i in planner.optimal_assignments]
        rng = np.random.default_rng(1000 + seed)
        task = SinglePoseTask(
            common.ORIGIN, WRENCH, [1, 1, 1, 0.1, 0.1, 0.1], [0.05] * 3, 0.001, rng
        )
        poses = task.sample_poses(N_TASKS)
        wrenches = task.sample_wrenches(N_TASKS)
        for pose, wrench in zip(poses, wrenches):
            noise = rng.normal(size=8)  # the same draw for all four robots
            for name, count in counts.items():
                kind, drive = name.split("_")
                tensions, means, stdevs = tensions_for(
                    env, stances[kind], pose, wrench, drive == "boom"
                )
                if tensions is None:
                    count[1] += 1
                elif np.any(tensions > means + stdevs * noise):
                    count[2] += 1
                else:
                    count[0] += 1
        shown = {name: count.tolist() for name, count in counts.items()}
        print(
            f"[mc] env {seed} stances {stances} seconds {seconds} totals {json.dumps(shown)}",
            flush=True,
        )
    total = N_ENVS * N_TASKS
    for name, count in counts.items():
        pct = "/".join(f"{100 * c / total:.1f}" for c in count)
        print(
            f"[mc] {name:12s} success/geometric/stochastic {pct} % (paper {PAPER[name]})"
        )


if __name__ == "__main__":
    main()
