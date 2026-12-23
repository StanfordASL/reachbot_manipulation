"""Shared set-up: the environment and constants of scripts/disturbances.py."""

import cvxpy as cp
import numpy as np
from scipy.spatial import ConvexHull

from reachbot_manipulation.config.reachbot_config import (
    LOCAL_CABLE_POSITIONS,
    LOCAL_CONE_NORMALS,
    MAX_BOOM_SHOULDER_TORQUE,
    MAX_TENSION,
)
from reachbot_manipulation.core.env import EnvConfig, Environment
from reachbot_manipulation.geometry.workspaces import (
    discretized_workspace,
    static_equilibrium_workspace,
)
from reachbot_manipulation.optimization.naive_planner import NaivePlanner
from reachbot_manipulation.optimization.stance_planner import StancePlanner

MASS = 10
G = 3.71
IDENTITY = np.array([0, 0, 0, 1])
ORIGIN = np.array([0, 0, 0, 0, 0, 0, 1])
WEIGHT_WRENCH = np.array([0, 0, MASS * G, 0, 0, 0])


def make_env(seed=0, n_sites=20, length=40):
    """Random lava-tube environment, as in the authors' scripts (default length 40 m)."""
    rng = np.random.default_rng(seed)
    return Environment.from_config(EnvConfig(n_sites=n_sites, length=length, rng=rng))


def site_positions(env):
    """Grasp site positions, shape (n_sites, 3)."""
    return np.array([site.position for site in env.sites])


def naive_planner(sites, wrench=WEIGHT_WRENCH, pose=ORIGIN):
    """The authors' naive baseline."""
    return NaivePlanner(
        pose[:3],
        pose[3:],
        LOCAL_CABLE_POSITIONS,
        sites,
        LOCAL_CONE_NORMALS,
        np.pi / 2,
        wrench,
        MAX_TENSION,
        verbose=False,
    )


def stance_planner(
    sites, wrenches=WEIGHT_WRENCH, poses=ORIGIN, stdevs=None, max_tension=MAX_TENSION
):
    """The authors' optimal stance planner."""
    return StancePlanner(
        poses,
        LOCAL_CABLE_POSITIONS,
        sites,
        LOCAL_CONE_NORMALS,
        np.pi / 2,
        wrenches,
        max_tension,
        task_stdevs=stdevs,
        verbose=False,
    )


def objective_of(planner, assignment):
    """Best objective of a planner for a fixed stance (an LP); None if infeasible."""
    fixed = np.zeros((planner.n_cables, planner.n_sites))
    fixed[np.arange(planner.n_cables), assignment] = 1
    prob = cp.Problem(
        planner.prob.objective,
        planner.prob.constraints + [planner.assignments == fixed],
    )
    # Boolean variables make this formally a MILP, solved at the root node
    prob.solve(solver=cp.HIGHS, threads=2)  # HiGHS keeps one thread count per process
    return prob.value if prob.status == cp.OPTIMAL else None


def workspace(end_points, booms):
    """Feasible points of a 1 m grid that covers the tube section (Fig. 6)."""
    grid = discretized_workspace([(-10, 10)] * 3, 1)
    return static_equilibrium_workspace(
        grid,
        MASS,
        (0, 0, -G),
        LOCAL_CABLE_POSITIONS,
        end_points,
        IDENTITY,
        MAX_TENSION,
        MAX_BOOM_SHOULDER_TORQUE if booms else 0,
    )


def inside_tube(points, radius=10):
    """Grid points inside the lava tube, whose axis is x."""
    return points[np.hypot(points[:, 1], points[:, 2]) <= radius]


def volume(points):
    """Convex hull volume, the measure that gives the numbers of Fig. 6."""
    return ConvexHull(points).volume


def iou(a, b):
    """Overlap of two sets of grid points."""
    set_a = {tuple(p) for p in np.rint(a).astype(int)}
    set_b = {tuple(p) for p in np.rint(b).astype(int)}
    return len(set_a & set_b) / len(set_a | set_b)
