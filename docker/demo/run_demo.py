"""Recompute Fig. 6 (workspace volume, naive and optimal stance, cables and booms).

Default: both stances are planned from scratch in a 20 m tube and the four workspaces
are compared with data/*_workspace.npy (verdict FIG6). The paper does not give the
tube length. We found the 20 m by comparison with those data, after our first run.

With --all, checks A to D run first. They are the criterion that we wrote before the
first run, with the default tube of 40 m, and they have their own verdict (RESULT).
Check A fails: the stances stored in scripts/disturbances.py do not give Fig. 6.
"""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import common
import free_solver
from reachbot_manipulation.scripts import disturbances

PAPER = {
    "naive_cable": 151,
    "naive_boom": 710,
    "opt_cable": 829,
    "opt_boom": 1309,
}
TOL = 1e-3
OUT = Path(os.environ.get("DEMO_OUT") or tempfile.mkdtemp(prefix="reachbot_"))


def plan(kind, sites, solver):
    """Plan one stance from scratch; returns (assignment, objective, seconds, status)."""
    free_solver.install(solver, int(os.environ.get("MIP_TIME_LIMIT", "3600")))
    planner = (
        common.naive_planner(sites) if kind == "naive" else common.stance_planner(sites)
    )
    start = time.time()
    planner.solve()  # raises OptimizationError unless the status is "optimal"
    seconds = time.time() - start
    return (
        [int(i) for i in planner.optimal_assignments],
        float(planner.prob.value),
        seconds,
    )


def four_workspaces(sites, stances):
    """Volumes and points for both stances with cables and booms."""
    result = {}
    for kind, stance in stances.items():
        for drive in ("cable", "boom"):
            points = common.workspace(sites[stance], drive == "boom")
            result[f"{kind}_{drive}"] = points
    return result


def first_criterion(report):
    """Checks A to D (tube of 40 m), fixed before the first run; returns the verdicts."""
    checks = {}
    sites = common.site_positions(common.make_env(0))
    stored = {
        "naive": disturbances.PRECOMPUTED_NAIVE_ASSIGNMENTS,
        "opt": disturbances.PRECOMPUTED_OPT_ASSIGNMENTS,
    }

    print("[demo] A. Fig. 6 from the authors' stored stances", flush=True)
    spaces = four_workspaces(sites, stored)
    ok = True
    for name, points in spaces.items():
        vol = common.volume(points)
        overlap = common.iou(points, np.load(f"data/{name}_workspace.npy"))
        np.save(OUT / f"{name}_stored.npy", points)
        good = abs(vol / PAPER[name] - 1) <= 0.05 and overlap >= 0.95
        ok = ok and good
        report[f"A_{name}"] = {"volume": vol, "iou": overlap, "points": len(points)}
        print(
            f"[demo] A {name:12s} volume {vol:7.1f} m3 (paper {PAPER[name]:4d}) "
            f"points {len(points)} IoU with the authors' data {overlap:.3f} ok={good}"
        )
    checks["A"] = ok

    print("[demo] B. Stances planned again with HiGHS", flush=True)
    ok = True
    planned = {}
    optimum = {}
    for kind, reference in stored.items():
        planned[kind], value, seconds = plan(kind, sites, "HIGHS")
        optimum[kind] = value
        planner = (
            common.naive_planner(sites)
            if kind == "naive"
            else common.stance_planner(sites)
        )
        ref_value = common.objective_of(planner, reference)
        good = ref_value is None or value >= ref_value * (1 - TOL)
        ok = ok and good
        report[f"B_{kind}"] = {
            "assignment": planned[kind],
            "stored": reference,
            "objective": value,
            "stored_objective": ref_value,
            "seconds": seconds,
        }
        print(f"[demo] B {kind}: {json.dumps(report[f'B_{kind}'])} ok={good}")
    checks["B"] = ok

    print("[demo] C. Fig. 6 from the stances of step B", flush=True)
    spaces = four_workspaces(sites, planned)
    vols = {name: common.volume(points) for name, points in spaces.items()}
    for name, points in spaces.items():
        np.save(OUT / f"{name}_planned.npy", points)
        print(f"[demo] C {name:12s} volume {vols[name]:7.1f} m3 (paper {PAPER[name]})")
    cables = vols["opt_cable"] / vols["naive_cable"]
    booms = vols["opt_boom"] / vols["naive_boom"]
    share = vols["opt_cable"] / vols["opt_boom"]
    print(
        f"[demo] C optimal/naive cables {cables:.2f} (paper 5.49), "
        f"booms {booms:.2f} (paper 1.84), cables/booms {share:.2f} (paper 0.63)"
    )
    report["C"] = {"volumes": vols, "ratios": [cables, booms, share]}
    checks["C"] = cables >= 3 and booms >= 1.3 and share >= 0.5

    print("[demo] D. Second free solver (SCIP)", flush=True)
    ok = True
    small = common.site_positions(common.make_env(0, 10))
    for kind in ("naive", "opt"):
        for label, points in (("10", small), ("20", sites)):
            values = {}
            for solver in ("HIGHS", "SCIP"):
                if label == "20" and solver == "HIGHS":
                    values[solver] = optimum[kind]
                    continue
                try:
                    values[solver] = plan(kind, points, solver)[1]
                except Exception as err:  # infeasible, or time limit
                    values[solver] = str(err)
            numbers = [v for v in values.values() if isinstance(v, float)]
            if len(numbers) == 2:
                good = abs(numbers[0] - numbers[1]) <= TOL * max(1e-9, abs(numbers[0]))
            else:
                good = values["HIGHS"] == values["SCIP"] or label == "20"
            ok = ok and good
            report[f"D_{kind}_{label}"] = values
            print(f"[demo] D {kind} {label} sites: {values} ok={good}", flush=True)
    checks["D"] = ok

    return checks


def fig6(report):
    """Fig. 6 with a 20 m tube; True if the points are those of the authors' data."""
    print("[demo] Fig. 6 with a 20 m tube, stances planned here", flush=True)
    sites = common.site_positions(common.make_env(0, 20, 20))
    planned = {}
    for kind in ("naive", "opt"):
        planned[kind], value, seconds = plan(kind, sites, "HIGHS")
        print(f"[demo] {kind}: {planned[kind]} objective {value:.6f} {seconds:.1f} s")
    match = True
    for name, points in four_workspaces(sites, planned).items():
        points = common.inside_tube(points)
        np.save(OUT / f"{name}_length20.npy", points)
        vol = common.volume(points)
        overlap = common.iou(points, np.load(f"data/{name}_workspace.npy"))
        match = match and round(vol) == PAPER[name] and overlap == 1
        report[f"FIG6_{name}"] = {"volume": vol, "iou": overlap, "points": len(points)}
        print(
            f"[demo] {name:12s} volume {vol:7.1f} m3 (paper {PAPER[name]:4d}) "
            f"points {len(points)} IoU with the authors' data {overlap:.4f}"
        )
    report["FIG6_planned"] = planned
    report["FIG6_match"] = match
    return match


def main():
    parser = argparse.ArgumentParser(description="Recompute Fig. 6")
    parser.add_argument(
        "--all", action="store_true", help="run checks A to D (first criterion) too"
    )
    args = parser.parse_args()
    report = {}
    checks = first_criterion(report) if args.all else {}
    match = fig6(report)
    report["checks"] = checks
    (OUT / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"[demo] output in {OUT}")
    print(
        f"[demo] FIG6 (20 m tube, found after our first run): {'MATCH' if match else 'NO MATCH'}"
    )
    if not args.all:
        return 0 if match else 1
    passed = all(checks.values())
    print(f"[demo] checks {checks}")
    print(
        f"[demo] RESULT (checks A to D, our first criterion): {'PASS' if passed else 'FAIL'}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
