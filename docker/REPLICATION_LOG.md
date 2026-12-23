---
venue: IROS
year: 2024
repo: StanfordASL__reachbot_manipulation
url: https://github.com/StanfordASL/reachbot_manipulation
commit: f4b7ce7
paper: Task-Driven Manipulation with Reconfigurable Parallel Robots
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/demo/ (common.py, free_solver.py, run_demo.py, stored_stances.py, monte_carlo.py, manip_sim.py)
base_image: python:3.10-slim-bookworm
gpu_required: "no"
data: bundled (authors' workspace point sets and compute times); environments are generated from seeds, as in the paper
demo: plans the naive and optimal stances with free MILP solvers and computes the four manipulation workspaces of Fig. 6 again
run_command: docker build -t osrr/stanfordasl__reachbot_manipulation:demo . && docker run --rm osrr/stanfordasl__reachbot_manipulation:demo
result: partial
result_detail: "Fig. 6 reproduced exactly (151.3, 709.8, 828.8, 1308.8 m3; paper 151, 710, 829, 1309; all four point sets identical to the authors' data) with stances planned from scratch by HiGHS instead of MOSEK, but in a 20 m tube found by comparison after the first run; the criterion fixed before that run prints FAIL, because check A used the stances stored in disturbances.py (211, 1127, 1316, 2333 m3); checks B, C, D pass; Fig. 7 single-pose only with our own variances (optimal cables 95.5 %, paper 95 %), multi-pose not run"
fixes: "MOSEK calls sent to HiGHS/SCIP at run time (no licence); GUI and input() replaced for headless runs; gripper URDF used in manip_task.py, whose constraint needs link 0; tube length 20 m and grid clipped to the tube for Fig. 6; package installed with --no-deps to leave MOSEK out"
image_size: 1.37 GB
build_minutes: 2
work_minutes: 70
date: "2026-12-23"
---

## Summary

The repository holds the stance planner (mixed-integer), the naive baseline, the tension planners and PyBullet demos of the ReachBot paper. Both stance planners ask for MOSEK, which needs a licence. Apart from the boolean variables, their constraints are linear and their objectives linear or piecewise linear, so they are MILPs, and HiGHS and SCIP solve them to proven optimality.

Fig. 6 (size of the manipulation workspace) is reproduced exactly: all four point sets are identical to those in the authors' `data/` folder, with both stances planned here from scratch. The configuration was not documented. We found it after our first run failed: a tube of 20 m, while the code now defaults to 40 m (`length: float = 40`, `core/env.py` line 173), and a grid clipped to the tube. The text, the figures and the captions of the paper give no tube length. The criterion written before that run is unchanged and stays FAIL, hence `partial`.

## Repository

- `optimization/stance_planner.py`, `naive_planner.py` (MOSEK), `tension_planner.py`, `boom_wrench_opt.py` (ECOS); `geometry/workspaces.py`; `core/` (environment, tasks, PyBullet robot); `scripts/` (GUI demos with stored stances, `RECOMPUTE = False`).
- `data/*_workspace.npy`: the points of Fig. 6. Their convex hulls have 151.3, 709.8, 828.8 and 1308.8 m3, the numbers of the figure.
- `data/compute_times*.json`: planning times per number of sites, five each (-1 = no solution), for Table I. The five-value means at 10/20/30 sites are 2.19/9.65/30.8 s (optimal) and 0.23/0.28/0.41 s (naive); the paper prints 2.24/8.10/29.3 and 0.204/0.244/0.292, so the table comes from another average or another run.
- There is no script for Fig. 6, Fig. 7 or Table I. No issues, no pull requests; the other branch, `gh-pages`, is the project page.

## Steps

**Pass criterion** (written 2026-12-23, before the first run; not changed afterwards)

Target: Fig. 6 of the paper (volume of the manipulation workspace: naive/cables 151, naive/booms 710, optimal/cables 829, optimal/booms 1309 m3).
The repository has no script for Fig. 6; the evaluator (convex-hull volume of the feasible points of a 1 m grid) was checked first on the authors' `data/*_workspace.npy`: 151.3, 709.8, 828.8, 1308.8 m3.

- A. Workspaces computed again with the authors' `static_equilibrium_workspace` (10 kg, Mars gravity, 30 N, booms 1 Nm, 1 m grid) for the two stances stored in `scripts/disturbances.py` (environment seed 0): each of the four volumes within 5 % of Fig. 6, and each point set with IoU >= 0.95 against the authors' `.npy` file.
- B. The two stances planned again from scratch with the authors' `NaivePlanner` and `StancePlanner`, MOSEK replaced by a free MILP solver: solver status optimal, and objective not worse than that of the authors' stored stance (relative tolerance 1e-3).
- C. Workspaces of the stances from B keep the paper's conclusions: optimal/cables >= 3 x naive/cables (paper 5.5 x), optimal/booms >= 1.3 x naive/booms (paper 1.84 x), and with cables the optimal stance reaches >= 50 % of the boom volume (paper 63 %).
- D. Two independent free solvers give the same optimum (relative 1e-3) for both planners on the smaller instance (10 sites) and, if both finish in the time limit, on the 20-site one.

PASS = A and B and C and D. Reported, but not part of the criterion: Table I (times, other CPU and other solver) and Fig. 7 (Monte Carlo; the repository has no script and the paper does not give the variances).

1. **Paper** read from arXiv 2403.10768 (text and page images). The evaluator was checked on the authors' point sets before the criterion was written.
2. **Build** at the first attempt, without the `mosek` package. `docker/demo/free_solver.py` wraps `cvxpy.Problem.solve` and changes only the calls that ask for MOSEK (relative gap 1e-6). The authors' 25 unit tests pass.
3. **First run**: B, C and D pass, **A fails**. The stances stored in `disturbances.py` give 211, 1127, 1316 and 2333 m3 (IoU 0.41 to 0.46). The naive stance planned by HiGHS is the stored one; the "optimal" stance stored there is not optimal in the environment that the script builds now (objective 11.0, optimum 31.5; see step 9).
4. **Search for the configuration of Fig. 6**. The naive stance was planned in 251 random environments and compared with a sample of the authors' points. Tube length 20 m with seed 0 stood out (98.75 %; the next different stance 89 %). With both stances planned there, no point of the authors was missing, and with cables all the extra points lay outside the 10 m tube radius. Other robot masses fit worse. The optimal stance was not fitted: it is what the planner returns there.
5. **Step E** added to the demo with that configuration, on its own `FIG6` line; A to D and the `RESULT` line were not changed. Result: MATCH. Run again on the final image: same output apart from the times.
6. **Stored stances** (the first attempt stopped with a HiGHS error, gone once every call in the process used the same thread count). `demo_stance.py`: the authors' MOSEK stance and ours differ in one site and have the same objective, 31.546141, so the optimum is not unique, and the free solver finds the same optimal value as MOSEK there (with HiGHS inside SciPy, step 9, even the same stance). The stances of `detachment.py` and `changing_task.py` (Fig. 4) are not optimal, or not feasible, in the environments those scripts build now. Were they computed with an earlier version? Eight tube lengths did not explain them; not confirmed.
7. **Monte Carlo** in the manner of Fig. 7, single-pose task, 10 environments x 100 tasks. The paper does not give the variances; we used the "reasonable" values of the header of `core/task.py` and a 1 kg object. Run first with the default 40 m tube, then with 20 m.
8. **PyBullet, headless**. `manip_task.py` first stopped with `createConstraint failed`: it fixes the cube to link 0 of the robot, which only `reachbot_with_gripper.urdf` has. With `include_gripper=True` it runs to the end.

9. **Checks before the pull request** (each with its own small script).
   - *Tube length*: with seed 0 and 20 sites, only 20 m gives the authors' points for the naive stance (IoU 1.0000). Lengths of 18, 19, 19.5, 20.5, 21, 22 and 40 m give 0.24 to 0.98. The default is 40 m (`core/env.py`, line 173), and the paper gives no length.
   - *Optimal stance stored in `disturbances.py`*: the script itself, with `RECOMPUTE = True`, gives the stored naive stance, but [4, 9, 12, 7, 15, 11, 2, 0] for the optimal one. We looked for a setting in which the stored stance is optimal: 7776 settings (seeds 0 to 3; 20, 25 or 30 sites; tubes of 10 to 60 m; six sets of weights; with and without the robot weight, grasp quality and 15 degrees of rotation). In most of them it is infeasible, or one changed boom improves it. We solved four of the remaining ones to the optimum (seed 0, tubes of 15 and 20 m, smaller torque weights), and it was not optimal there either (32.7 against 39.6 in the best case). So its origin is open: an earlier version of the planner, or another task, is possible.
   - *`manip_task.py`*: `include_gripper` is `False` by default (`core/reachbot.py`), and neither the README nor the script says that it must be changed. The released script stops at `createConstraint` with PyBullet 3.2.6 and with 3.2.5, the authors' version; with the gripper it runs to the end. The offsets of the constraint fit the tip of the gripper link.
   - *Free solvers*: with only `solver=` changed and default options, both planners give the same objectives in CVXPY 1.3.2 (the authors' version), 1.4.4, 1.5.4, 1.6.0 and 1.7.5 with `cp.SCIPY` (HiGHS inside SciPy, no new package) and `cp.SCIP`; `cp.HIGHS` was available from 1.6.0 (with `highspy`), not in 1.5.4. The optimal stance of Fig. 6 was planned with `cp.SCIPY` in 1.3.2, 1.4.4, 1.5.4 and 1.7.5 (67 to 88 s). In 1.7.5 and the 40 m tube, `cp.SCIPY` gives exactly the stance stored in `demo_stance.py`.
   - *ECOS*: a new `pip install -e .` (tried without `mosek`) installs CVXPY 1.7.5 without ECOS, and the tension planners stop with "The solver ECOS is not installed". The unit tests still pass, because they do not use it. Our image installs `ecos` explicitly.
10. **Demo in the pull request** (branch `osrr-docker`). The default run there computes only step E and gives the verdict `FIG6`. This is **not our original criterion**, which used the stances stored in the scripts and failed: the 20 m tube was found afterwards by comparison with the authors' data. With `--all`, checks A to D run too, unchanged, and `RESULT` is still FAIL. Built from a fresh clone and run: the default ends with `FIG6 ... MATCH` and returns 0 (2.5 minutes with 2 CPUs); `--all` prints the numbers of the Result section below, ends with `FIG6 ... MATCH` and `RESULT ... FAIL`, and returns 1 (about 7 minutes).

## Result

```
[demo] A. Fig. 6 from the authors' stored stances
[demo] A naive_cable  volume   211.0 m3 (paper  151) points 249 IoU with the authors' data 0.448 ok=False
[demo] A naive_boom   volume  1126.5 m3 (paper  710) points 1291 IoU with the authors' data 0.427 ok=False
[demo] A opt_cable    volume  1316.2 m3 (paper  829) points 1434 IoU with the authors' data 0.455 ok=False
[demo] A opt_boom     volume  2333.0 m3 (paper 1309) points 2579 IoU with the authors' data 0.407 ok=False
[demo] B. Stances planned again with HiGHS
[demo] B naive: {"assignment": [7, 1, 4, 10, 11, 17, 8, 2], "stored": [7, 1, 4, 10, 11, 17, 8, 2], "objective": 7.302802106844357, "stored_objective": 7.302802106844357, "seconds": 0.4087224006652832} ok=True
[demo] B opt: {"assignment": [4, 9, 12, 7, 15, 11, 2, 0], "stored": [4, 7, 19, 10, 5, 11, 3, 14], "objective": 31.546141333362527, "stored_objective": 11.007459517930933, "seconds": 36.37686061859131} ok=True
[demo] C. Fig. 6 from the stances of step B
[demo] C naive_cable  volume   211.0 m3 (paper 151)
[demo] C naive_boom   volume  1126.5 m3 (paper 710)
[demo] C opt_cable    volume  1620.7 m3 (paper 829)
[demo] C opt_boom     volume  2295.8 m3 (paper 1309)
[demo] C optimal/naive cables 7.68 (paper 5.49), booms 2.04 (paper 1.84), cables/booms 0.71 (paper 0.63)
[demo] D. Second free solver (SCIP)
[demo] D naive 10 sites: {'HIGHS': 6.688362310796695, 'SCIP': 6.688362310796695} ok=True
[demo] D naive 20 sites: {'HIGHS': 7.302802106844357, 'SCIP': 7.302802106844357} ok=True
[demo] D opt 10 sites: {'HIGHS': 9.353491544693274, 'SCIP': 9.353491544693266} ok=True
[demo] D opt 20 sites: {'HIGHS': 31.546141333362527, 'SCIP': 31.54614133336254} ok=True
[demo] E. Fig. 6 with a 20 m tube, stances planned here
[demo] E naive: [7, 1, 4, 10, 11, 5, 8, 2] objective 7.626381 0.5 s
[demo] E opt: [4, 17, 3, 14, 12, 9, 19, 10] objective 28.084573 72.7 s
[demo] E naive_cable  volume   151.3 m3 (paper  151) points 184 IoU with the authors' data 1.0000
[demo] E naive_boom   volume   709.8 m3 (paper  710) points 793 IoU with the authors' data 1.0000
[demo] E opt_cable    volume   828.8 m3 (paper  829) points 907 IoU with the authors' data 1.0000
[demo] E opt_boom     volume  1308.8 m3 (paper 1309) points 1378 IoU with the authors' data 1.0000
[demo] checks {'A': False, 'B': True, 'C': True, 'D': True}; output in /out
[demo] FIG6 (step E, added after the first run): MATCH
[demo] RESULT: FAIL
```

| Fig. 6, volume in m3 | Paper | Authors' data | Step E (20 m tube) | IoU | Check A (stored stances, 40 m) | Check C (planned, 40 m) |
| --- | --- | --- | --- | --- | --- | --- |
| Naive, cables | 151 | 151.3 | 151.3 (184 points) | 1.0000 | 211.0 | 211.0 |
| Naive, booms | 710 | 709.8 | 709.8 (793) | 1.0000 | 1126.5 | 1126.5 |
| Optimal, cables | 829 | 828.8 | 828.8 (907) | 1.0000 | 1316.2 | 1620.7 |
| Optimal, booms | 1309 | 1308.8 | 1308.8 (1378) | 1.0000 | 2333.0 | 2295.8 |

| Fig. 7, single pose: success / geometric / stochastic failure (%) | Paper | 20 m tube | 40 m tube |
| --- | --- | --- | --- |
| Naive, cables | 16 / 81 / 3 | 52.4 / 32.4 / 15.2 | 24.9 / 29.1 / 46.0 |
| Naive, booms | 89 / 2 / 9 | 92.3 / 0.0 / 7.7 | 58.1 / 0.0 / 41.9 |
| Optimal, cables | 95 / 2 / 3 | 95.5 / 0.0 / 4.5 | 81.7 / 0.0 / 18.3 |
| Optimal, booms | 100 / 0 / 0 | 95.1 / 0.0 / 4.9 | 69.7 / 0.0 / 30.3 |

The naive stance with cables is the worst in both, and only it fails for geometric reasons, as in the paper, but less often.

| Table I, seconds | Paper (MOSEK, Xeon E5-2643) | Here (HiGHS, 2 CPUs, shared host) |
| --- | --- | --- |
| Optimal, 20 sites | 8.10 | 35.7 (mean of 10; 17.9 to 65.5) |
| Optimal, 30 sites | 29.3 | 405 and 268 (tasks A and B of Fig. 4) |
| Naive, 20 sites | 0.244 | 0.69 |
| Tension planner | 0.0014 | 0.0011 in ECOS, 0.0026 with CVXPY |

Simulation: in the pick-and-place task the cube goes from x = -2 m to (1.941, 0.094, -9.725) m, planned (2, 0, -9.75). After the disturbance of `disturbances.py` both stances return to the start (within 4 mm and 0.1 degrees); the largest shift and rotation are 0.118 m and 28.6 degrees (naive) and 0.187 m and 22.1 degrees (stored optimal stance).

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/StanfordASL__reachbot_manipulation.git
cd StanfordASL__reachbot_manipulation
docker build -t osrr/stanfordasl__reachbot_manipulation:demo .
docker run --rm osrr/stanfordasl__reachbot_manipulation:demo
```

In this branch, the default run takes about 8 minutes, ends with `FIG6 ... MATCH` and `RESULT: FAIL` (check A, see above) and returns 1. The other experiments: append `python docker/demo/manip_sim.py` (1 minute), `python docker/demo/monte_carlo.py` (10 minutes; `-e TUBE_LENGTH=40` for the default tube) or `python docker/demo/stored_stances.py` (15 minutes). `-e DEMO_OUT=<folder>` with a mounted folder keeps the point sets.

## Limitations / notes

- MOSEK was not used and no licence was requested. HiGHS and SCIP agree to 1e-12 on the four instances tried with both.
- The configuration of Fig. 6 was identified by comparison with the authors' data, not read from a document.
- Fig. 7 uses our own variances and object mass, so its numbers are not a strict comparison. The multi-pose half was not run (no script, no parameters, and the MILP is four times larger). The boom planner does not see the grasp quality, so its stochastic failures depend on the grasp model.
- Fig. 4 was not compared: the stances stored in `changing_task.py` are not optimal, or not feasible, in the environment that the script builds now.
- Containers ran with 2 CPUs on a shared computer: times are indicative only.
- Upstream files were not changed.

## Reviewer note (2026-12-23)

- The four point sets of step E were compared with the authors' `data/*_workspace.npy` by a separate script: the sets are identical (184, 793, 907 and 1378 points), and their convex hulls have 151.3, 709.8, 828.8 and 1308.8 m3.
- The criterion file is dated 16:33, before the first run (16:36 to 16:40). It was not changed and stays FAIL.
- The tube length of 20 m and the seed were found by comparing with the authors' data, so this shows that their figure can be computed again from the code, not that the documented settings give it. The optimal stance was not fitted.
- **Why partial:** Fig. 6 is matched exactly, but only in a configuration found after the first run; Fig. 7 used our own variances, and its multi-pose half and Fig. 4 were not reproduced.
