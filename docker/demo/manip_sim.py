"""Headless runs of the authors' pick-and-place and disturbance scripts (PyBullet DIRECT).

The scripts open the GUI and wait for Enter; here the client is DIRECT, input() returns
at once, and the poses are recorded by wrapping Reachbot.step and the final disconnect.
"""

import builtins
import contextlib
import functools
from unittest import mock

import numpy as np

from reachbot_manipulation.core import reachbot
from reachbot_manipulation.scripts import disturbances, manip_task
from reachbot_manipulation.utils.bullet_utils import initialize_pybullet


def headless(*args, **kwargs):
    """initialize_pybullet without the GUI."""
    kwargs["use_gui"] = False
    return initialize_pybullet(*args, **kwargs)


def run(module, **flags):
    """Run main() of a script; returns robot poses and the last pose of every body."""
    poses = []
    last = {}
    step = reachbot.Reachbot.step

    def recorded(self, *args, **kwargs):
        step(self, *args, **kwargs)
        poses.append(self.pose)
        for i in range(self.client.getNumBodies()):
            uid = self.client.getBodyUniqueId(i)
            last[uid] = np.concatenate(self.client.getBasePositionAndOrientation(uid))
        last["robot"] = self.id

    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(module, "initialize_pybullet", headless))
        stack.enter_context(mock.patch.object(reachbot.Reachbot, "step", recorded))
        stack.enter_context(mock.patch.object(builtins, "input", lambda *_: ""))
        for key, value in flags.items():
            stack.enter_context(mock.patch.object(module, key, value))
        module.main()
    return np.array(poses), last


def main():
    # The script fixes the cube to link 0 (the gripper), which only the gripper URDF has
    robot = functools.partial(reachbot.Reachbot, include_gripper=True)
    poses, last = run(manip_task, SHOW_ENV=False, Reachbot=robot)
    cube = last[max(k for k in last if isinstance(k, int) and k != last["robot"])]
    print(
        f"[sim] manip_task: {len(poses)} steps, robot ends at {poses[-1][:3].round(3)}"
    )
    print(f"[sim] cube from x=-2 to {cube[:3].round(3)} (planned x=2, y=0, z=-9.75)")
    for naive in (True, False):
        poses, _ = run(disturbances, USE_NAIVE=naive)
        moved = np.linalg.norm(poses[:, :3], axis=1)
        turned = 2 * np.degrees(np.arccos(np.clip(np.abs(poses[:, 6]), 0, 1)))
        print(
            f"[sim] disturbances {'naive' if naive else 'optimal'}: max shift "
            f"{moved.max():.3f} m, max rotation {turned.max():.1f} deg, "
            f"at the end {moved[-1]:.3f} m / {turned[-1]:.1f} deg"
        )


if __name__ == "__main__":
    main()
